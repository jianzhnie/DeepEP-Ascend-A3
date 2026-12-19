"""Measure end-to-end A3 EP latency and matched payload AlltoAllV."""
import argparse
import math
import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def measure(fn, args, group, device):
    for _ in range(args.warmups):
        fn()
    torch.npu.synchronize()
    flush = torch.empty(2_000_000_000, dtype=torch.int32, device=device) if args.flush_l2 else None
    samples = []
    for _ in range(args.iters):
        if flush is not None:
            flush.zero_()
            torch.npu.synchronize()
        dist.barrier(group=group)
        torch.npu.synchronize()
        start = time.perf_counter()
        fn()
        torch.npu.synchronize()
        samples.append(time.perf_counter() - start)
    local = torch.tensor(samples, dtype=torch.float32, device=device)
    peers = [torch.empty_like(local) for _ in range(group.size())]
    dist.all_gather(peers, local, group=group)
    critical = torch.stack(peers).cpu().amax(dim=0)
    return critical.mean().item(), critical.quantile(0.95).item()


def run_rank(local_rank: int, num_ranks: int, args: argparse.Namespace) -> None:
    from deep_ep.utils.envs import init_dist, init_seed

    if 'LOCAL_RANK' in os.environ:
        device = torch.device(f'npu:{local_rank}')
        torch.npu.set_device(device)
        dist.init_process_group('hccl', device_id=device)
        torch.set_default_dtype(torch.bfloat16)
        torch.set_default_device(device)
        init_seed(args.seed)
        rank, world_size, group = dist.get_rank(), dist.get_world_size(), dist.group.WORLD
    else:
        rank, world_size, group = init_dist(local_rank, num_ranks, seed=args.seed)
    if args.num_experts % world_size or args.num_topk > args.num_experts:
        raise ValueError('Expert count must divide evenly across the global EP group')
    for tokens in args.token_sweep or [args.num_tokens]:
        for ratio in args.ratio_sweep or [args.unbalanced_ratio]:
            case = argparse.Namespace(**(vars(args) | dict(num_tokens=tokens, unbalanced_ratio=ratio)))
            run_case(rank, world_size, group, case)
    dist.destroy_process_group()


def run_case(rank, num_ranks, group, args):
    import deep_ep
    from deep_ep.buffers.ep_a3_fused import EPBufferA3Fused
    from deep_ep.utils.gate import get_unbalanced_scores
    from deep_ep.utils.refs import combine as ref_combine
    from deep_ep.utils.refs import dispatch as ref_dispatch
    from deep_ep.utils.refs import generate_pre_combine_data

    num_max_tokens_per_rank = args.num_tokens
    num_tokens = max(1, args.num_tokens - rank)
    num_topk, num_experts, hidden = args.num_topk, args.num_experts, args.hidden

    buffer = deep_ep.EPBuffer(group, num_max_tokens_per_rank=num_max_tokens_per_rank,
                              hidden=hidden, num_topk=num_topk,
                              allow_hybrid_mode=True, allow_multiple_reduction=True,
                              explicitly_destroy=True)

    torch.manual_seed(args.seed)
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='npu')
    scores = get_unbalanced_scores(num_tokens, num_experts, num_ranks, num_topk,
                                   args.unbalanced_ratio, False)
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    topk_idx = topk_idx.to(torch.int64)
    torch.npu.synchronize()

    dispatch_args = dict(
        topk_idx=topk_idx, topk_weights=topk_weights, num_sms=0,
        num_max_tokens_per_rank=num_max_tokens_per_rank, num_experts=num_experts,
        expert_alignment=args.expert_alignment, async_with_compute_stream=True,
        do_handle_copy=False, do_cpu_sync=True, do_expand=True, do_zero_padding=True,
        use_tma_aligned_col_major_sf=False)

    if not args.skip_check:
        ref_recv_x, ref_experts, ref_weights, ref_ids, ref_counts = ref_dispatch(
            x, topk_idx, topk_weights, num_max_tokens_per_rank, num_experts)
    # Obtain the handle once before timing.
    event = buffer.dispatch(x=x, defer_epilogue=True, **dispatch_args)
    expanded_x, _, expanded_weights, handle = event.current_stream_wait(release_handle=True)
    torch.npu.synchronize()

    num_recv_tokens = int(handle.psum_num_recv_tokens_per_rank[-1].item())
    requested_fused = isinstance(buffer, EPBufferA3Fused)
    fallback = requested_fused and hasattr(handle, '_a3_hccl_plan')
    if fallback and args.require_shmem:
        buffer.destroy()
        raise RuntimeError('SHMEM capacity fallback. Increase DEEP_EP_A3_EXPAND_SLACK and heap capacity.')
    num_expanded_tokens = int(expanded_x.size(0))
    num_recv_pairs = int(handle.num_unaligned_recv_tokens_per_expert.sum().item())
    if not args.skip_check:
        psum = handle.psum_num_recv_tokens_per_rank.tolist()
        print(f'[bench][rank {rank}] recv tokens: mine={num_recv_tokens} ref_rows={ref_recv_x.size(0)} | '
              f'per-rank prefix counts mine={psum} '
              f'ref={ref_counts.tolist()}', flush=True)
        assert num_recv_tokens == ref_recv_x.size(0), f'{num_recv_tokens} vs {ref_recv_x.size(0)}'
        per_rank = [psum[0]] + [psum[i] - psum[i - 1] for i in range(1, len(psum))]
        assert ref_counts.tolist() == per_rank, f'{ref_counts.tolist()} vs {per_rank}'
        metadata = handle.recv_src_metadata[:num_recv_tokens]
        order = metadata[:, -2].argsort()
        ref_order = ref_ids.argsort()
        slots = metadata[order, :-2]
        valid = ref_experts[ref_order] >= 0
        assert torch.equal(metadata[order, -2], ref_ids[ref_order].to(metadata.dtype))
        assert torch.equal(slots >= 0, valid)
        assert torch.equal(expanded_x[slots[valid]], ref_recv_x[ref_order].unsqueeze(1).expand(-1, num_topk, -1)[valid])
        assert torch.equal(expanded_weights[slots[valid]], ref_weights[ref_order][valid])
        assert slots[valid].unique().numel() == num_recv_pairs
        del ref_recv_x, ref_experts, ref_weights, ref_ids

    # Combine inputs, following the repository test.
    meta = handle.recv_src_metadata[:num_recv_tokens]
    local_y = generate_pre_combine_data(meta[:, -2], num_max_tokens_per_rank, num_topk, hidden)
    input_for_combine = torch.empty((num_expanded_tokens + 1, hidden), dtype=torch.bfloat16, device='npu')
    safe_idx = meta[:, :-2].long().flatten().clone()
    safe_idx[safe_idx < 0] = num_expanded_tokens
    input_for_combine[safe_idx] = local_y.view(-1, hidden)
    input_for_combine = input_for_combine[:-1]
    del local_y

    bias = torch.randn_like(x) if args.bias else None

    def cached_once(payload=x, weights=topk_weights):
        event = buffer.dispatch(x=payload, handle=handle, topk_weights=weights, do_expand=True,
                                do_zero_padding=True, async_with_compute_stream=True, defer_epilogue=True)
        return event.current_stream_wait(release_handle=True)

    if not args.skip_check:
        cached_x, _, cached_w, cached_handle = cached_once(-x, topk_weights * 2)
        assert cached_handle is handle
        assert torch.equal(cached_x, -expanded_x)
        assert torch.equal(cached_w, expanded_weights * 2)
        del cached_x, cached_w
        token_ids = rank * num_max_tokens_per_rank + torch.arange(num_tokens, device='npu')
        ref_y = generate_pre_combine_data(token_ids, num_max_tokens_per_rank, num_topk, hidden)
        ref_y[topk_idx == -1] = 0
        ref_combined = ref_combine(ref_y, topk_idx, num_experts, bias, reduce_in_local=True)
        del ref_y
    combined_x, combined_weights, _ = buffer.combine(
        x=input_for_combine, handle=handle, topk_weights=expanded_weights,
        bias=bias, num_sms=0, async_with_compute_stream=True)
    torch.npu.synchronize()
    if not args.skip_check:
        assert torch.equal(combined_x, ref_combined), 'combine mismatch'
        assert combined_weights is not None and torch.equal(combined_weights, topk_weights)
        print(f'[bench][rank {rank}] correctness checks passed', flush=True)
        del ref_combined

    def dispatch_once():
        event = buffer.dispatch(x=x, defer_epilogue=True, **dispatch_args)
        event.current_stream_wait(release_handle=True)

    def combine_once():
        event = buffer.combine(x=input_for_combine, handle=handle, topk_weights=expanded_weights,
                               bias=bias, num_sms=0, async_with_compute_stream=True, defer_epilogue=True)
        event.current_stream_wait(release_handle=True)

    dispatch = measure(dispatch_once, args, group, x.device)
    cached = measure(cached_once, args, group, x.device)
    combine = measure(combine_once, args, group, x.device)

    # Match the actual expanded payload volume and peer distribution.
    owners = (topk_idx.reshape(-1) // (num_experts // num_ranks)).contiguous()
    sends = torch.bincount(owners, minlength=num_ranks).to(torch.int32)
    receives = torch.empty_like(sends)
    dist.all_to_all_single(receives, sends, group=group)
    send_split, recv_split = sends.tolist(), receives.tolist()
    send_payload = x.new_zeros((sum(send_split), hidden))
    recv_payload = x.new_empty((sum(recv_split), hidden))

    def payload_a2a_once():
        dist.all_to_all_single(recv_payload, send_payload, recv_split, send_split, group=group)

    a2a = measure(payload_a2a_once, args, group, x.device)
    total_rows = torch.tensor([sum(send_split)], dtype=torch.int64, device=x.device)
    dist.all_reduce(total_rows, group=group)
    bytes_per_rank = total_rows.item() * hidden * x.element_size() / num_ranks

    expert_pairs = handle.num_unaligned_recv_tokens_per_expert.to(torch.int32)
    peer_counts = [torch.empty_like(expert_pairs) for _ in range(num_ranks)]
    dist.all_gather(peer_counts, expert_pairs.contiguous(), group=group)

    if args.msprof:
        from deep_ep.utils.testing import bench_msprof
        profile, _ = bench_msprof(fn=dispatch_once, kernel_names=['a3_shmem_plan_impl'],
                                  num_warmups=1, num_tests=3, barrier=buffer.barrier)
        print(f'[bench][rank {rank}] msprof a3_shmem_plan_impl: {profile.us:.3f} us', flush=True)
    if rank == 0:
        counts = torch.stack(peer_counts).cpu()
        rank_pairs = counts.sum(dim=1)
        mean_pairs = rank_pairs.double().mean().item()
        backend = 'hccl-fallback' if fallback else ('shmem' if requested_fused else 'hccl')
        print(f'case: tokens={args.num_tokens} target_ratio={args.unbalanced_ratio:g} '
              f'backend={backend} rank_pairs={rank_pairs.tolist()} '
              f'rank_max_mean={rank_pairs.max().item() / mean_pairs:.3f} '
              f'expert_max_mean={counts.max().item() / (mean_pairs / counts.size(1)):.3f}', flush=True)
        print(f'=== summary ({num_ranks} ranks, slowest rank per iteration) ===', flush=True)
        for name, (mean, p95) in (
            ('dispatch', dispatch), ('cached dispatch', cached), ('combine', combine), ('payload AlltoAllV', a2a)
        ):
            print(f'{name}: mean {mean * 1e3:.3f} ms | p95 {p95 * 1e3:.3f} ms | '
                  f'{bytes_per_rank / mean / 1e9:.2f} GB/s (logical BF16 payload)', flush=True)

    buffer.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='A3 EP data plane benchmark')
    parser.add_argument('--num-processes', type=int, default=8)
    parser.add_argument('--num-tokens', type=int, default=16384)
    parser.add_argument('--hidden', type=int, default=7168)
    parser.add_argument('--num-topk', type=int, default=6)
    parser.add_argument('--num-experts', type=int, default=256)
    parser.add_argument('--expert-alignment', type=int, default=128)
    parser.add_argument('--unbalanced-ratio', type=float, default=1.0)
    parser.add_argument('--token-sweep', nargs='+', type=int, help='token capacities to sweep')
    parser.add_argument('--ratio-sweep', nargs='+', type=float, help='target routing skew ratios to sweep')
    parser.add_argument('--require-shmem', action='store_true', help='fail if fused dispatch falls back to HCCL')
    parser.add_argument('--warmups', type=int, default=5)
    parser.add_argument('--iters', type=int, default=15)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--skip-check', action='store_true')
    parser.add_argument('--msprof', action='store_true', help='also time the kernel with msprof')
    parser.add_argument('--flush-l2', action='store_true', help='zero an 8 GB buffer before each timed sample')
    parser.add_argument('--bias', action='store_true', help='measure combine with a BF16 bias')
    cfg = parser.parse_args()
    world_size = int(os.environ['WORLD_SIZE']) if 'LOCAL_RANK' in os.environ else cfg.num_processes
    if (min(cfg.num_processes, cfg.num_tokens, cfg.hidden, cfg.num_topk, cfg.num_experts,
            cfg.expert_alignment, cfg.iters, world_size) <= 0 or cfg.warmups < 0
            or cfg.num_experts % world_size or cfg.num_topk > cfg.num_experts):
        parser.error('invalid shape, expert partition, warmups or iterations')
    if any(tokens <= 0 for tokens in cfg.token_sweep or []) or any(
            not math.isfinite(ratio) or ratio < 1 for ratio in cfg.ratio_sweep or [cfg.unbalanced_ratio]):
        parser.error('token capacities must be positive and routing ratios must be finite and >= 1')
    backend = os.environ.setdefault('DEEP_EP_PORT_A3', 'hccl').strip().lower()
    use_shmem = backend in ('fused', 'shmem')
    if backend not in ('1', 'hccl', 'shmem', 'fused'):
        parser.error('DEEP_EP_PORT_A3 must select hccl or fused for this benchmark')
    if cfg.require_shmem and not use_shmem:
        parser.error('--require-shmem requires the fused backend')
    if cfg.msprof and not use_shmem:
        parser.error('--msprof requires the fused backend')
    if 'LOCAL_RANK' in os.environ:
        run_rank(int(os.environ['LOCAL_RANK']), cfg.num_processes, cfg)
    else:
        mp.spawn(run_rank, args=(cfg.num_processes, cfg), nprocs=cfg.num_processes, join=True)
