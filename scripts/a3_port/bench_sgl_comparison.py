"""Compare BF16 Normal EP on Ascend 910C with a shared routing workload."""

import argparse
import json
import math
import os
import statistics
import time

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


EXPERTS = 256
TOPK = 6
HIDDEN = 7168
RANKS_PER_NODE = 8


def make_payload(ids):
    columns = torch.arange(HIDDEN, device=ids.device, dtype=torch.int32)
    data = (((ids[:, None] * 3 + columns * 7) % 31) - 15).to(torch.bfloat16) * 0.25
    for column in range(5):
        data[:, column] = (ids // (32 ** column)) % 32
    return data


def expert_ids(ids, slots, tokens, routing):
    experts = (ids % tokens + 17 * slots + 31 * (ids // tokens)) % EXPERTS
    if routing == 'skewed':
        # Fold every other complete block onto the lower half of experts.
        # The six slots remain distinct because their span is 85 < 128.
        fold = (ids % tokens // EXPERTS) % 2 == 1
        experts = torch.where(fold, experts % (EXPERTS // 2), experts)
    return experts


class SGL:
    def __init__(self, deep_ep, routes, weights, alignment):
        self.buffer = deep_ep.Buffer(dist.group.WORLD)
        self.routes = routes
        self.weights = weights
        self.alignment = alignment

    def dispatch(self, x):
        per_rank, per_rdma_rank, per_expert, in_rank, _ = self.buffer.get_dispatch_layout(
            self.routes, EXPERTS)
        recv, _, _, counts, handle, _ = self.buffer.dispatch(
            x=x, topk_idx=self.routes, topk_weights=self.weights,
            num_tokens_per_rank=per_rank, num_tokens_per_rdma_rank=per_rdma_rank,
            num_tokens_per_expert=per_expert, is_token_in_rank=in_rank, expert_alignment=self.alignment)
        return recv, None, handle, counts

    def combine(self, x, handle):
        return self.buffer.combine(x, handle)[0]

    def receive_index(self, handle, rows, tokens):
        triples = handle[3].reshape(-1, 3)[:rows].long()
        source_rank, source_token, slot = triples.unbind(1)
        assert torch.all((source_token >= 0) & (source_token < tokens)), 'Invalid SGL source token'
        return torch.arange(rows, device=triples.device), source_rank * tokens + source_token, slot


class A3:
    def __init__(self, deep_ep, routes, weights, backend, alignment):
        self.tokens = routes.shape[0]
        self.buffer = deep_ep.EPBuffer(
            dist.group.WORLD, num_max_tokens_per_rank=self.tokens, hidden=HIDDEN,
            num_topk=TOPK, allow_hybrid_mode=True, allow_multiple_reduction=True,
            explicitly_destroy=True)
        self.routes = routes
        self.weights = weights
        self.backend = backend
        self.fused_recv = backend == 'window' and os.environ.get('DEEP_EP_A3_WINDOW_FUSED_RECV') == '1'
        self.alignment = alignment

    def dispatch(self, x, handle=None, weights=None):
        options = dict(topk_idx=self.routes, num_experts=EXPERTS,
                       num_max_tokens_per_rank=self.tokens, expert_alignment=self.alignment,
                       do_handle_copy=False, do_cpu_sync=True) if handle is None else dict(handle=handle)
        event = self.buffer.dispatch(
            x=x, topk_weights=self.weights if weights is None else weights,
            do_expand=True, do_zero_padding=True, async_with_compute_stream=True,
            defer_epilogue=True, **options)
        recv, _, recv_weights, handle = event.current_stream_wait(release_handle=True)
        return recv, recv_weights, handle, handle.num_recv_tokens_per_expert_list

    def check_backend(self, result):
        handle = result[2]
        attribute = '_a3_shmem_layout' if self.backend == 'shmem' else '_a3_hccl_plan'
        if self.backend == 'window':
            attribute = '_a3_window'
        if getattr(handle, attribute, None) is None:
            raise RuntimeError(f'Dispatch used a different backend from {self.backend}')
        if self.backend == 'window' and handle._a3_window.fused_recv != self.fused_recv:
            raise RuntimeError('Window receive path differs from the requested benchmark configuration')

    def combine(self, x, handle, routing_weights=None, *, defer_epilogue=True):
        result = self.buffer.combine(x, handle, async_with_compute_stream=True, defer_epilogue=defer_epilogue,
                                     routing_weights=routing_weights)
        return result.current_stream_wait(release_handle=True)[0] if defer_epilogue else result[0]

    def receive_index(self, handle, rows, tokens):
        meta = handle.recv_src_metadata[:handle.num_recv_tokens]
        slots = meta[:, :TOPK]
        source_rows, route_slots = (slots >= 0).nonzero(as_tuple=True)
        return slots[source_rows, route_slots].long(), meta[source_rows, -2].long(), route_slots


def apply_expert_weights(received, weights):
    return received * weights.to(torch.bfloat16)[:, None]


def check_dispatch(backend, result, weights, tokens, rank, routing):
    received, received_weights, handle, counts = result
    ranks = dist.get_world_size()
    local_experts = EXPERTS // ranks
    per_expert = tokens * TOPK // local_experts
    if routing == 'skewed':
        per_expert = per_expert * (3 if rank < ranks // 2 else 1) // 2
    assert received.shape == (per_expert * local_experts, HIDDEN), received.shape
    assert received.dtype == torch.bfloat16, received.dtype
    assert list(counts) == [per_expert] * local_experts, counts

    rows, ids, slots = backend.receive_index(handle, received.shape[0], tokens)
    assert torch.all((ids >= 0) & (ids < ranks * tokens))
    assert torch.all((slots >= 0) & (slots < TOPK))
    experts = expert_ids(ids, slots, tokens, routing)
    assert torch.all(experts // local_experts == rank), 'Wrong destination'
    assert rows.numel() == received.size(0), 'Wrong number of source entries'
    assert (ids * TOPK + slots).unique().numel() == received.size(0), 'Missing or duplicate route'
    assert torch.equal(rows.sort().values, torch.arange(rows.numel(), device=rows.device)), 'Invalid output rows'
    if not isinstance(backend, SGL) or tokens <= int(os.environ.get('DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS', '8192')):
        expected = torch.arange(rank * local_experts, (rank + 1) * local_experts, device=received.device)
        assert torch.equal(experts[rows.argsort()], expected.repeat_interleave(counts[0])), 'Expert ordering mismatch'
    for start in range(0, rows.numel(), 256):
        block = slice(start, start + 256)
        assert torch.equal(received[rows[block]], make_payload(ids[block].int())), 'BF16 payload mismatch'
    if not isinstance(backend, SGL):
        assert received_weights is not None and received_weights.dtype == torch.float32
        assert received_weights.shape == (received.size(0),)
        assert torch.equal(received_weights[rows], weights[ids % tokens, slots]), 'Weight mismatch'


def measure(call, args, device, flush, validate=None):
    times_ns = []
    for step in range(args.warmups + args.samples):
        if flush is not None and step >= args.warmups:
            flush.zero_()
            torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()
        start = time.perf_counter_ns()
        result = call()
        torch.npu.synchronize()
        elapsed = time.perf_counter_ns() - start
        if validate is not None:
            validate(result)
        del result
        if step >= args.warmups:
            times_ns.append(elapsed)

    local = torch.tensor(times_ns, dtype=torch.int64, device=device)
    peers = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(peers, local)
    if dist.get_rank() != 0:
        return None
    by_rank = torch.stack(peers).cpu()
    samples_us = [sample / 1000 for sample in by_rank.amax(dim=0).tolist()]
    mean_us = statistics.mean(samples_us)
    rank_mean_us = [statistics.mean(rank_ns) / 1000 for rank_ns in by_rank.tolist()]
    payload = args.tokens * TOPK * HIDDEN * 2
    return dict(mean_us=mean_us, median_us=statistics.median(samples_us),
                p95_us=sorted(samples_us)[math.ceil(len(samples_us) * 0.95) - 1],
                gb_s=payload / mean_us / 1000,
                rank_gb_s_min=payload / max(rank_mean_us) / 1000,
                rank_gb_s_max=payload / min(rank_mean_us) / 1000,
                samples_us=samples_us, rank_mean_us=rank_mean_us)


def profile_calls(args, flush, dispatch, combine, validate):
    """Isolate ordinary Dispatch and immediate weighted Combine from benchmark timing."""
    from torch_npu import profiler

    rank = dist.get_rank()

    def step():
        for name, call in (('dispatch', dispatch), ('combine', combine)):
            if flush is not None:
                flush.zero_()
            dist.barrier()
            torch.npu.synchronize()
            with torch.profiler.record_function(f'EP{dist.get_world_size()}_{name}'):
                result = call()
                torch.npu.synchronize()
            if name == 'dispatch' and validate is not None:
                validate(result)
            del result

    for _ in range(args.warmups):
        step()
    config = profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1)
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        experimental_config=config,
        on_trace_ready=profiler.tensorboard_trace_handler(args.profile_dir, worker_name=f'rank{rank}'),
    ) as trace:
        for _ in range(args.samples):
            step()
            trace.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', required=True, choices=('sgl', 'hccl', 'shmem', 'window'))
    parser.add_argument('--tokens', type=int, required=True)
    parser.add_argument('--routing', choices=('uniform', 'skewed'), default='uniform',
                        help='skewed gives the first half of ranks 1.5x and the rest 0.5x the mean receive load')
    parser.add_argument('--warmups', type=int, default=10)
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--expert-alignment', type=int, default=1)
    parser.add_argument('--flush-l2', action='store_true', help='zero an 8 GB buffer before each timed sample')
    parser.add_argument('--fused-recv', action='store_true',
                        help='use the EP16/32 Ascend C window receive kernel (requires TASK_QUEUE_ENABLE=0)')
    parser.add_argument('--profile-dir', help='write per-rank Level1 traces instead of timing the benchmark')
    args = parser.parse_args()
    if not 0 < args.tokens <= 16384 or args.tokens % EXPERTS:
        parser.error('Use a positive multiple of 256 tokens per rank, at most 16384')
    if args.warmups < 0 or args.samples < 1 or args.expert_alignment < 1:
        parser.error('Warmups must be nonnegative, and samples and alignment must be positive')
    ranks, local_ranks = int(os.environ['WORLD_SIZE']), int(os.environ['LOCAL_WORLD_SIZE'])
    if local_ranks != RANKS_PER_NODE or EXPERTS % ranks:
        parser.error('Use eight processes per node and an EP size dividing 256')
    if args.backend == 'window' and (ranks not in (16, 32, 64, 128) or args.tokens != 16384
                                     or args.expert_alignment != 128 or args.routing != 'uniform'):
        parser.error('Window comparison requires EP16/32/64/128, 16384 tokens, uniform routing and alignment 128')
    if args.fused_recv and (args.backend != 'window' or ranks not in (16, 32)):
        parser.error('--fused-recv requires --backend window with EP16 or EP32')
    if args.backend == 'window':
        # Make the reference and fused runs reproducible even in a reused shell.
        os.environ['DEEP_EP_A3_WINDOW_FUSED_RECV'] = '1' if args.fused_recv else '0'
        os.environ['DEEP_EP_A3_WINDOW_PROFILE'] = '1' if args.profile_dir else '0'
    if args.backend == 'shmem' and ranks != local_ranks:
        parser.error('A3 SHMEM supports a single node')
    if args.routing == 'skewed' and args.tokens % (2 * EXPERTS):
        parser.error('Skewed routing requires a multiple of 512 tokens per rank')
    least_rows = args.tokens * TOPK // (EXPERTS // ranks)
    if args.routing == 'skewed':
        least_rows //= 2
    if least_rows % args.expert_alignment:
        parser.error('Use a shape with naturally aligned per-expert counts for the SGL comparison')

    local_rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('npu', local_rank)
    torch.npu.set_device(device)
    torch.set_num_threads(1)
    if args.backend != 'sgl':
        os.environ['DEEP_EP_PORT_A3'] = args.backend
        os.environ['DEEP_EP_A3_ROUTE_CACHE'] = '0'
    else:
        os.environ['DEEP_USE_MODE'] = 'default'
        os.environ['DEEP_NORMAL_MODE_USE_INT8_QUANT'] = '0'
        os.environ['MOE_EXPERT_TOKEN_NUMS_TYPE'] = '1'

    import deep_ep

    dist.init_process_group('hccl', device_id=device)
    rank = dist.get_rank()
    tokens = args.tokens
    ids = torch.arange(rank * tokens, (rank + 1) * tokens, dtype=torch.int32, device=device)
    slots = torch.arange(TOPK, device=device)
    routes = expert_ids(ids[:, None], slots, tokens, args.routing)
    weights = torch.tensor([1, 1, 1, 1, 2, 2], dtype=torch.float32, device=device)
    weights = (weights / 8).expand(tokens, -1).contiguous()
    x = make_payload(ids)
    sgl = args.backend == 'sgl'
    backend = (SGL(deep_ep, routes, weights, args.expert_alignment) if sgl else
               A3(deep_ep, routes, weights, args.backend, args.expert_alignment))
    validate = None if sgl else backend.check_backend

    result = backend.dispatch(x)
    recv, recv_weights, handle, _ = result
    if validate is not None:
        validate(result)
    check_dispatch(backend, result, weights, tokens, rank, args.routing)
    if sgl:
        # Normal Combine applies the original top-k weights from its handle.
        combine_input = recv.contiguous()
    else:
        cached_result = backend.dispatch(-x, handle, weights * 2)
        validate(cached_result)
        assert cached_result[2] is handle
        assert torch.equal(cached_result[0], -recv)
        assert torch.equal(cached_result[1], recv_weights * 2)
        del cached_result
        # This API expects expert-weighted contributions. Prepare them outside the timer.
        combine_input = apply_expert_weights(recv, recv_weights)
    combined = backend.combine(combine_input, handle)
    assert combined.dtype == torch.bfloat16 and torch.equal(combined, x), 'Combine mismatch'
    if not sgl:
        weighted = backend.combine(recv, handle, routing_weights=weights)
        assert weighted.dtype == torch.bfloat16 and torch.equal(weighted, x), 'Weighted Combine mismatch'
        eager = backend.combine(recv, handle, routing_weights=weights, defer_epilogue=False)
        assert torch.equal(eager, weighted), 'Eager and deferred weighted Combine mismatch'
        del weighted, eager
    del result, combined
    print(f'CHECK rank={rank} dispatch=PASS combine=PASS cached={"N/A" if sgl else "PASS"}', flush=True)

    flush = torch.zeros(2_000_000_000, dtype=torch.int32, device=device) if args.flush_l2 else None
    if args.profile_dir:
        def direct_combine():
            if sgl:
                return backend.combine(recv, handle)
            return backend.combine(recv, handle, routing_weights=weights, defer_epilogue=False)

        profile_calls(args, flush, lambda: backend.dispatch(x), direct_combine, validate)
        if not sgl:
            backend.buffer.destroy()
        dist.destroy_process_group()
        return

    dispatch = measure(lambda: backend.dispatch(x), args, device, flush, validate)
    cached = None if sgl else measure(lambda: backend.dispatch(x, handle), args, device, flush, validate)
    combine = measure(lambda: backend.combine(combine_input, handle), args, device, flush)
    weighted_combine = combine if sgl else measure(
        lambda: backend.combine(recv, handle, routing_weights=weights), args, device, flush)
    weighted_combine_eager = combine if sgl else measure(
        lambda: backend.combine(recv, handle, routing_weights=weights, defer_epilogue=False), args, device, flush)
    if rank == 0:
        print('RESULT ' + json.dumps(dict(
            backend=args.backend, tokens=tokens, routing=args.routing, warmups=args.warmups, samples=args.samples,
            ranks=ranks, expert_alignment=args.expert_alignment, flush_l2=args.flush_l2,
            fused_recv=args.fused_recv,
            logical_bytes_per_rank=tokens * TOPK * HIDDEN * 2, dispatch=dispatch,
            cached_dispatch=cached, combine=combine, weighted_combine=weighted_combine,
            weighted_combine_eager=weighted_combine_eager)), flush=True)
    if not sgl:
        backend.buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
