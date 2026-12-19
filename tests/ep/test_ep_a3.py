"""A3 subgroup, sparse routing, cached replay and training collectives."""
import os
from datetime import timedelta
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import deep_ep
from deep_ep.buffers.ep_a3 import EPBufferA3
from deep_ep.buffers.ep_a3_fused import EPBufferA3Fused


def test_a3_fused_layout():
    rng = np.random.default_rng(0)
    ranks, experts = 4, 5
    for case in range(200):
        alignment = (1, 4, 128)[case % 3]
        counts = rng.integers(0, 7, size=(ranks, ranks, experts))
        if case % 2:
            counts[0] = 0
        starts, offsets, expanded, ends = EPBufferA3Fused.compute_layout(counts, alignment)
        expected_expanded = 0
        for dst in range(ranks):
            cursor = 0
            for expert in range(experts):
                cursor = alignment * ((cursor + alignment - 1) // alignment)
                assert starts[dst, expert] == cursor
                for src in range(ranks):
                    assert offsets[dst, src, expert] == cursor
                    cursor += int(counts[src, dst, expert])
                assert ends[dst, expert] == cursor
            expected_expanded = max(expected_expanded, alignment * ((cursor + alignment - 1) // alignment))
        assert expanded == expected_expanded


def _assert_device_layout_matches_host(buffer, routes, num_experts, alignment):
    expected = buffer._build_dispatch_layout_host(routes, num_experts, alignment)
    actual = buffer._build_dispatch_layout_device(routes, num_experts, alignment)
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    assert actual.expanded_rows == expected.expanded_rows
    assert actual.expected_rows == expected.expected_rows
    assert actual.aligned_counts == expected.aligned_counts
    for field in ('plan', 'tokens', 'weight_indices', 'expert_counts', 'expert_ends', 'remote_slots'):
        assert torch.equal(getattr(actual, field), getattr(expected, field)), field


class _CPUEvent:
    def current_stream_wait(self):
        pass


class _CPUBuffer(EPBufferA3):
    capture = staticmethod(_CPUEvent)

    def get_theoretical_num_sms(self, num_experts, num_topk):
        return 1


def _run_rank(global_rank, init_file, backend):
    cpu = backend == 'gloo'
    device = torch.device('cpu') if cpu else torch.device(f'npu:{global_rank}')
    if not cpu:
        torch.npu.set_device(device)
    with torch.no_grad():
        dist.init_process_group(backend, init_method=f'file://{init_file}', rank=global_rank, world_size=3,
                                timeout=timedelta(seconds=90))
        group = dist.new_group([1, 2], timeout=timedelta(seconds=90))
        if global_rank in (1, 2):
            buffer_class = _CPUBuffer if cpu else deep_ep.EPBuffer
            _test_group(buffer_class, group, device)
        dist.barrier()
        dist.destroy_process_group()


def _test_group(buffer_class, group, device):
    rank = group.rank()
    hidden, alignment = 32, 4
    fused = issubclass(buffer_class, EPBufferA3Fused)
    if fused:
        # A local library error must be reported to the healthy peer before bootstrap.
        bad_library = {'DEEP_EP_SHMEM_LIBRARY': '/missing-test-library/libshmem.so'} if rank == 0 else {}
        with patch.dict(os.environ, bad_library), pytest.raises(ValueError, match='configuration failed on group rank 0'):
            buffer_class(group, num_max_tokens_per_rank=8, hidden=hidden, num_topk=2, explicitly_destroy=True)
    allocation_plan = 0
    if device.type == 'npu':
        allocation_plan = deep_ep.BufferAllocator()
        redundant = allocation_plan.allocate((3, hidden), torch.float32)
        bf16_redundant = allocation_plan.allocate((3, 2, hidden // 2), torch.bfloat16)
    else:
        redundant = torch.empty((3, hidden), device=device)
        bf16_redundant = torch.empty((3, 2, hidden // 2), dtype=torch.bfloat16, device=device)
    buffer = buffer_class(group, num_max_tokens_per_rank=8, hidden=hidden, num_topk=2,
                          lb_allocation_plan_or_num_bytes=allocation_plan,
                          deterministic=True, explicitly_destroy=True)
    x = torch.full((2, hidden), rank + 1, dtype=torch.bfloat16, device=device)
    routes = torch.tensor([[2, -1], [3, 2]] if rank == 0 else [[-1, -1], [-1, -1]],
                          dtype=torch.int64, device=device)
    if fused:
        noncontiguous = torch.tensor([[2, 3, -1], [2, 1, 4]], dtype=torch.int32, device=device).T
        for candidate, aligned in ((routes, alignment), (routes[:0], 1),
                                   (noncontiguous if rank else routes[:0], 3),
                                   (routes, buffer.num_expanded_max + 1)):
            _assert_device_layout_matches_host(buffer, candidate, 4, aligned)
    weights = torch.tensor([[1.0, 0.0], [2.0, 3.0]] if rank == 0 else [[0.0, 0.0], [0.0, 0.0]],
                           device=device)
    stats = torch.zeros(2, dtype=torch.int32, device=device)
    options = dict(num_experts=4, expert_alignment=alignment, do_expand=True, do_zero_padding=True)
    expanded, _, received_weights, handle, _ = buffer.dispatch(
        x, routes, weights, cumulative_local_expert_recv_stats=stats, **options)
    saved = expanded.clone()
    assert handle.num_recv_tokens == 2 * rank
    assert stats.tolist() == ([2, 1] if rank else [0, 0])
    assert handle.num_expanded_tokens == 8 * rank
    if fused:
        layout = handle._a3_shmem_layout
        # Rank 0 receives no rows and still sees rank 1's need for padding.
        assert layout.group_has_padding
        rec = buffer.records[:layout.expanded_rows]
        metadata, psum_rank = buffer._dispatch_metadata_device(rec, layout, routes.size(1), alignment)
        assert torch.equal(metadata, handle.recv_src_metadata)
        assert torch.equal(psum_rank, handle.psum_num_recv_tokens_per_rank)
        if rank:
            # Preserve the total count, but duplicate one source slot or let
            # the slot cross a token boundary. Neither record can be accepted.
            for bad_slot in (0, routes.size(1)):
                bad = rec.clone()
                bad[1, 0] = bad[0, 0]
                bad[1, 1] = bad_slot
                assert buffer._dispatch_metadata_device(bad, layout, routes.size(1), alignment) is None
                valid_rows = buffer._dispatch_rows(bad, layout.expected_rows)
                with pytest.raises(RuntimeError, match='source record'):
                    buffer._dispatch_metadata(bad, valid_rows, routes.size(1))
        with patch.object(buffer, '_can_decode_on_device', return_value=False):
            padded_ref, _, padded_weights, padded_ref_handle, _ = buffer.dispatch(
                x, routes.clone(), weights, **options)
        assert torch.equal(expanded, padded_ref)
        assert torch.equal(received_weights, padded_weights)
        assert torch.equal(handle.recv_src_metadata, padded_ref_handle.recv_src_metadata)

        dense_options = dict(options, expert_alignment=None)
        dense, _, dense_weights, dense_handle, _ = buffer.dispatch(x, routes, weights, **dense_options)
        with patch.object(buffer, '_can_decode_on_device', return_value=False):
            ref, _, ref_weights, ref_handle, _ = buffer.dispatch(
                x.T.contiguous().T, routes.clone(), weights.T.contiguous().T, **dense_options)
        assert torch.equal(dense, ref)
        assert torch.equal(dense_weights, ref_weights)
        assert torch.equal(dense_handle.recv_src_metadata, ref_handle.recv_src_metadata)
        assert dense_handle.num_recv_tokens == ref_handle.num_recv_tokens
        assert torch.equal(dense_handle.psum_num_recv_tokens_per_rank,
                           ref_handle.psum_num_recv_tokens_per_rank)
        _, _, _, padded_handle, _ = buffer.dispatch(x, routes.clone(), weights,
                                                     do_cpu_sync=False, **dense_options)
        assert padded_handle.num_recv_tokens == buffer.table_rows
        valid_tokens = dense_handle.num_recv_tokens
        assert torch.equal(padded_handle.recv_src_metadata[:valid_tokens], dense_handle.recv_src_metadata)
        assert torch.all(padded_handle.recv_src_metadata[valid_tokens:] == -1)

        # Alignment 1 normally enqueues the device plan before the host reads
        # its header. An overflowing plan still falls back on every rank.
        with patch.object(buffer, 'num_expanded_max', 1):
            overflow, _, _, overflow_handle, _ = buffer.dispatch(x, routes.clone(), weights, **dense_options)
        assert hasattr(overflow_handle, '_a3_hccl_plan')
        recovered, _, _, recovered_handle, _ = buffer.dispatch(x, routes.clone(), weights, **dense_options)
        assert hasattr(recovered_handle, '_a3_shmem_layout')
        assert torch.equal(overflow, dense)
        assert torch.equal(recovered, dense)

    replay_stats = torch.zeros_like(stats)
    replay = buffer.dispatch(x * 2, topk_weights=weights * 2, handle=handle, do_expand=True,
                             cumulative_local_expert_recv_stats=replay_stats,
                             previous_event=buffer.capture(), async_with_compute_stream=True,
                             defer_epilogue=True)
    assert replay_stats.tolist() == [0, 0]
    if device.type == 'npu':
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            replay_x, _, replay_weights, replay_handle = replay.wait()
            replay_done = buffer.capture()
        replay_done.current_stream_wait()
    else:
        replay_x, _, replay_weights, replay_handle = replay.wait()
    assert replay_handle is handle
    assert replay_stats.tolist() == stats.tolist()
    assert torch.equal(expanded, saved)
    assert torch.equal(replay_x, saved * 2)
    assert torch.equal(replay_weights, received_weights * 2)

    # Owner-side gates differ from the returned expert weights. The masked
    # gate is NaN, and valid gains exercise FP32 products before BF16 rounding.
    gates = torch.tensor([[0.33337, float('nan')], [-0.27178, 0.70123]],
                         dtype=torch.float32, device=device).T.contiguous().T
    factors = torch.arange(1, expanded.size(0) + 1, dtype=torch.int32, device=device).bfloat16()
    expert_rows = expanded * factors[:, None]
    weighted_pending = buffer.combine(expert_rows, handle, received_weights, routing_weights=gates,
                                      async_with_compute_stream=True, defer_epilogue=True)
    weighted_fp32, _, _ = buffer.combine(expert_rows, handle, routing_weights=gates, use_fp32_output=True)
    expected_weighted = torch.zeros_like(x, dtype=torch.float32)
    if rank == 0:
        expected_weighted[0] = gates[0, 0]
        expected_weighted[1] = 5 * gates[1, 0] + 2 * gates[1, 1]
    if device.type == 'npu':
        with torch.npu.stream(stream):
            weighted, returned = weighted_pending.wait()
            weighted_done = buffer.capture()
        weighted_done.current_stream_wait()
    else:
        weighted, returned = weighted_pending.wait()
    assert torch.equal(weighted, expected_weighted.bfloat16())
    assert torch.equal(weighted_fp32, expected_weighted)
    assert torch.equal(returned, weights)

    third_x, _, _, _, _ = buffer.dispatch(x * 3, handle=handle, do_expand=True)
    assert torch.equal(third_x, saved * 3)
    assert torch.equal(replay_x, saved * 2)

    pending = buffer.combine(
        replay_x, replay_handle, replay_weights, previous_event=buffer.capture(), defer_epilogue=True)
    bias = (torch.ones_like(x), torch.full_like(x, 2))
    combined_bias, no_weights, _ = buffer.combine(expanded, handle, bias=bias)
    combined_fp32, _, _ = buffer.combine(expanded, handle, use_fp32_output=True)
    combined, combined_weights = pending.wait()
    expected = torch.tensor([2, 4] if rank == 0 else [0, 0], dtype=torch.bfloat16, device=device)
    assert torch.equal(combined, expected[:, None].expand_as(x))
    assert torch.equal(combined_weights, weights * 2)
    assert torch.equal(combined_bias, expected[:, None].expand_as(x) / 2 + 3)
    assert combined_fp32.dtype == torch.float32
    assert torch.equal(combined_fp32, (expected[:, None].expand_as(x) / 2).float())
    assert no_weights is None

    # Change routing on one peer while the other reuses its routing tensor.
    changed = torch.full_like(routes, -1) if rank == 0 else routes
    empty_x, _, empty_weights, empty_handle, _ = buffer.dispatch(x, changed, weights, **options)
    assert empty_x.numel() == empty_weights.numel() == 0
    combined, combined_weights, _ = buffer.combine(empty_x, empty_handle, empty_weights)
    assert torch.count_nonzero(combined).item() == torch.count_nonzero(combined_weights).item() == 0

    if fused:
        # A saved handle owns its route even after dispatch replaced the implicit cache.
        with patch.object(buffer, '_build_dispatch_layout', side_effect=AssertionError('unexpected layout rebuild')):
            replay_x, _, _, replay_handle, _ = buffer.dispatch(x, handle=handle, do_expand=True)
        assert replay_handle is handle
        assert torch.equal(replay_x, saved)

    if rank:
        x, routes, weights = x[:0], routes[:0], weights[:0]
    expanded, _, received_weights, sparse_handle, _ = buffer.dispatch(x, routes, weights, **options)
    back, back_weights, _ = buffer.combine(expanded, sparse_handle, received_weights, use_fp32_output=True)
    assert back.shape == x.shape and back.dtype == torch.float32
    assert torch.equal(back_weights, weights)

    fallback_options = options
    if hasattr(buffer, 'num_expanded_max'):
        fallback_options = dict(options, expert_alignment=buffer.num_expanded_max + 1)
    expanded, _, received_weights, sparse_handle, _ = buffer.dispatch(x, routes, weights, **fallback_options)
    if hasattr(buffer, 'num_expanded_max'):
        assert hasattr(sparse_handle, '_a3_hccl_plan')
    back, back_weights, _ = buffer.combine(expanded, sparse_handle, received_weights)
    assert back.shape == x.shape
    assert torch.equal(back_weights, weights)

    mapping = torch.tensor([[2, 2, -1], [1, 0, 2]], device=device, dtype=torch.int32)
    experts = torch.full((2, hidden), 2 * rank, dtype=torch.float32, device=device)
    experts[1].add_(1)
    redundant.fill_(-1.0)
    bf16_redundant.fill_(-1.0)
    buffer.lb_prefetch_weights([redundant, bf16_redundant], [experts, experts.bfloat16()], mapping).wait()
    assert redundant[:, 0].tolist() == ([2.0, 2.0, -1.0] if rank == 0 else [1.0, 0.0, 2.0])
    assert torch.equal(bf16_redundant.view_as(redundant), redundant.bfloat16())
    expert_grads = torch.ones_like(experts)
    grad_scale = torch.tensor([1, 2, 3], device=device)[:, None]
    buffer.lb_reduce_grads(redundant * grad_scale, expert_grads, mapping).wait()
    assert expert_grads[:, 0].tolist() == ([1.0, 2.0] if rank == 0 else [13.0, 1.0])
    assert deep_ep.get_logical_domain_size(buffer) == (1, 2)
    assert deep_ep.get_physical_domain_size(buffer) == (2, 1)
    if device.type == 'npu':
        assert deep_ep.get_logical_domain_size(group) == (1, 2)
        assert deep_ep.get_physical_domain_size(group) == (2, 1)
    buffer.destroy()
    if fused:
        reopened = buffer_class(group, num_max_tokens_per_rank=8, hidden=hidden, num_topk=2,
                                explicitly_destroy=True)
        reopened.destroy()


@pytest.mark.parametrize('backend', ['gloo', 'hccl'] if os.getenv('DEEP_EP_TEST_A3_NPU') == '1' else ['gloo'])
def test_a3_training_collectives(tmp_path, backend):
    mp.spawn(_run_rank, args=(str(tmp_path / 'rendezvous'), backend), nprocs=3, join=True)
