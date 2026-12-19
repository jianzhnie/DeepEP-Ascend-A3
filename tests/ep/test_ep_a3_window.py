"""Run with torchrun on two or four eight-device A3 nodes with SGL Normal installed."""

import os

import torch
import torch.distributed as dist


def check_receive_plan(handle, reference, fused):
    window = handle._a3_window
    plan = reference._a3_hccl_plan
    assert window.fused_recv == fused
    assert torch.equal(window.recv_slots, plan.recv_slots)
    # Even an unweighted first call must produce the inverse in the fused
    # path. Do not call _dispatch_order() here: that could hide a lazy sort.
    if fused or window.dispatch_order is not None:
        assert torch.equal(window.dispatch_order, plan.dispatch_order)
    assert not hasattr(handle, '_a3_hccl_plan')


def check_fused_boundary(ranks, device):
    """Exercise full UB bands, empty sources, and bit-exact FP32 reordering."""
    from deep_ep import _C

    limit = _C.a3_window_max_routes
    rows = 16384 * 6
    assert limit == 8192
    # All rows belong to expert 0. Twelve sources each fill one UB band,
    # and the other sources have repeated prefix ends. Avoid BF16 traffic.
    native = torch.arange(rows, device=device)
    source, local = native // limit, native % limit
    token = (local + 37) % limit + limit
    slot = local % 6
    triples = torch.stack((source, token, slot), dim=1).int().flatten()
    head = ((torch.arange(256, device=device) + 1) * limit).clamp_max(rows).int()
    order = source * limit + token - limit
    slots = source * limit + (local - 37) % limit
    bits = native.int()
    bits[:4] = bits.new_tensor([-2147483648, 0, 0x7fc12345, 0x7f800000])
    metadata, actual_slots, actual_order, gates = _C.a3_window_receive(
        triples, head, head[:ranks], bits.view(torch.float32), ranks * 16384)
    assert torch.equal(actual_slots, slots) and torch.equal(actual_order, order)
    assert torch.equal(gates.view(torch.int32), bits.index_select(0, order))
    assert torch.equal(metadata[order, slot], native)
    assert torch.equal(metadata[order, 6], source * 16384 + token)
    assert torch.equal(metadata[order, 7], slot)
    assert torch.all(metadata[rows:] == -1)


def check_window(group, device):
    from deep_ep.buffers.ep_a3 import EPBufferA3
    from deep_ep.buffers.ep_a3_window import EPBufferA3Window

    tokens, hidden, topk, experts = 16384, 7168, 6, 256
    config = dict(num_max_tokens_per_rank=tokens, hidden=hidden, num_topk=topk,
                  allow_hybrid_mode=True, allow_multiple_reduction=True, explicitly_destroy=True)
    reference = EPBufferA3(group, **config)
    buffer = EPBufferA3Window(group, **config)
    fused = os.environ.get('DEEP_EP_A3_WINDOW_FUSED_RECV') == '1'
    if fused:
        check_fused_boundary(group.size(), device)
    ids = torch.arange(tokens, device=device)[:, None]
    slots = torch.arange(topk, device=device)
    routes = (ids + 31 * group.rank() + 17 * slots) % experts
    # Some gates cannot round-trip through BF16. The products with the small
    # integer rows below are exactly representable throughout FP32 reduction.
    gates = ((ids + slots * 3) % 13 - 6).float() / 16 + ((ids + group.rank()) % 31).float() / 1024
    assert not torch.equal(gates, gates.bfloat16().float())
    x = ((ids + group.rank()) % 73).bfloat16().expand(-1, hidden).contiguous()
    options = dict(num_experts=experts, expert_alignment=128, do_expand=True, do_zero_padding=True)
    stats = torch.zeros(experts // group.size(), dtype=torch.int32, device=device)
    expected, _, weights, ref, _ = reference.dispatch(x, routes, gates, **options)
    actual, _, received, handle, _ = buffer.dispatch(x, routes, gates, stats, **options)
    check_receive_plan(handle, ref, fused)
    order = handle._a3_window.dispatch_order
    assert torch.equal(actual, expected) and torch.equal(received, weights)
    assert torch.equal(stats, ref.num_unaligned_recv_tokens_per_expert)
    assert handle.num_recv_tokens_per_expert_list == ref.num_recv_tokens_per_expert_list
    for field in ('recv_src_metadata', 'dst_buffer_slot_idx', 'dst_gsge_idx',
                  'psum_num_recv_tokens_per_rank', 'psum_num_recv_tokens_per_expert'):
        assert torch.equal(getattr(handle, field), getattr(ref, field)), field
    del actual

    # Another live handle must not overwrite the original send positions.
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        other = buffer.dispatch(x, (routes + 7) % experts, **options)[3]
    assert other._a3_window.channel is handle._a3_window.channel
    assert other._a3_window.stream != handle._a3_window.stream
    indices = torch.arange(handle.num_expanded_tokens, device=device)
    rows = ((indices + group.rank()) % 31 - 15).bfloat16()[:, None].expand(-1, hidden).contiguous()
    target = reference.combine(rows, ref, routing_weights=-gates)[0]
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        replay = buffer.dispatch(-x, handle=handle, topk_weights=-gates, do_expand=True,
                                 defer_epilogue=True, async_with_compute_stream=True)
        actual, _, received, cached = replay.current_stream_wait(release_handle=True)
        result, _, event = buffer.combine(rows, cached, routing_weights=-gates, async_with_compute_stream=True)
    event.current_stream_wait()
    assert cached is handle and torch.equal(actual, -expected) and torch.equal(received, -weights)
    assert cached._a3_window.dispatch_order is order
    assert torch.equal(result, target)
    assert not hasattr(handle, '_a3_hccl_plan')
    deferred = buffer.combine(rows, handle, routing_weights=-gates, defer_epilogue=True)
    assert torch.equal(deferred.current_stream_wait(release_handle=True)[0], target)
    plan = handle._a3_hccl_plan
    # Only one rank delays its reduction. Peers must still agree on transport.
    delay = group.rank() == 0
    mixed = buffer.combine(rows, handle, routing_weights=-gates, defer_epilogue=delay)
    if delay:
        mixed = mixed.current_stream_wait(release_handle=True)
    assert torch.equal(mixed[0], target)
    assert handle._a3_hccl_plan is plan
    del expected, actual, rows, result, target, mixed

    # Same token routed to several experts on one peer, including boundaries
    # between ranks. With no gates the first send has no AlltoAllV at all.
    # Reverse expert order relative to slot order to exercise ordered insertion.
    grouped = (ids + group.rank() * 31 - slots) % experts
    # Rotate one route across sources. Per-expert totals stay aligned, but
    # source intervals and gate offsets now include non-tile-aligned tails.
    grouped[0, 0] = (31 * ((group.rank() + 1) % group.size())) % experts
    expected, _, _, ref, _ = reference.dispatch(x, grouped, do_cpu_sync=False, **options)
    actual, _, _, multi, _ = buffer.dispatch(x, grouped, do_cpu_sync=False, **options)
    check_receive_plan(multi, ref, fused)
    assert torch.equal(actual, expected)
    assert multi.num_recv_tokens == ref.num_recv_tokens and multi.num_expanded_tokens == ref.num_expanded_tokens
    for field in ('recv_src_metadata', 'dst_buffer_slot_idx', 'dst_gsge_idx',
                  'psum_num_recv_tokens_per_rank', 'psum_num_recv_tokens_per_expert'):
        assert torch.equal(getattr(multi, field), getattr(ref, field)), field
    del actual, expected

    # The first replay with a different width builds only the fallback
    # permutations. Switching back to full width must retain the native handle.
    short = x[:, :64].contiguous()
    expected, _, weights, _, _ = reference.dispatch(short, handle=ref, topk_weights=gates, do_expand=True)
    actual, _, received, cached, _ = buffer.dispatch(short, handle=multi, topk_weights=gates, do_expand=True)
    assert cached is multi and torch.equal(expected, actual) and torch.equal(weights, received)
    plan = multi._a3_hccl_plan
    actual, _, received, cached, _ = buffer.dispatch(-x, handle=multi, topk_weights=-gates, do_expand=True)
    assert cached is multi and cached._a3_hccl_plan is plan and torch.equal(received, -weights)
    assert torch.equal(actual[:, :64], -expected)
    del actual

    if fused:
        # Exercise the actual fused gate writes for repeated destinations and
        # compare compact metadata with the valid prefix of the padded handle.
        actual, _, received, compact, _ = buffer.dispatch(x, grouped, gates, **options)
        check_receive_plan(compact, ref, True)
        assert torch.equal(received, weights) and torch.equal(actual[:, :64], expected)
        valid = compact.num_recv_tokens
        assert valid == ref.psum_num_recv_tokens_per_rank[-1].item()
        assert torch.equal(compact.recv_src_metadata, ref.recv_src_metadata[:valid])
        del actual, compact

        # Each sender targets six peers. The batch is balanced and aligned
        # globally, but each nonempty source interval exceeds the UB limit.
        local = experts // group.size()
        concentrated = ((ids % local) + (group.rank() + 1 + slots) * local) % experts
        expected, _, weights, ref, _ = reference.dispatch(x, concentrated, gates, **options)
        actual, _, received, skew, _ = buffer.dispatch(x, concentrated, gates, **options)
        check_receive_plan(skew, ref, False)
        assert torch.equal(actual, expected) and torch.equal(received, weights)
        del expected, actual, skew

    # Only one sender masks a slot. Every rank must use AlltoAllV.
    sparse = routes.clone()
    if group.rank() == 0:
        sparse[0, 0] = -1
    fallback, _, _, masked, _ = buffer.dispatch(x, sparse, **options)
    assert getattr(masked, '_a3_window', None) is None
    assert torch.equal(fallback, reference.dispatch(x, sparse, **options)[0])
    # A single short sender must participate in the count collective too.
    n = tokens - int(group.rank() == 0)
    short_batch = buffer.dispatch(x[:n], routes[:n], **options)
    assert getattr(short_batch[3], '_a3_window', None) is None
    assert torch.equal(short_batch[0], reference.dispatch(x[:n], routes[:n], **options)[0])
    buffer.destroy()
    reference.destroy()


if __name__ == '__main__':
    import torch_npu  # noqa: F401

    os.environ['DEEP_EP_PORT_A3'] = 'window'
    device = torch.device('npu', int(os.environ['LOCAL_RANK']))
    torch.npu.set_device(device)
    dist.init_process_group('hccl', device_id=device)
    try:
        assert dist.get_world_size() in (16, 32)
        check_window(dist.group.WORLD, device)
        dist.barrier()
        if dist.get_rank() == 0:
            print('RESULT PASS', flush=True)
    finally:
        dist.destroy_process_group()
