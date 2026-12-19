"""Optional A3 superpod transport using SGL's Normal HCCL-window operators."""

import os
from contextlib import nullcontext

import torch
import torch.distributed as dist

from .. import _C
from .ep import EPHandle
from .ep_a3 import EPBufferA3, _AllToAll, _HcclPlan


def _all_supported(group, device, supported):
    # A mixed window/AlltoAllV decision would deadlock the communicator.
    vote = torch.tensor([int(supported)], dtype=torch.int32, device=device)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    return bool(vote.item())


_EXPERTS = 256
_TOKENS = 16384
_HIDDEN = 7168
_TOPK = 6


class _WindowChannel:
    """Serialize access to the communicator scratch area across live handles."""

    def __init__(self, group, device):
        self.group = dist.new_group(ranks=dist.get_process_group_ranks(group), backend='hccl',
                                    use_local_synchronization=True, device_id=device)
        self.last_stream = None
        self.done = None

    def run(self, op, x, weights):
        stream = torch.npu.current_stream()
        if self.done is not None and stream != self.last_stream:
            stream.wait_event(self.done)
        try:
            return op(x, weights)
        finally:
            self.done = stream.record_event()
            self.last_stream = stream

    def close(self):
        if self.done is not None:
            self.done.synchronize()
        dist.destroy_process_group(self.group)


class _Window:
    """One SGL native buffer per EPHandle, including its private send positions."""

    def __init__(self, group, channel, routes, num_experts, alignment, *, fused_recv, profile):
        try:
            import deep_ep_cpp
        except ImportError as exc:
            raise ImportError('A3 window requires SGL deep_ep_cpp and a rebuilt A3 extension. '
                              'See docs/a3_window_benchmark.md') from exc

        self.fused_recv = fused_recv
        self.profile = profile
        self.hidden = _HIDDEN
        self.stream = torch.npu.current_stream()
        rank = group.rank()
        self.group = group
        self.channel = channel
        comm = channel.group._get_backend(routes.device).get_hccl_comm_name(rank)
        if not comm:
            raise RuntimeError('SGL Normal requires a named HCCL communicator')
        self.runtime = deep_ep_cpp.Buffer(rank, group.size(), 0, 0, False, comm)
        if self.runtime.get_num_rdma_ranks() != 1:
            raise RuntimeError('Expected one A3 HCCS domain for SGL Normal')
        self.config = deep_ep_cpp.Config()
        self.routes = routes.long().contiguous()
        self.routes.record_stream(self.stream)
        # SGL stores send_token_idx_small on the runtime, not in the layout
        # tuple. Sharing a runtime between two live handles corrupts replay.
        self.per_rank, _, self.per_expert, self.in_rank, _ = self.runtime.get_dispatch_layout(
            self.routes, num_experts, None, False, False)
        self.num_experts = num_experts
        self.alignment = alignment
        self.src = self.head = self.dispatch_order = None

    def _span(self, name):
        # CPU launch ranges for correlation with device kernels. Never insert
        # a stream synchronization between receive stages.
        if self.profile:
            return torch.profiler.record_function(f'EP{self.group.size()}_window_{name}')
        return nullcontext()

    def prepare_counts(self, matrix):
        # DispatchLayout ignores masked and out-of-range slots. Check both
        # sides of the split matrix before any BF16 window traffic is issued.
        size, rank = self.group.size(), self.group.rank()
        experts = matrix[:, :self.num_experts]
        splits = experts.reshape(size, size, -1).sum(axis=2)
        unique = matrix[:, self.num_experts:]
        rows = self.routes.numel()
        if ((experts < 0).any() or (unique < 0).any() or (unique > _TOKENS).any()
                or (unique > splits).any() or (unique * _TOPK < splits).any()
                or (splits.sum(axis=1) != rows).any() or (splits.sum(axis=0) != rows).any()
                or (experts.sum(axis=0) % self.alignment).any()):
            return False
        # Each AIV stages the routes from one source in UB. Every rank
        # sees the same matrix, so retain the reference path for skewed peers.
        self.fused_recv = self.fused_recv and int(splits.max()) <= _C.a3_window_max_routes
        self.exchange = _AllToAll(self.group, rank, splits[rank], splits[:, rank])
        self.token_ends = unique[:, rank].cumsum().tolist()
        return True

    def _sender_slots(self):
        # AlltoAllV and the public dst slots use stable (peer, token, slot)
        # order. Only the first remote slot for a token/peer is published.
        routes = self.routes
        dest = routes.flatten() // (self.num_experts // self.group.size())
        self.send_pairs = torch.argsort(dest.float(), stable=True)
        peers = dest.index_select(0, self.send_pairs)
        counts = self.send_counts
        offsets = (counts.cumsum(0) - counts).index_select(0, peers)
        slots = torch.arange(dest.numel(), device=dest.device) - offsets
        tokens = self.send_pairs // routes.size(1)
        remote = peers != self.group.rank()
        remote[1:] &= (peers[1:] != peers[:-1]) | (tokens[1:] != tokens[:-1])
        dst = torch.empty_like(routes, dtype=torch.int32)
        dst.view(-1)[self.send_pairs] = torch.where(remote, slots, -1).int()
        return dst

    def _decode_sources(self):
        # SGL Normal writes expert, source rank, round, token, slot order.
        # Sort only the triples to index those rows in source order. The
        # largest key is 128 * 16384 * 6 - 1, represented exactly in FP32.
        tokens, topk = self.routes.shape
        rank, token, slot = self.src.view(-1, 3).unbind(1)
        keys = (rank * tokens + token) * topk + slot
        keys, self.recv_slots = keys.float().sort()
        keys = keys.long()
        ids, columns = keys // topk, keys % topk
        return ids, columns

    def _receiver_metadata(self, ids, columns, rows):
        topk = self.routes.size(1)
        count = self.token_ends[-1]
        if count == ids.numel() and rows == count:
            # Each source token occurs once on this peer.
            slots = torch.arange(topk, device=ids.device)
            indices = torch.where(columns[:, None] == slots, self.recv_slots[:, None], -1)
            return torch.cat((indices, ids[:, None], columns[:, None]), dim=1)
        # Compact repeated tokens and keep the largest matching slot as
        # master. Reserve trailing -1 rows only when requested by the API.
        metadata = ids.new_full((rows, topk + 2), -1)
        first = torch.ones_like(ids, dtype=torch.bool)
        first[1:] = ids[1:] != ids[:-1]
        row = first.long().cumsum(0) - 1
        metadata.view(-1)[row * (topk + 2) + columns] = self.recv_slots
        last = torch.cat((first[1:], first[:1])).nonzero().flatten()
        metadata[:count, topk] = ids.index_select(0, last)
        metadata[:count, topk + 1] = columns.index_select(0, last)
        return metadata

    def make_handle(self, routes, weights, num_sms, do_cpu_sync):
        with self._span('sender_slots'):
            dst = self._sender_slots()
        rows = self.token_ends[-1] if do_cpu_sync else self.group.size() * _TOKENS
        # Keep the prefix transfer identical in both paths. A blocking H2D
        # after launching the receive kernel would wait for that kernel too.
        with self._span('prefix_upload'):
            header = routes.new_tensor(self.token_ends + list(self.counts), dtype=torch.int32)
            ends, counts = header.split((self.group.size(), len(self.counts)))
        if self.fused_recv:
            gates = self._receive_weights(weights)
            with self._span('receive_fused'):
                metadata, self.recv_slots, self.dispatch_order, ordered = _C.a3_window_receive(
                    self.src, self.head, ends, gates, rows)
        else:
            with self._span('source_decode_sort'):
                ids, columns = self._decode_sources()
            with self._span('receiver_slots'):
                metadata = self._receiver_metadata(ids, columns, rows)
            ordered = self.exchange_weights(weights)

        with self._span('handle'):
            handle = EPHandle(True, self.num_experts, self.alignment, routes.size(0), num_sms, routes,
                              rows, self.recv_slots.numel(), list(self.counts), ends,
                              counts.cumsum(0, dtype=torch.int32), counts, metadata, dst, dst.clone())
        return handle, ordered

    def _receive_weights(self, weights):
        if weights is None:
            return None
        with self._span('gate_exchange'):
            self.send_pairs.record_stream(torch.npu.current_stream())
            sent = weights.reshape(-1).index_select(0, self.send_pairs)
            return self.exchange.exchange(sent)

    def exchange_weights(self, weights):
        received = self._receive_weights(weights)
        if received is None:
            return None
        with self._span('weight_reorder'):
            order = self._dispatch_order()
            order.record_stream(torch.npu.current_stream())
            return received.index_select(0, order)

    def _dispatch_order(self):
        if self.dispatch_order is None:
            self.recv_slots.record_stream(torch.npu.current_stream())
            self.dispatch_order = torch.argsort(self.recv_slots.float())
        return self.dispatch_order

    def fallback_plan(self):
        # Only missing inverses are computed. No additional count exchange
        # is needed, even when fallback is first used on replay.
        order = self._dispatch_order()
        return _HcclPlan(self.exchange, self.send_pairs, self.recv_slots, order, torch.argsort(self.send_pairs.float()))

    def _on_stream(self, op, x, weights):
        # Keep SGL's internal tensors on their allocation stream. The caller
        # can still replay on another stream after waiting on the input event.
        current = torch.npu.current_stream()
        if current == self.stream:
            return self.channel.run(op, x, weights)
        self.stream.wait_stream(current)
        with torch.npu.stream(self.stream):
            x.record_stream(self.stream)
            if weights is not None:
                weights.record_stream(self.stream)
            out = self.channel.run(op, x, weights)
        current.wait_stream(self.stream)
        out.record_stream(current)
        return out

    def dispatch(self, x, weights):
        return self._on_stream(self._dispatch, x, weights)

    def _dispatch(self, x, weights):
        # The native binding checks weights but only publishes BF16 rows
        # and source triples. A separate small exchange transfers FP32 gates.
        gates = weights.contiguous() if weights is not None else self.routes.new_zeros(
            self.routes.shape, dtype=torch.float32)
        result = self.runtime.intranode_dispatch(
            x.contiguous(), None, self.routes, gates, self.per_rank, self.in_rank, self.per_expert,
            0, None, None, None, self.alignment, 0, self.config, None, False, False, False, 'bf16')
        rows = result[0]
        if rows.size(0) != self.routes.numel():
            raise RuntimeError(f'SGL received {rows.size(0)} rows, expected {self.routes.numel()}')
        if self.src is None:
            self.counts = result[4]
            self.src, self.head = result[8:10]
        return rows

    def can_combine(self, x, eligible):
        return _all_supported(self.group, x.device, eligible and x.size(1) == self.hidden)

    def combine(self, x, weights):
        return self._on_stream(self._combine, x, weights)

    def _combine(self, x, weights):
        return self.runtime.intranode_combine(
            x.contiguous(), self.routes, weights.contiguous(), self.src, self.head, None)[0]


class EPBufferA3Window(EPBufferA3):
    """HCCL EP with opt-in SGL transport for full, naturally aligned BF16 batches."""

    def _prepare_window(self, x, routes, num_experts, tmax, alignment):
        group = self.group
        supported = (x.device.type == 'npu' and group.size() in (16, 32, 64, 128) and num_experts == _EXPERTS
                     and tmax == _TOKENS and x.shape == (_TOKENS, _HIDDEN) and routes.size(1) == _TOPK
                     and alignment == 128)
        if self._window_channel is None:
            if not _all_supported(group, x.device, supported):
                return None
            # Native operators use the communicator's scratch area as a protocol
            # window. Never let unrelated HCCL collectives overwrite it.
            self._window_channel = _WindowChannel(group, x.device)
        # After group creation the count exchange doubles as the eligibility
        # vote. An unsupported peer contributes zero, including short batches.
        window = None
        if supported:
            window = _Window(group, self._window_channel, routes, num_experts, alignment,
                             fused_recv=self._fused_recv, profile=self._profile_window)
            counts = window.per_expert.view(-1, num_experts).sum(0, dtype=torch.int32)
            window.send_counts = counts.view(group.size(), -1).sum(1)
            local = torch.cat((counts, window.per_rank))
        else:
            local = routes.new_zeros(_EXPERTS + group.size(), dtype=torch.int32)
        gathered = local.new_empty((group.size(), local.numel()))
        gather = getattr(dist, 'all_gather_single', None) or dist.all_gather_into_tensor
        gather(gathered.view(-1), local, group=group)
        if window is None or not window.prepare_counts(gathered.cpu().numpy()):
            return None
        return window

    def destroy(self):
        if self._window_channel is not None:
            self._window_channel.close()
            self._window_channel = None
        super().destroy()

    def __init__(self, *args, **kwargs):
        required = {'DEEPEP_NORMAL_LONG_SEQ_ROUND': '4',
                    'DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS': '4096',
                    'DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ': '1'}
        for name, value in required.items():
            if os.environ.get(name) != value:
                raise ValueError(f'A3 window requires {name}={value}')
        if int(os.environ.get('HCCL_BUFFSIZE', '0')) < 3500:
            raise ValueError('A3 window requires HCCL_BUFFSIZE >= 3500 before process group initialization')
        if os.environ.get('MOE_SHARED_EXPERT_RANK_NUM', '0') != '0':
            raise ValueError('A3 window does not support shared expert ranks')
        if os.environ.get('MOE_EXPERT_TOKEN_NUMS_TYPE', '1') != '1':
            raise ValueError('A3 window requires per-expert counts (MOE_EXPERT_TOKEN_NUMS_TYPE=1)')
        self._window_channel = None
        super().__init__(*args, **kwargs)
        self._profile_window = os.environ.get('DEEP_EP_A3_WINDOW_PROFILE') == '1'
        self._fused_recv = (os.environ.get('DEEP_EP_A3_WINDOW_FUSED_RECV') == '1'
                            and self.group.size() in (16, 32))
        if self._fused_recv:
            if (not hasattr(_C, 'a3_window_receive') or not hasattr(_C, 'a3_window_max_routes')
                    or _C.get_npu_arch() != 2201):
                raise RuntimeError('Fused window receive requires the rebuilt A3 extension on Ascend 910C')
            if os.environ.get('TASK_QUEUE_ENABLE') != '0':
                raise RuntimeError('Set TASK_QUEUE_ENABLE=0 before starting torch_npu for direct DeepJIT launches')
