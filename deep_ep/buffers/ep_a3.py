"""HCCL AlltoAllV expert-parallel backend for Ascend 910C (A3)."""

from math import prod
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist

from .allocator import BufferAllocator
from .base import BufferBase
from .ep import EPBuffer, EPHandle
from ..utils.event import EventOverlap


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class _AllToAll:
    """A reversible AlltoAllV schedule, including participants with no data."""

    def __init__(self, group, rank, send, recv):
        self.group = group
        self.rank = rank
        self.send = list(send)
        self.recv = list(recv)

    def reverse(self):
        return _AllToAll(self.group, self.rank, self.recv, self.send)

    def exchange(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.send) == 1:
            return x
        send, recv = self.send, self.recv
        recv_rows = sum(recv)
        # A local dummy self-send keeps both buffers backed by storage when only
        # one side is empty. Every rank still issues the same collective.
        padded = x.size(0) == 0 or recv_rows == 0
        if padded:
            send, recv = send.copy(), recv.copy()
            send_offset = sum(send[:self.rank])
            x = torch.cat((x[:send_offset], x.new_zeros((1, *x.shape[1:])), x[send_offset:]))
            send[self.rank] += 1
            recv[self.rank] += 1
        output = x.new_empty((recv_rows + int(padded), *x.shape[1:]))
        dist.all_to_all_single(output, x.contiguous(), recv, send, group=self.group)
        if padded:
            recv_offset = sum(recv[:self.rank])
            return torch.cat((output[:recv_offset], output[recv_offset + 1:]))
        return output


class EPBufferA3(BufferBase):
    """A3 BF16 expanded dispatch, combine, and load-balancing collectives."""

    def __init__(self,
                 group: dist.ProcessGroup,
                 num_bytes: Optional[int] = None,
                 num_max_tokens_per_rank: int = 0,
                 hidden: int = 0,
                 num_topk: int = 0,
                 use_fp8_dispatch: bool = False,
                 lb_allocation_plan_or_num_bytes: Union[BufferAllocator, int] = 0,
                 deterministic: bool = False,
                 allow_hybrid_mode: bool = True,
                 allow_multiple_reduction: bool = True,
                 prefer_overlap_with_compute: bool = True,
                 sl_idx: Optional[int] = None,
                 num_allocated_qps: int = 0,
                 num_cpu_timeout_secs: int = 300, num_gpu_timeout_secs: int = 100,
                 explicitly_destroy: bool = False,
                 *, use_huge1g_page: bool = True):
        if not allow_multiple_reduction or use_fp8_dispatch:
            raise ValueError('A3 EP requires BF16 dispatch and allow_multiple_reduction=True')
        if sl_idx is not None or num_allocated_qps != 0:
            raise NotImplementedError('RDMA service levels and QP configuration are unavailable on A3')
        self.group = group
        self.rank_idx = group.rank()
        self.num_ranks = group.size()
        if self.rank_idx < 0 or self.num_ranks < 1:
            raise ValueError('An A3 EP buffer requires membership in its process group')
        self.deterministic = deterministic
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.hidden = hidden
        self.num_topk = num_topk
        self.num_bytes = num_bytes or 0
        self.allow_hybrid_mode = allow_hybrid_mode
        self.allow_multiple_reduction = allow_multiple_reduction
        self.prefer_overlap_with_compute = prefer_overlap_with_compute
        self.num_allocated_qps = 0
        self.num_scaleout_ranks = 1
        self.num_scaleup_ranks = self.num_nvlink_ranks = self.num_ranks
        self.num_rdma_ranks = self.num_ranks
        self.scaleout_rank_idx = 0
        self.scaleup_rank_idx = self.rank_idx
        self._handle_owner = object()
        self._destroyed = False
        super().__init__(explicitly_destroy)
        plan = lb_allocation_plan_or_num_bytes
        self.num_lb_bytes = plan.num_bytes if isinstance(plan, BufferAllocator) else plan
        if not isinstance(self.num_lb_bytes, int) or self.num_lb_bytes < 0:
            raise ValueError('LB storage size must be a nonnegative integer')
        self.lb_storage = (torch.empty(self.num_lb_bytes, dtype=torch.uint8, device='npu')
                           if self.num_lb_bytes or isinstance(plan, BufferAllocator) else None)
        if isinstance(plan, BufferAllocator):
            plan.materialize(self.lb_storage)

    @staticmethod
    def get_buffer_size_hint(group: dist.ProcessGroup, num_max_tokens_per_rank: int,
                             hidden: int, num_topk: int = 0, use_fp8_dispatch: bool = False,
                             allow_hybrid_mode: bool = True,
                             allow_multiple_reduction: bool = True) -> int:
        """HCCL allocates its temporary tensors per operation."""
        return 0

    def destroy(self) -> None:
        self._destroyed = True
        self.lb_storage = None

    def get_error_status(self):
        return None

    def get_recoverable_error_status(self):
        return None

    def clear_error_status(self) -> None:
        if self._destroyed:
            raise RuntimeError('A3 EP buffer has been destroyed')

    def reset(self) -> None:
        self.barrier(wait_comm_stream=True, with_cpu_sync=True)

    def print_memory_usage(self) -> None:
        print(f'A3 EP rank {self.rank_idx}: {self.num_lb_bytes} bytes of LB storage')

    def barrier(self, wait_comm_stream=True, with_cpu_sync=False, sequential=True, context_idx=None) -> None:
        self._wait(None)
        if context_idx is not None:
            raise ValueError('A3 EP uses one communication group')
        dist.barrier(group=self.group)
        if with_cpu_sync:
            torch.npu.current_stream().synchronize()

    @staticmethod
    def get_comm_stream():
        return torch.npu.current_stream()

    def get_theoretical_num_sms(self, num_experts: int, num_topk: int, *args, **kwargs) -> int:
        return self.lb_get_theoretical_num_sms()

    @staticmethod
    def lb_get_theoretical_num_sms() -> int:
        import deep_ep._C as _C
        return _C.get_num_ai_cores()

    def get_theoretical_num_qps(self, num_sms: int) -> int:
        return 0

    def get_physical_domain_size(self) -> Tuple[int, int]:
        return self.num_rdma_ranks, 1

    def get_logical_domain_size(self, allow_hybrid_mode=None) -> Tuple[int, int]:
        return self.num_scaleout_ranks, self.num_scaleup_ranks

    capture = staticmethod(EPBuffer.capture)

    def _wait(self, previous_event):
        if self._destroyed:
            raise RuntimeError('A3 EP buffer has been destroyed')
        if previous_event is not None:
            previous_event.current_stream_wait()

    def _finish(self, epilogue, async_with_compute_stream, defer_epilogue, inputs=()):
        if not defer_epilogue:
            result = epilogue()
            return *result, EventOverlap(self.capture() if async_with_compute_stream else None)
        npu_inputs = tuple(t for t in inputs if t is not None and t.device.type == 'npu')
        launch_stream = torch.npu.current_stream() if npu_inputs else None

        def finish_on_wait():
            if launch_stream is not None:
                current = torch.npu.current_stream()
                if current != launch_stream:
                    for tensor in npu_inputs:
                        if tensor.numel():
                            tensor.record_stream(current)
            return epilogue()

        event = EventOverlap(self.capture())
        event.register_hook_after_wait(finish_on_wait)
        return event

    def _check_handle(self, handle):
        if getattr(handle, '_a3_owner', None) is not self._handle_owner:
            raise ValueError('EP handle must belong to this A3 buffer')

    def _dispatch_params(self, x, topk_idx, num_experts, num_max_tokens_per_rank,
                         expert_alignment, num_sms, handle, do_cpu_sync):
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or x.size(1) == 0:
            raise ValueError('A3 dispatch requires a 2-D BF16 activation tensor with positive hidden size')
        if handle is not None:
            self._check_handle(handle)
            if topk_idx is not None or do_cpu_sync:
                raise ValueError('Cached dispatch uses the handle routing and requires do_cpu_sync=False')
            for requested, saved in ((num_experts, handle.num_experts),
                                     (num_max_tokens_per_rank, handle.num_max_tokens_per_rank),
                                     (expert_alignment, handle.expert_alignment)):
                if requested is not None and requested != saved:
                    raise ValueError('Cached dispatch parameters must match the handle')
            topk_idx = handle.topk_idx
            num_experts = handle.num_experts
            num_max_tokens_per_rank = handle.num_max_tokens_per_rank
            expert_alignment = handle.expert_alignment
            num_sms = handle.num_sms
            do_cpu_sync = False
        else:
            if num_max_tokens_per_rank is None:
                num_max_tokens_per_rank = self.num_max_tokens_per_rank
            if expert_alignment is None:
                expert_alignment = 1
            do_cpu_sync = True if do_cpu_sync is None else bool(do_cpu_sync)
        if (topk_idx is None or topk_idx.ndim != 2 or topk_idx.size(0) != x.size(0)
                or topk_idx.size(1) == 0 or topk_idx.device != x.device
                or topk_idx.dtype not in (torch.int32, torch.int64)):
            raise ValueError('Expected integral topk_idx of shape [num_tokens, num_topk] on the activation device')
        if num_experts is None or num_experts <= 0 or num_experts % self.num_ranks:
            raise ValueError('num_experts must be a positive multiple of the group size')
        if num_max_tokens_per_rank <= 0 or x.size(0) > num_max_tokens_per_rank or expert_alignment <= 0:
            raise ValueError('Invalid max tokens per rank or expert alignment')
        num_sms = num_sms or self.get_theoretical_num_sms(num_experts, topk_idx.size(1))
        return topk_idx, num_experts, num_max_tokens_per_rank, expert_alignment, num_sms, do_cpu_sync

    @staticmethod
    def _check_dispatch_inputs(topk_idx, weights, stats, num_local_experts):
        if weights is not None and (weights.shape != topk_idx.shape or weights.dtype != torch.float32
                                    or weights.device != topk_idx.device):
            raise ValueError('Expected FP32 topk_weights matching the routing tensor')
        if stats is not None and (stats.shape != (num_local_experts,) or stats.device != topk_idx.device
                                  or stats.dtype not in (torch.int32, torch.int64)):
            raise ValueError('Expected one integer receive counter per local expert on the routing device')

    @staticmethod
    def _combine_bias(bias_0, bias_1):
        if bias_0 is None:
            return bias_1.float() if bias_1 is not None else None
        return bias_0.float() + bias_1.float() if bias_1 is not None else bias_0.float()

    def _exchange(self, counts):
        if self.num_ranks == 1:
            send = counts.tolist()
            return _AllToAll(self.group, self.rank_idx, send, send)
        counts = counts.to(torch.int32).contiguous()
        recv = torch.empty_like(counts)
        dist.all_to_all_single(recv, counts, group=self.group)
        return _AllToAll(self.group, self.rank_idx, counts.tolist(), recv.tolist())

    @staticmethod
    def _grouped_reduce(data: torch.Tensor, group_id: torch.Tensor) -> torch.Tensor:
        """Bit-identical copy of `deep_ep.utils.refs.combine`'s intra-rank grouped reduce."""
        num_tokens, num_topk, hidden = data.shape
        # float32 keys keep the stable sort on AiCore (int argsort runs on AiCPU).
        group_id, src_indices = torch.sort(group_id.to(torch.float32), dim=-1, stable=True)
        transformed_src_indices = (
            (src_indices + torch.arange(0, num_tokens, device=data.device).unsqueeze(-1) * num_topk).flatten())
        data = data.reshape(-1, hidden)[transformed_src_indices].view(num_tokens, num_topk, hidden)
        # The accumulation order (fp32, sequential in sorted k) is what has to stay
        # bit-identical; how the run ends are scattered does not. Applying the mask with
        # `torch.where` over the whole row block rather than two `nonzero` + advanced-index
        # writes per step removes 16 device-to-host round trips from an 8-step loop, which
        # measured 12.9 ms of the 25 ms combine.
        accum = torch.zeros((num_tokens, hidden), dtype=torch.float32, device=data.device)
        zero_f32 = torch.zeros((), dtype=torch.float32, device=data.device)
        zero_row = torch.zeros((1, 1), dtype=data.dtype, device=data.device)
        for i in range(num_topk):
            if i == num_topk - 1:
                # The last sorted slot always ends its run: no mask needed.
                accum.add_(data[:, i, :])
                data[:, i, :] = accum.to(data.dtype)
                break
            is_break = (group_id[:, i] != group_id[:, i + 1]).unsqueeze(-1)
            # `add_` with the bf16 operand: same fp32 accumulation order, but the cast
            # happens in the kernel instead of materialising a [num_tokens, hidden]
            # fp32 temporary per step (measured 8.9 -> 8.1 ms for the whole reduce).
            accum.add_(data[:, i, :])
            data[:, i, :] = torch.where(is_break, accum.to(data.dtype), zero_row)
            accum = torch.where(is_break, zero_f32, accum)
        result = torch.empty_like(data)
        result.reshape(-1, hidden)[transformed_src_indices] = data.reshape(-1, hidden)
        return result.view(num_tokens, num_topk, hidden)

    @staticmethod
    def _ordered_accumulate(data: torch.Tensor, initial_value: Optional[torch.Tensor] = None,
                            use_fp32_output: bool = False) -> torch.Tensor:
        """Bit-identical copy of `deep_ep.utils.refs.ordered_accumulate`."""
        num_topk = data.shape[1]
        if initial_value is None:
            result = torch.zeros((data.shape[0], data.shape[2]), dtype=torch.float32, device=data.device)
        else:
            result = initial_value.clone()
        for i in range(num_topk):
            # `add_` with the bf16 slice keeps the fp32 summation order but drops the
            # per-step fp32 temporary (measured 3.26 -> 2.32 ms). `torch.sum(dim=1,
            # dtype=float32)` is faster still (1.94 ms) and matched bitwise on the
            # benchmark shape, but it cannot take the bias as a starting value and its
            # internal reduction order is not ours to fix, so it is not used.
            result.add_(data[:, i, :])
        return result if use_fp32_output else result.to(data.dtype)

    def dispatch(self,
                 x: torch.Tensor,
                 topk_idx: Optional[torch.Tensor] = None,
                 topk_weights: Optional[torch.Tensor] = None,
                 cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                 num_experts: Optional[int] = None,
                 num_max_tokens_per_rank: Optional[int] = None,
                 expert_alignment: Optional[int] = None,
                 num_sms: int = 0,
                 num_qps: int = 0,
                 previous_event=None,
                 async_with_compute_stream: bool = False,
                 allocate_on_comm_stream: bool = False,
                 handle: Optional[EPHandle] = None,
                 do_handle_copy: bool = False,
                 do_cpu_sync: Optional[bool] = None,
                 do_expand: bool = False,
                 do_zero_padding: bool = False,
                 use_tma_aligned_col_major_sf: bool = False,
                 defer_epilogue: bool = False):
        if not do_expand or do_handle_copy or use_tma_aligned_col_major_sf or num_qps:
            raise NotImplementedError('A3 requires expanded dispatch with default QPs and no FP8 scales or handle copy')
        self._wait(previous_event)
        topk_idx, num_experts, tmax, alignment, num_sms, do_cpu_sync = self._dispatch_params(
            x, topk_idx, num_experts, num_max_tokens_per_rank, expert_alignment, num_sms, handle, do_cpu_sync)
        self._check_dispatch_inputs(topk_idx, topk_weights, cumulative_local_expert_recv_stats,
                                    num_experts // self.num_ranks)

        if handle is None:
            handle = self._dispatch_layout(topk_idx, num_experts, tmax, alignment, num_sms, do_cpu_sync)
        exchange, send_pairs, recv_slots = handle._a3_hccl_plan
        num_topk = topk_idx.size(1)
        received = exchange.exchange(x.index_select(0, send_pairs // num_topk))
        received_weights = None
        if topk_weights is not None:
            received_weights = exchange.exchange(topk_weights.reshape(-1).index_select(0, send_pairs))

        def epilogue():
            expanded = received.new_zeros((handle.num_expanded_tokens, received.size(1)))
            if recv_slots.numel():
                expanded.index_copy_(0, recv_slots, received)
            weights = None
            if received_weights is not None:
                weights = received_weights.new_zeros(handle.num_expanded_tokens)
                if recv_slots.numel():
                    weights.index_copy_(0, recv_slots, received_weights)
            if cumulative_local_expert_recv_stats is not None:
                cumulative_local_expert_recv_stats.add_(handle.num_unaligned_recv_tokens_per_expert)
            return expanded, None, weights, handle

        return self._finish(epilogue, async_with_compute_stream, defer_epilogue,
                            (received, received_weights, recv_slots, cumulative_local_expert_recv_stats,
                             handle.num_unaligned_recv_tokens_per_expert))

    def _dispatch_layout(self, topk_idx, num_experts, tmax, alignment, num_sms, do_cpu_sync):
        rank, ranks = self.rank_idx, self.num_ranks
        device = topk_idx.device
        num_tokens, num_topk = topk_idx.shape
        num_local_experts = num_experts // ranks
        flat = topk_idx.reshape(-1)
        pairs = ((flat >= 0) & (flat < num_experts)).nonzero().flatten()
        experts = flat.index_select(0, pairs).to(torch.int64)
        destinations = experts // num_local_experts
        order = torch.argsort(destinations.float(), stable=True)
        send_pairs = pairs.index_select(0, order)
        send_counts = torch.bincount(destinations, minlength=ranks)
        exchange = self._exchange(send_counts)

        global_token = send_pairs // num_topk + rank * tmax
        local_experts = experts.index_select(0, order) % num_local_experts
        send_meta = torch.stack((global_token, send_pairs % num_topk, local_experts), dim=1)
        recv_meta = exchange.exchange(send_meta)
        recv_experts = recv_meta[:, 2].contiguous()
        counts = torch.bincount(recv_experts, minlength=num_local_experts)
        starts, ends, counts_list, expanded_rows = [], [], [], 0
        for count in counts.tolist():
            starts.append(expanded_rows)
            ends.append(expanded_rows + count)
            counts_list.append(_align(count, alignment))
            expanded_rows += counts_list[-1]

        recv_order = torch.argsort(recv_experts.float(), stable=True)
        sorted_experts = recv_experts.index_select(0, recv_order)
        starts = torch.tensor(starts, dtype=torch.int64, device=device)
        slots = (starts - (counts.cumsum(0) - counts)).index_select(0, sorted_experts)
        slots += torch.arange(recv_meta.size(0), device=device)
        # Invert the expert sort so both directions reuse the communicator's row order.
        recv_slots = torch.empty_like(slots)
        if slots.numel():
            recv_slots.index_copy_(0, recv_order, slots)

        table = torch.full((ranks * tmax, num_topk), -1, dtype=torch.int64, device=device)
        if slots.numel():
            table.view(-1).index_copy_(0, recv_meta[:, 0] * num_topk + recv_meta[:, 1], recv_slots)
        received_tokens = (table >= 0).any(dim=1).nonzero().flatten()
        token_slots = table.index_select(0, received_tokens)
        k = torch.arange(num_topk, device=device)
        master = torch.where(token_slots >= 0, k, -1).amax(dim=1, keepdim=True)
        metadata = torch.cat((token_slots, received_tokens[:, None], master), dim=1)
        psum_rank = torch.bincount(received_tokens // tmax, minlength=ranks).cumsum(0).to(torch.int32)
        num_recv_tokens = received_tokens.numel() if do_cpu_sync else ranks * tmax
        if num_recv_tokens > metadata.size(0):
            metadata = torch.cat((metadata, metadata.new_full((num_recv_tokens - metadata.size(0), num_topk + 2), -1)))

        dst_slots = torch.full((num_tokens, num_topk), -1, dtype=torch.int32, device=device)
        if send_pairs.numel():
            ordered_dest = destinations.index_select(0, order)
            rank_offsets = send_counts.cumsum(0) - send_counts
            slot = torch.arange(send_pairs.numel(), device=device) - rank_offsets[ordered_dest]
            token_peer = send_pairs // num_topk * ranks + ordered_dest
            first = torch.ones_like(token_peer, dtype=torch.bool)
            first[1:] = token_peer[1:] != token_peer[:-1]
            remote = first & (ordered_dest != rank)
            dst_slots.view(-1).index_copy_(0, send_pairs[remote], slot[remote].to(torch.int32))

        handle = EPHandle(True, num_experts, alignment, tmax, num_sms, topk_idx,
                          num_recv_tokens, expanded_rows, counts_list, psum_rank,
                          torch.tensor(ends, dtype=torch.int32, device=device), counts.to(torch.int32),
                          metadata, dst_slots, dst_slots.clone())
        handle._a3_owner = self._handle_owner
        handle._a3_hccl_plan = (exchange, send_pairs, recv_slots)
        return handle

    def combine(self,
                x: torch.Tensor,
                handle: EPHandle,
                topk_weights: Optional[torch.Tensor] = None,
                bias: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
                num_sms: int = 0,
                num_qps: int = 0,
                previous_event=None,
                async_with_compute_stream: bool = False,
                allocate_on_comm_stream: bool = False,
                defer_epilogue: bool = False,
                use_fp32_output: bool = False):
        if num_qps:
            raise NotImplementedError('Explicit QP counts are unavailable on A3')
        self._wait(previous_event)
        self._check_handle(handle)
        self._check_combine_inputs(x, handle, topk_weights)
        exchange, send_pairs, recv_slots = handle._a3_hccl_plan
        exchange = exchange.reverse()
        num_tokens, num_topk = handle.topk_idx.shape
        hidden = x.size(1)
        payload = exchange.exchange(x.index_select(0, recv_slots))
        received_weights = None
        if topk_weights is not None:
            received_weights = exchange.exchange(topk_weights.reshape(-1).index_select(0, recv_slots))
        bias_0, bias_1 = EPBuffer._unpack_bias(bias)

        def epilogue():
            y = payload.new_zeros((num_tokens * num_topk, hidden))
            if send_pairs.numel():
                y.index_copy_(0, send_pairs, payload)
            weights = None
            if received_weights is not None:
                weights = received_weights.new_zeros(num_tokens * num_topk)
                if send_pairs.numel():
                    weights.index_copy_(0, send_pairs, received_weights)
                weights = weights.view(num_tokens, num_topk)
            if not num_tokens:
                return y.view(0, hidden), weights
            bias_sum = self._combine_bias(bias_0, bias_1)
            owners = handle.topk_idx // (handle.num_experts // self.num_ranks)
            grouped = self._grouped_reduce(y.view(num_tokens, num_topk, hidden), owners)
            return self._ordered_accumulate(grouped, bias_sum, use_fp32_output), weights

        return self._finish(epilogue, async_with_compute_stream, defer_epilogue,
                            (payload, received_weights, send_pairs, handle.topk_idx, bias_0, bias_1))

    @staticmethod
    def _check_combine_inputs(x, handle, weights):
        if (x.ndim != 2 or x.dtype != torch.bfloat16 or x.size(0) < handle.num_expanded_tokens
                or x.size(1) == 0 or x.device != handle.topk_idx.device):
            raise ValueError('Combine expects BF16 rows in the expanded layout of the handle')
        if weights is not None and (weights.numel() < handle.num_expanded_tokens
                                    or weights.dtype != torch.float32 or weights.device != x.device):
            raise ValueError('Combine expects FP32 weights in the expanded layout of the handle')

    def _lb_routes(self, mapping, expert, redundant):
        local_experts = expert.size(0)
        if (local_experts == 0 or mapping.dtype != torch.int32
                or mapping.shape != (self.num_ranks, redundant.size(0))):
            raise ValueError('Expected an int32 redundancy mapping [group_size, num_redundant_experts]')
        # Every group member has the same mapping. Build both sides of the exchange
        # from it, with ascending rank/slot order and duplicate assignments preserved.
        routes = mapping.tolist()
        if any(e < -1 or e >= self.num_ranks * local_experts for row in routes for e in row):
            raise ValueError('Expert ID outside the redundancy mapping domain')
        lo = self.rank_idx * local_experts
        outgoing = [[e - lo for e in row if lo <= e < lo + local_experts] for row in routes]
        incoming = [[] for _ in range(self.num_ranks)]
        for slot, expert_id in enumerate(routes[self.rank_idx]):
            if expert_id >= 0:
                incoming[expert_id // local_experts].append(slot)
        exchange = _AllToAll(self.group, self.rank_idx, list(map(len, outgoing)), list(map(len, incoming)))
        expert_rows = [row for peer in outgoing for row in peer]
        redundant_rows = [row for peer in incoming for row in peer]
        return exchange, expert_rows, redundant_rows

    def lb_prefetch_weights(self, redundant_expert_weights: Union[Sequence[torch.Tensor], torch.Tensor],
                            expert_weights: Union[Sequence[torch.Tensor], torch.Tensor],
                            redundancy_mapping: torch.Tensor, num_sms: int = 0,
                            previous_event=None) -> EventOverlap:
        """Fill assigned redundant slots using an HCCL AlltoAllV on this EP group."""
        self._wait(previous_event)
        src = (expert_weights,) if isinstance(expert_weights, torch.Tensor) else tuple(expert_weights)
        dst = ((redundant_expert_weights,) if isinstance(redundant_expert_weights, torch.Tensor)
               else tuple(redundant_expert_weights))
        if not src or len(src) != len(dst) or any(
                not isinstance(t, torch.Tensor) or not t.ndim or not t.is_contiguous() for t in (*src, *dst)):
            raise ValueError('Provide matching nonempty sequences of contiguous expert tensors')
        exchange, expert_rows, redundant_rows = self._lb_routes(redundancy_mapping, src[0], dst[0])
        send_index = torch.tensor(expert_rows, dtype=torch.int64, device=src[0].device)
        recv_index = torch.tensor(redundant_rows, dtype=torch.int64, device=src[0].device)
        row_sizes = [prod(source.shape[1:]) * source.element_size() for source in src]
        for source, target, row_bytes in zip(src, dst, row_sizes):
            if (source.size(0) != src[0].size(0) or target.size(0) != dst[0].size(0)
                    or source.device != src[0].device or target.device != source.device
                    or row_bytes == 0 or prod(target.shape[1:]) * target.element_size() != row_bytes):
                raise ValueError('Expert and redundant tensors must have matching bytes per expert and counts')
        for source, target, row_bytes in zip(src, dst, row_sizes):
            source_rows = source.view(torch.uint8).reshape(source.size(0), row_bytes)
            target_rows = target.view(torch.uint8).reshape(target.size(0), row_bytes)
            recv = exchange.exchange(source_rows.index_select(0, send_index))
            if recv_index.numel():
                target_rows.index_copy_(0, recv_index, recv)
        return EventOverlap(self.capture())

    def lb_reduce_grads(self, redundant_expert_grads: torch.Tensor, expert_grads: torch.Tensor,
                        redundancy_mapping: torch.Tensor, num_sms: int = 0, previous_event=None) -> EventOverlap:
        """Return FP32 gradients from redundant slots and add them into their owners."""
        self._wait(previous_event)
        if (expert_grads.ndim != 2 or redundant_expert_grads.ndim != 2
                or expert_grads.size(1) == 0 or expert_grads.size(1) != redundant_expert_grads.size(1)
                or expert_grads.dtype != torch.float32 or redundant_expert_grads.dtype != torch.float32
                or expert_grads.device != redundant_expert_grads.device):
            raise ValueError('Expected FP32 expert matrices with the same hidden size and device')
        exchange, expert_rows, redundant_rows = self._lb_routes(
            redundancy_mapping, expert_grads, redundant_expert_grads)
        device = expert_grads.device
        indices = torch.tensor(redundant_rows, dtype=torch.int64, device=device)
        recv = exchange.reverse().exchange(redundant_expert_grads.index_select(0, indices))
        if expert_rows and not self.deterministic:
            indices = torch.tensor(expert_rows, dtype=torch.int64, device=device)
            expert_grads.index_add_(0, indices, recv)
        elif expert_rows:
            # One contribution per expert per pass preserves rank/slot accumulation order.
            batches = []
            next_batch = [0] * expert_grads.size(0)
            for row, expert in enumerate(expert_rows):
                batch = next_batch[expert]
                if len(batches) == batch:
                    batches.append(([], []))
                batches[batch][0].append(expert)
                batches[batch][1].append(row)
                next_batch[expert] += 1
            for experts, rows in batches:
                dst = torch.tensor(experts, dtype=torch.int64, device=device)
                src = torch.tensor(rows, dtype=torch.int64, device=device)
                expert_grads.index_copy_(0, dst, expert_grads.index_select(0, dst) + recv.index_select(0, src))
        return EventOverlap(self.capture())
