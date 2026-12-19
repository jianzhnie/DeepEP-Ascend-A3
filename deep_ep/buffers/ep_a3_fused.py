"""Ascend 910C expanded EP using SHMEM MTE and an Ascend C AIV epilogue."""

import math
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.distributed as dist

import deep_ep._C as _C
from .allocator import BufferAllocator
from .ep import EPBuffer, EPHandle
from .ep_a3 import EPBufferA3
from ..utils.math import align, ceil_div


# Use up to 144 KiB of UB for int32 slots, leaving room for counts and tiles.
_MAX_RECV_BAND_SLOTS = 36 * 1024
_DISPATCH_HEADER_WORDS = 6
_LARGE_DISPATCH_ROUNDS = 4


@dataclass(frozen=True)
class _DispatchLayout:
    plan: torch.Tensor
    weight_indices: torch.Tensor
    expanded_rows: int
    expected_rows: int
    expert_counts: torch.Tensor
    aligned_counts: list[int]
    expert_ends: torch.Tensor
    remote_slots: torch.Tensor
    route_counts: Optional[torch.Tensor] = None
    recv_token_ends: Optional[torch.Tensor] = None
    recv_tokens: int = 0
    recv_splits: int = 1
    group_has_padding: bool = False
    round_plan_ends: tuple[int, ...] = ()
    round_payload_ends: tuple[int, ...] = ()

    def snapshot_handle_fields(self):
        # Mutable public fields must not alias a cached layout or each other.
        return (self.expert_ends.clone(), self.expert_counts.clone(),
                self.remote_slots.clone(), self.remote_slots.clone())

    @property
    def tokens(self):
        return self.weight_indices // self.remote_slots.size(1)


@dataclass(frozen=True)
class _RouteCache:
    topk_idx: torch.Tensor
    key: tuple[int, int, int]
    layout: _DispatchLayout
    metadata: torch.Tensor
    psum_rank: torch.Tensor


class _Profile:
    def __init__(self, rank):
        level = os.environ.get('DEEP_EP_PORT_A3_PROFILE', '0')
        self.enabled = rank == 0 and level in ('1', '2', '3')
        self.sync = level == '3'
        self.marks = []

    def mark(self, name):
        if self.sync:
            torch.npu.current_stream().synchronize()
        if self.enabled:
            self.marks.append((name, time.perf_counter()))

    def report(self, operation):
        if self.marks:
            parts = [f'{name} {(end - start) * 1e3:.2f}'
                     for (_, start), (name, end) in zip(self.marks, self.marks[1:])]
            print(f'[fused marks][{operation}][rank 0] ' + ' | '.join(parts), flush=True)


class EPBufferA3Fused(EPBufferA3):
    """Intra-node SHMEM direct placement with HCCL for routing and LB."""

    def __init__(self, group: dist.ProcessGroup, num_bytes: Optional[int] = None,
                 num_max_tokens_per_rank: int = 0, hidden: int = 0, num_topk: int = 0,
                 use_fp8_dispatch: bool = False, lb_allocation_plan_or_num_bytes: Union[int, BufferAllocator] = 0,
                 deterministic: bool = False, allow_hybrid_mode: bool = True,
                 allow_multiple_reduction: bool = True, prefer_overlap_with_compute: bool = True,
                 sl_idx: Optional[int] = None, num_allocated_qps: int = 0,
                 num_cpu_timeout_secs: int = 300, num_gpu_timeout_secs: int = 100,
                 explicitly_destroy: bool = False, *, use_huge1g_page: bool = True):
        super().__init__(group, num_bytes, num_max_tokens_per_rank, hidden, num_topk,
                         use_fp8_dispatch, lb_allocation_plan_or_num_bytes, deterministic,
                         allow_hybrid_mode, allow_multiple_reduction, prefer_overlap_with_compute,
                         sl_idx, num_allocated_qps, num_cpu_timeout_secs, num_gpu_timeout_secs,
                         explicitly_destroy, use_huge1g_page=use_huge1g_page)
        self.rank = self.rank_idx
        self.ranks = self.num_ranks
        self._device = torch.npu.current_device()
        self._workspace_event = None
        self._route_cache = None
        self._dispatch_header_cpu = None
        self._dispatch_receive_status = None
        self._route_cache_enabled = os.environ.get('DEEP_EP_A3_ROUTE_CACHE', '1') == '1'
        self._allocate_symmetric_regions()
        self._dispatch_round_streams = None

    def _configure_workspace(self):
        if not hasattr(_C, 'A3Shmem'):
            raise RuntimeError('Build with DEEP_EP_A3_SHMEM_ROOT to enable the A3 SHMEM backend')
        if _C.get_npu_arch() != 2201:
            raise RuntimeError('The A3 fused backend requires the Ascend 910C device architecture')
        hidden, topk, tmax = self.hidden, self.num_topk, self.num_max_tokens_per_rank
        if min(hidden, topk, tmax) <= 0:
            raise ValueError('Fused A3 EP requires num_max_tokens_per_rank, hidden and num_topk at construction')

        max_local_experts = int(os.environ.get('DEEP_EP_A3_LOCAL_EXPERTS', '32'))
        alignment = int(os.environ.get('DEEP_EP_A3_EXPERT_ALIGNMENT', '128'))
        slack = float(os.environ.get('DEEP_EP_A3_EXPAND_SLACK', '1.6'))
        self.heap_bytes = int(os.environ.get('DEEP_EP_A3_SHMEM_BYTES', str(2 * 1024**3)))
        max_cores = int(_C.get_num_vec_cores())
        self._num_cores = int(os.environ.get('DEEP_EP_A3_NUM_CORES', '0')) or max_cores
        if (max_local_experts <= 0 or alignment <= 0 or not math.isfinite(slack) or slack <= 0
                or not 1 <= self._num_cores <= max_cores):
            raise ValueError('Invalid A3 heap sizing or AIV core count')

        self.num_expanded_max = align(int(tmax * topk * slack) + max_local_experts * (alignment - 1), alignment)
        self.row_bytes = hidden * 2
        self.table_rows = self.ranks * tmax
        self.record_bytes = 3 * 4
        if not 0 < self.num_expanded_max < 2**31 or self.table_rows >= 2**31:
            raise ValueError('A3 symmetric layout exceeds the supported token index range')

        self._plan_compiler_flags = os.environ.get('DEEP_EP_A3_BISHENG_FLAGS', '')
        put_flags = [flag for flag in self._plan_compiler_flags.split() if flag.startswith('-DDEEP_EP_A3_LARGE_PUT')]
        if len(put_flags) > 1 or any(flag not in (
                '-DDEEP_EP_A3_LARGE_PUT', '-DDEEP_EP_A3_LARGE_PUT=0',
                '-DDEEP_EP_A3_LARGE_PUT=1') for flag in put_flags):
            raise ValueError('use one -DDEEP_EP_A3_LARGE_PUT=0 or =1 flag')
        large_put = bool(put_flags and not put_flags[0].endswith('=0'))
        # Match the device-side UB slot sizes in shmem_plan.hpp.
        payload_slot_bytes = (48 if large_put else 32) * 1024
        record_slot_bytes = 4 * 1024
        max_rows = min(payload_slot_bytes // self.row_bytes, record_slot_bytes // self.record_bytes)
        self.rows_per_put = int(os.environ.get('DEEP_EP_A3_ROWS_PER_PUT', '0')) or max_rows
        if not 1 <= self.rows_per_put <= max_rows:
            raise ValueError(f'A3 rows_per_put must be in [1, {max_rows}], got {self.rows_per_put}')
        self.plan_ub_bytes = int(os.environ.get('DEEP_EP_A3_UBUF_BYTES', '196608'))
        pool_bytes = 64 + (3 if large_put else 4) * (payload_slot_bytes + record_slot_bytes)
        if not pool_bytes <= self.plan_ub_bytes <= 196608:
            raise ValueError(f'A3 UB allocation must cover {pool_bytes} staging bytes and be <=196608')

        self._stream_barrier = os.environ.get('DEEP_EP_A3_STREAM_BARRIER') == '1'
        self._stream_pre_barrier = os.environ.get('DEEP_EP_A3_STREAM_PRE_BARRIER') == '1'
        if self._stream_pre_barrier and not self._stream_barrier:
            raise ValueError('Stream pre-barrier requires DEEP_EP_A3_STREAM_BARRIER=1')
        self._settle_timeout = float(os.environ.get('DEEP_EP_A3_SETTLE_TIMEOUT', '10'))
        if not math.isfinite(self._settle_timeout) or self._settle_timeout < 0:
            raise ValueError('A3 settle timeout must be finite and nonnegative')

        self.y_off = align(self.num_expanded_max * self.row_bytes, 32)
        self.records_off = align(self.y_off + tmax * topk * self.row_bytes, 32)
        record_rows = max(self.num_expanded_max, tmax * topk)
        total = self.records_off + record_rows * self.record_bytes
        if total > self.heap_bytes:
            raise ValueError(f'A3 symmetric regions need {total} bytes, heap capacity is {self.heap_bytes}')
        root = Path(os.environ.get('DEEP_EP_A3_SHMEM_ROOT', '/usr/local/Ascend/shmem'))
        library = os.environ.get('DEEP_EP_SHMEM_LIBRARY', str(root / 'lib/libshmem.so'))
        self.shmem_C = _C.A3Shmem(library, self._stream_barrier)
        layout = (socket.gethostname(), hidden, topk, tmax, self.num_expanded_max, self.heap_bytes,
                  self._plan_compiler_flags, self.rows_per_put,
                  self._stream_barrier, self._stream_pre_barrier, self._route_cache_enabled)
        return layout, record_rows, total

    def _allocate_symmetric_regions(self):
        error = None
        layout = None
        try:
            layout, record_rows, total = self._configure_workspace()
        except Exception as exc:
            error = str(exc)

        # Report local configuration failures to every participant before SHMEM bootstrap.
        peers = [None] * self.ranks
        dist.all_gather_object(peers, (layout, error), group=self.group)
        for rank, (_, error) in enumerate(peers):
            if error is not None:
                raise ValueError(f'A3 SHMEM configuration failed on group rank {rank}: {error}')
        if any(peer_layout != layout for peer_layout, _ in peers):
            raise ValueError('A3 SHMEM requires one host and identical buffer settings across the EP group')

        uid = [None, None]
        if self.rank == 0:
            try:
                uid[0] = self.shmem_C.get_unique_id()
            except RuntimeError as exc:
                uid[1] = str(exc)
        dist.broadcast_object_list(uid, src=dist.get_global_rank(self.group, 0), group=self.group)
        if uid[1] is not None:
            raise RuntimeError(f'A3 SHMEM UID creation failed: {uid[1]}')
        self.shmem_C.init(self.rank, self.ranks, self.heap_bytes, uid[0])
        error = None
        try:
            self.sym_base = self.shmem_C.allocate(2 * 1024**2, total)
            self.ffts_addr = self.shmem_C.ffts_addr()
            self.payload = _C.a3_shmem_tensor(self.sym_base, (self.num_expanded_max, self.hidden),
                                              torch.bfloat16, self._device)
            self.y = _C.a3_shmem_tensor(self.sym_base + self.y_off,
                                        (self.num_max_tokens_per_rank, self.num_topk, self.hidden),
                                        torch.bfloat16, self._device)
            self.records = _C.a3_shmem_tensor(self.sym_base + self.records_off, (record_rows, 3),
                                              torch.int32, self._device)
        except Exception as exc:
            error = str(exc)
        errors = [None] * self.ranks
        dist.all_gather_object(errors, error, group=self.group)
        for rank, error in enumerate(errors):
            if error is not None:
                self.payload = self.y = self.records = None
                self.shmem_C.close()
                raise RuntimeError(f'A3 SHMEM workspace creation failed on group rank {rank}: {error}')

    @staticmethod
    def compute_layout(counts_all, expert_alignment: int):
        """Return expert starts, source offsets, maximum expanded size and expert ends."""
        totals = counts_all.sum(axis=0, dtype=np.int64)
        padded = align(totals, expert_alignment)
        starts = padded.cumsum(axis=1) - padded
        ends = starts + totals
        # Input order is [source, destination, expert]. Within each expert, preceding
        # sources occupy the first slots in ascending process-group rank order.
        preceding = counts_all.cumsum(axis=0, dtype=np.int64) - counts_all
        offsets = starts[:, None, :] + preceding.transpose(1, 0, 2)
        return starts, offsets, align(int(ends.max()), expert_alignment), ends

    def _check_device(self, x):
        if x.device != self.payload.device or torch.npu.current_device() != self._device:
            raise ValueError('Fused A3 EP must run on the NPU that owns its symmetric workspace')

    def _launch_plan(self, plan, payload_src, records_src, *, route_keys=None, gather_payload=False, header=None, num_cores=None):
        if plan.ndim != 2 or plan.size(1) != 6 or plan.dtype != torch.int64 or not plan.is_contiguous():
            raise ValueError('An A3 SHMEM plan must be a contiguous int64 [entries, 6] tensor')
        if not plan.size(0):
            return
        if os.environ.get('DEEP_EP_A3_BISHENG_FLAGS', '') != self._plan_compiler_flags:
            raise RuntimeError('A3 plan compiler flags must remain fixed for the lifetime of the buffer')
        if self._stream_barrier:
            # With stream synchronization the raw-pointer launch may outlive its
            # Python inputs, including plans created on another stream.
            stream = torch.npu.current_stream()
            for tensor in (plan, payload_src, records_src, route_keys, header):
                if tensor is not None and tensor.numel():
                    tensor.record_stream(stream)
        _C.a3_shmem_launch_plan(payload_src.data_ptr(), records_src.data_ptr() if records_src is not None else 0,
                               self.sym_base,
                               plan.data_ptr(), plan.size(0), num_cores or self._num_cores, self.plan_ub_bytes,
                               self.ffts_addr,
                               route_keys.data_ptr() if route_keys is not None else 0,
                               self.row_bytes if gather_payload else 0, self.num_topk,
                               self.rank * self.num_max_tokens_per_rank,
                               header.data_ptr() if header is not None else 0, self.num_expanded_max)

    def _prepare_plan(self):
        """Order receiver clears and earlier workspace reads before peer writes."""
        if self._stream_pre_barrier:
            self._complete_plan()
        else:
            torch.npu.current_stream().synchronize()
            dist.barrier(group=self.group)

    def _complete_plan(self):
        """Make completed MTE writes visible on the receiver."""
        if self._stream_barrier:
            self.shmem_C.acl_shmem_barrier_all_on_stream(int(torch.npu.current_stream().npu_stream))
        else:
            torch.npu.current_stream().synchronize()
            dist.barrier(group=self.group)
            self.shmem_C.acl_shmem_barrier_all()

    def _device_layout_fits(self, num_experts, alignment):
        # Pad count rows and bound route positions using only shared settings.
        return (self.ranks <= 64 and num_experts <= 2048 and self.ranks * num_experts <= 16384
                and alignment < 2**31
                and (2 * self.num_max_tokens_per_rank + 8) * self.num_topk < 2**30)

    def _build_dispatch_layout(self, topk_idx, num_experts, alignment):
        if self._device_layout_fits(num_experts, alignment):
            return self._build_dispatch_layout_device(topk_idx, num_experts, alignment)
        return self._build_dispatch_layout_host(topk_idx, num_experts, alignment)

    def _build_dispatch_layout_device(self, topk_idx, num_experts, alignment, *,
                                      payload=None, weights=None, send_rounds=0):
        device = topk_idx.device
        num_tokens, num_topk = topk_idx.shape
        num_local_experts = num_experts // self.ranks
        blocks = max(1, min(self._num_cores, (num_tokens + 7) // 8))
        tokens_per_block = align((num_tokens + blocks - 1) // blocks, 8)
        expert_stride = align(num_experts, 8)
        # Keep the HCCL count shape identical across ranks even if they use
        # different AIV limits. Split long EP8 receive tables by token range.
        capacity = self.num_max_tokens_per_rank
        recv_splits = 1
        if capacity >= 2048 and self.ranks <= 8:
            tokens_per_band = max(1, _MAX_RECV_BAND_SLOTS // num_topk)
            recv_splits = min(4, max(2, ceil_div(capacity, tokens_per_band)))
        recv_band = ceil_div(capacity, recv_splits)
        count_stride = expert_stride + align(self.ranks * recv_splits, 8)
        routes = topk_idx.to(torch.int64).contiguous()
        if routes.numel():
            routes.record_stream(torch.npu.current_stream())
        histogram = torch.empty(blocks * expert_stride + count_stride, dtype=torch.int32, device=device)
        _C.a3_route_histogram(routes.data_ptr(), histogram.data_ptr(), num_tokens, num_topk,
                              num_experts, expert_stride, self.ranks, tokens_per_block, blocks, recv_splits, recv_band)
        local_counts = histogram[blocks * expert_stride:]
        gathered = torch.empty((self.ranks, count_stride), dtype=torch.int32, device=device)
        if hasattr(dist, 'all_gather_single'):
            dist.all_gather_single(gathered, local_counts, group=self.group)
        else:
            dist.all_gather(list(gathered.unbind()), local_counts, group=self.group)

        geometry = torch.empty((4, expert_stride), dtype=torch.int64, device=device)
        round_start = _DISPATCH_HEADER_WORDS + 2 * num_local_experts
        token_prefix_start = round_start + 2 * send_rounds
        header = torch.empty(token_prefix_start + self.ranks * recv_splits, dtype=torch.int64, device=device)
        _C.a3_dispatch_geometry(gathered.data_ptr(), geometry.data_ptr(), header.data_ptr(),
                                 self.ranks, self.rank, num_experts, expert_stride, alignment,
                                 self.rows_per_put, recv_splits, send_rounds)
        # Allocate descriptor capacity up front so geometry and plan generation
        # are issued together. Each nonempty expert can contribute one partial put.
        num_routes = num_tokens * num_topk
        plan_capacity = min(num_routes, (num_routes + self.rows_per_put - 1) // self.rows_per_put + num_experts - 1)
        plan = torch.empty((plan_capacity, 6), dtype=torch.int64, device=device)
        remote_slots = torch.empty((num_tokens, num_topk), dtype=torch.int32, device=device)
        weight_indices = torch.empty(num_routes, dtype=torch.int64, device=device)
        if num_tokens:
            _C.a3_dispatch_plan(routes.data_ptr(), histogram.data_ptr(), geometry.data_ptr(),
                                 plan.data_ptr(), weight_indices.data_ptr(), remote_slots.data_ptr(),
                                 num_tokens, num_topk, num_experts, expert_stride, tokens_per_block,
                                 blocks, self.rank, num_local_experts, self.rows_per_put, self.row_bytes,
                                 self.records_off)
        if send_rounds:
            header_values = self._read_dispatch_header(header)
        elif payload is None:
            header_values = header.cpu().tolist()
        else:
            header_values = self._enqueue_dispatch(plan, payload, weights, weight_indices, header, alignment)
        required, expanded, received, send_rows, plan_rows, group_has_padding = header_values[:_DISPATCH_HEADER_WORDS]
        if required > self.num_expanded_max:
            return None
        if not 0 <= plan_rows <= plan_capacity or not 0 <= send_rows <= num_routes:
            raise RuntimeError('A3 dispatch layout exceeded its plan capacity')
        weight_indices = weight_indices[:send_rows]
        expert_counts, expert_ends, _, recv_token_ends = header[_DISPATCH_HEADER_WORDS:].to(torch.int32).split(
            (num_local_experts, num_local_experts, 2 * send_rounds, self.ranks * recv_splits))
        counts = header_values[_DISPATCH_HEADER_WORDS:_DISPATCH_HEADER_WORDS + num_local_experts]
        return _DispatchLayout(plan[:plan_rows], weight_indices, expanded, received,
                               expert_counts, [align(count, alignment) for count in counts], expert_ends,
                               remote_slots, route_counts=gathered, recv_token_ends=recv_token_ends,
                               recv_tokens=header_values[-1], recv_splits=recv_splits,
                               group_has_padding=bool(group_has_padding),
                               round_plan_ends=tuple(header_values[round_start:round_start + send_rounds]),
                               round_payload_ends=tuple(header_values[round_start + send_rounds:token_prefix_start]))

    def _copy_dispatch_header(self, header):
        host_header = self._dispatch_header_cpu
        if host_header is None or host_header.numel() != header.numel():
            host_header = torch.empty(header.shape, dtype=torch.int64, device='cpu', pin_memory=True)
            self._dispatch_header_cpu = host_header
        header_ready = torch.npu.Event()
        host_header.copy_(header, non_blocking=True)
        header_ready.record()
        return host_header, header_ready

    def _read_dispatch_header(self, header):
        host_header, header_ready = self._copy_dispatch_header(header)
        header_ready.synchronize()
        return host_header.tolist()

    def _enqueue_dispatch(self, plan, payload, weights, weight_indices, header, alignment):
        # The header event covers only the copy. Send from the device plan
        # while the host reads the header and prepares the receive outputs.
        host_header, header_ready = self._copy_dispatch_header(header)
        try:
            self._launch_plan(plan, payload, weights, route_keys=weight_indices, gather_payload=True, header=header)
            if alignment == 1:
                self._complete_plan()
        finally:
            header_ready.synchronize()
        header_values = host_header.tolist()
        # A padded group has skipped the early send on every rank. Its first
        # barrier must follow the payload clear in dispatch().
        if alignment != 1 and header_values[0] <= self.num_expanded_max and not header_values[5]:
            self._complete_plan()
        return header_values

    def _send_dispatch_rounds(self, layout, x, weights):
        origin = torch.npu.current_stream()
        if self._dispatch_round_streams is None:
            self._dispatch_round_streams = (torch.npu.Stream(), torch.npu.Stream())
        barrier_stream, copy_stream = self._dispatch_round_streams
        expanded = x.new_empty((layout.expanded_rows, self.hidden))
        if expanded.numel():
            expanded.record_stream(copy_stream)

        # The count exchange orders the initial receiver clears. Each round
        # puts a disjoint expert range directly into its final window slots.
        num_cores = max(1, self._num_cores - 1)
        ready = []
        plan_begin = 0
        for plan_end in layout.round_plan_ends:
            self._launch_plan(layout.plan[plan_begin:plan_end], x, weights, route_keys=layout.weight_indices,
                              gather_payload=True, num_cores=num_cores)
            barrier_stream.wait_stream(origin)
            with torch.npu.stream(barrier_stream):
                self._complete_plan()
                ready.append(barrier_stream.record_event())
            plan_begin = plan_end

        # The barrier stream orders readiness across ranks. The DMA copy
        # stream reads only published intervals and can overlap later sends.
        origin.wait_stream(barrier_stream)
        try:
            with torch.npu.stream(copy_stream):
                row_begin = 0
                for event, row_end in zip(ready, layout.round_payload_ends):
                    if row_end > row_begin:
                        copy_stream.wait_event(event)
                        _C.a3_copy_dispatch_payload(expanded[row_begin:row_end], self.payload[row_begin:row_end])
                    row_begin = row_end
        except Exception:
            origin.wait_stream(copy_stream)
            raise
        return expanded, copy_stream

    def _build_dispatch_layout_host(self, topk_idx, num_experts, alignment):
        device = topk_idx.device
        num_tokens, num_topk = topk_idx.shape
        num_local_experts = num_experts // self.ranks
        # Host planner for shapes outside the device kernel's workspace bounds.
        routes = topk_idx.contiguous().cpu().numpy().reshape(-1)
        active = np.flatnonzero((routes >= 0) & (routes < num_experts))
        active_experts = routes[active]
        counts = np.bincount(active_experts, minlength=num_experts)
        local_counts = torch.from_numpy(counts.astype(np.int32)).to(device)
        gathered = torch.empty((self.ranks, num_experts), dtype=torch.int32, device=device)
        dist.all_gather(list(gathered.unbind()), local_counts, group=self.group)
        counts_all = gathered.cpu().numpy().reshape(self.ranks, self.ranks, num_local_experts)
        _, offsets, required, ends = self.compute_layout(counts_all, alignment)
        if required > self.num_expanded_max:
            return None

        # Keep the original (token, top-k slot) order within each expert.
        order = np.argsort(active_experts, kind='stable')
        weight_indices, experts = active[order], active_experts[order]
        tokens, slots = np.divmod(weight_indices, num_topk)
        destinations, local_experts = np.divmod(experts, num_local_experts)
        # A plan entry covers a contiguous range in one (destination, expert) segment.
        position = np.arange(tokens.size) - (counts.cumsum() - counts)[experts]
        dst_rows = offsets[destinations, self.rank, local_experts] + position
        heads = np.flatnonzero(position % self.rows_per_put == 0)
        chunk_rows = np.minimum(counts[experts[heads]] - position[heads], self.rows_per_put)
        plan = np.column_stack((
            dst_rows[heads] * self.row_bytes, heads * self.row_bytes,
            self.records_off + dst_rows[heads] * self.record_bytes, heads * self.record_bytes,
            chunk_rows * self.row_bytes, destinations[heads] | ((chunk_rows * self.record_bytes) << 32),
        ))

        first = np.full((num_tokens, self.ranks), num_topk, dtype=np.int32)
        np.minimum.at(first, (tokens, destinations), slots)
        chosen = (destinations != self.rank) & (slots == first[tokens, destinations])
        remote_slots = np.full((num_tokens, num_topk), -1, dtype=np.int32)
        remote_slots[tokens[chosen], slots[chosen]] = dst_rows[chosen]

        my_counts = counts_all[:, self.rank, :].sum(axis=0)
        return _DispatchLayout(
            torch.from_numpy(plan).to(device), torch.from_numpy(weight_indices).to(device),
            align(int(ends[self.rank].max()), alignment),
            int(my_counts.sum()), torch.tensor(my_counts, dtype=torch.int32, device=device),
            [align(int(count), alignment) for count in my_counts],
            torch.tensor(ends[self.rank], dtype=torch.int32, device=device),
            torch.from_numpy(remote_slots).to(device))

    def _dispatch_rows(self, records, expected_rows):
        # The default synchronization should expose all writes on the first read.
        deadline = time.monotonic() + self._settle_timeout
        while True:
            rows = (records[:, 0] >= 0).nonzero().flatten()
            if rows.numel() == expected_rows:
                return rows
            if rows.numel() > expected_rows or time.monotonic() >= deadline:
                raise RuntimeError(f'A3 SHMEM dispatch received {rows.numel()} rows; expected {expected_rows}')
            time.sleep(0.002)

    def _dispatch_metadata(self, rec, rows, num_topk):
        device = rec.device
        slots = torch.full((self.table_rows, num_topk), -1, dtype=torch.int32, device=device)
        if rows.numel():
            valid_records = rec if rows.numel() == rec.size(0) else rec.index_select(0, rows)
            token, slot = valid_records[:, 0], valid_records[:, 1]
            keys = token.to(torch.int64) * num_topk + slot
            # Reject invalid columns before flattening can alias a neighboring
            # token. Duplicate keys would make index_copy_ nondeterministic.
            if ((token >= self.table_rows) | (slot < 0) | (slot >= num_topk)).any().item():
                raise RuntimeError('Out-of-range A3 SHMEM source record')
            if keys.unique().numel() != rows.numel():
                raise RuntimeError('Duplicate A3 SHMEM source record')
            slots.view(-1).index_copy_(0, keys, rows.to(torch.int32))
        k = torch.arange(num_topk, device=device)
        master = torch.where(slots >= 0, k, -1).amax(dim=1)
        valid = (master >= 0).nonzero().flatten()
        metadata = torch.cat((slots[valid].to(torch.int64), valid[:, None], master[valid, None]), dim=1)
        rank_ends = torch.arange(1, self.ranks + 1, device=device) * self.num_max_tokens_per_rank
        psum_rank = torch.searchsorted(valid, rank_ends, out_int32=True)
        return metadata, psum_rank

    def _can_decode_on_device(self, layout):
        # 32-row output tile plus one source band of int32 slots per AIV.
        return (layout.expected_rows > 0 and layout.route_counts is not None
                and self.ranks * layout.recv_splits <= self._num_cores and self.num_topk <= 16
                and ceil_div(self.num_max_tokens_per_rank, layout.recv_splits) * self.num_topk <= _MAX_RECV_BAND_SLOTS)

    def _dispatch_metadata_device(self, rec, layout, num_topk, alignment, expanded=None, *, prepare_outputs=None):
        device = rec.device
        capacity = self.num_max_tokens_per_rank
        metadata = torch.empty((layout.recv_tokens, num_topk + 2), dtype=torch.int64, device=device)
        metadata_blocks = self.ranks * layout.recv_splits
        stats = torch.empty((metadata_blocks, 2), dtype=torch.int32, device=device)
        _C.a3_receive_metadata(rec.data_ptr(), layout.route_counts.data_ptr(), metadata.data_ptr(),
                               stats.data_ptr(), layout.recv_token_ends.data_ptr(), self.payload.data_ptr(),
                               expanded.data_ptr() if expanded is not None else 0,
                               expanded.numel() * expanded.element_size() if expanded is not None else 0,
                               self.ranks, self.rank, layout.expert_counts.numel(), alignment,
                               capacity, num_topk, layout.route_counts.stride(0),
                               self._num_cores if expanded is not None else metadata_blocks, layout.recv_splits)
        if prepare_outputs is None:
            measured = stats.cpu().tolist()
        else:
            staging = self._dispatch_receive_status
            if staging is None or staging.shape != stats.shape:
                staging = torch.empty(stats.shape, dtype=torch.int32, device='cpu', pin_memory=True)
                self._dispatch_receive_status = staging
            # Wait only for the status copy. Output snapshots can be queued
            # while the receive kernel and status copy are still in flight.
            ready = torch.npu.Event()
            staging.copy_(stats, non_blocking=True)
            ready.record()
            try:
                prepare_outputs()
            finally:
                ready.synchronize()
            measured = staging.tolist()
        if sum(rows for rows, _ in measured) != layout.expected_rows or not all(ok for _, ok in measured):
            # A late put may have left a partial snapshot. The caller waits
            # for the row count and retries the decoder before using any data.
            return None
        return metadata, layout.recv_token_ends[layout.recv_splits - 1::layout.recv_splits]

    def dispatch(self, x, topk_idx=None, topk_weights=None, cumulative_local_expert_recv_stats=None,
                 num_experts=None, num_max_tokens_per_rank=None, expert_alignment=None,
                 num_sms=0, num_qps=0, previous_event=None, async_with_compute_stream=False,
                 allocate_on_comm_stream=False, handle=None, do_handle_copy=False, do_cpu_sync=None,
                 do_expand=False, do_zero_padding=False, use_tma_aligned_col_major_sf=False,
                 defer_epilogue=False):
        if handle is not None and hasattr(handle, '_a3_hccl_plan'):
            return super().dispatch(
                x, topk_idx, topk_weights, cumulative_local_expert_recv_stats, num_experts,
                num_max_tokens_per_rank, expert_alignment, num_sms, num_qps, previous_event,
                async_with_compute_stream, allocate_on_comm_stream, handle, do_handle_copy,
                do_cpu_sync, do_expand, do_zero_padding, use_tma_aligned_col_major_sf, defer_epilogue)
        if not do_expand or do_handle_copy or use_tma_aligned_col_major_sf or num_qps:
            raise NotImplementedError('A3 requires expanded dispatch with default QPs and no FP8 scales or handle copy')
        self._wait(previous_event)
        topk_idx, num_experts, tmax, alignment, num_sms, do_cpu_sync = self._dispatch_params(
            x, topk_idx, num_experts, num_max_tokens_per_rank, expert_alignment, num_sms, handle, do_cpu_sync)
        self._check_device(x)
        num_topk = topk_idx.size(1)
        if (x.size(1), num_topk, tmax) != (self.hidden, self.num_topk, self.num_max_tokens_per_rank):
            raise ValueError('Fused A3 dispatch requires the configured hidden size, top-k and token capacity')
        self._check_dispatch_inputs(topk_idx, topk_weights, cumulative_local_expert_recv_stats,
                                    num_experts // self.ranks)
        if self._workspace_event is not None:
            self._workspace_event.current_stream_wait()

        profile = _Profile(self.rank)
        profile.mark('start')
        layout = handle._a3_shmem_layout if handle is not None else None
        cached = None
        cache_key = None
        if layout is None and self._route_cache_enabled:
            if not topk_idx.is_inference():
                cache_key = (topk_idx._version, num_experts, alignment)
            last_route = self._route_cache
            same_route = (cache_key is not None and last_route is not None
                          and last_route.topk_idx is topk_idx and last_route.key == cache_key)
            # Implicit reuse needs group agreement because the layout depends on every sender.
            hit = torch.full((1,), int(same_route), dtype=torch.int32, device=x.device)
            dist.all_reduce(hit, op=dist.ReduceOp.MIN, group=self.group)
            if hit.item():
                cached = last_route
                layout = cached.layout
        count_exchange_orders_clear = layout is None and alignment == 1 and self._stream_pre_barrier
        # Use shared settings for eligibility, even when a rank has no local
        # tokens, so all ranks follow the same collective order.
        pipeline_send = (layout is None and self._stream_pre_barrier and self.row_bytes % 32 == 0
                         and (alignment == 1 or (alignment == 128 and tmax >= 8192))
                         and self._device_layout_fits(num_experts, alignment))
        send_rounds = (_LARGE_DISPATCH_ROUNDS if pipeline_send and alignment == 128 and tmax == 16384
                       and self.ranks == 8 and self.hidden == 7168 and num_topk == 6 and num_experts == 256 else 0)
        records_cleared = count_exchange_orders_clear or pipeline_send
        if layout is None:
            # Like SGL NotifyDispatch, order local receiver preparation before
            # the group count exchange. Groups with no padding only clear records.
            if records_cleared:
                self.records[:self.num_expanded_max].fill_(-1)
            if send_rounds:
                layout = self._build_dispatch_layout_device(topk_idx, num_experts, alignment, send_rounds=send_rounds)
            elif pipeline_send:
                weights = topk_weights.contiguous() if topk_weights is not None else None
                layout = self._build_dispatch_layout_device(topk_idx, num_experts, alignment,
                                                            payload=x.contiguous(), weights=weights)
            else:
                layout = self._build_dispatch_layout(topk_idx, num_experts, alignment)
            if layout is None:
                # The early-send path can still have a guarded launch or a
                # stream barrier queued after the CPU header became visible.
                if pipeline_send:
                    self._workspace_event = self.capture()
                return super().dispatch(
                    x=x, topk_idx=topk_idx, topk_weights=topk_weights,
                    cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
                    num_experts=num_experts, num_max_tokens_per_rank=tmax, expert_alignment=alignment,
                    num_sms=num_sms, async_with_compute_stream=async_with_compute_stream,
                    do_cpu_sync=do_cpu_sync, do_expand=True, do_zero_padding=do_zero_padding,
                    defer_epilogue=defer_epilogue)
        pipeline_send = pipeline_send and not layout.group_has_padding
        rounds = bool(send_rounds) and pipeline_send
        profile.mark('layout')

        has_padding = layout.expanded_rows != layout.expected_rows
        expanded = None
        copy_stream = None
        if rounds:
            send_weights = topk_weights.contiguous() if topk_weights is not None else None
            expanded, copy_stream = self._send_dispatch_rounds(layout, x.contiguous(), send_weights)
        elif not pipeline_send:
            if has_padding:
                self.payload[:layout.expanded_rows].zero_()
            if not records_cleared:
                self.records[:layout.expanded_rows].fill_(-1)
            gather_in_mte = x.is_contiguous() and self.row_bytes % 32 == 0
            send = x if gather_in_mte else x.index_select(0, layout.tokens).contiguous()
            weights = topk_weights.contiguous() if topk_weights is not None else None
            if not count_exchange_orders_clear:
                self._prepare_plan()
            self._launch_plan(layout.plan, send, weights, route_keys=layout.weight_indices, gather_payload=gather_in_mte)
            self._complete_plan()
        profile.mark('transfer')

        rec = self.records[:layout.expanded_rows]
        device_metadata = None
        expanded_weights = None
        handle_fields = None

        def prepare_outputs():
            nonlocal expanded_weights, handle_fields
            if topk_weights is not None:
                expanded_weights = rec[:, 2].clone().view(torch.float32)
            handle_fields = layout.snapshot_handle_fields()

        use_device_metadata = handle is None and cached is None and self._can_decode_on_device(layout)
        try:
            if use_device_metadata:
                if not rounds and self._num_cores > self.ranks * layout.recv_splits:
                    expanded = self.payload.new_empty((layout.expanded_rows, self.hidden))
                if pipeline_send and alignment == 128:
                    device_metadata = self._dispatch_metadata_device(rec, layout, num_topk, alignment,
                                                                     None if rounds else expanded,
                                                                     prepare_outputs=prepare_outputs)
                else:
                    device_metadata = self._dispatch_metadata_device(rec, layout, num_topk, alignment, expanded)
        finally:
            if copy_stream is not None:
                torch.npu.current_stream().wait_stream(copy_stream)
        if device_metadata is None:
            expanded = None
            expanded_weights = None
            rows = self._dispatch_rows(rec, layout.expected_rows)
            if use_device_metadata:
                # A full row count alone does not prove that (token, slot)
                # pairs are valid and unique or belong to the expected source.
                device_metadata = self._dispatch_metadata_device(rec, layout, num_topk, alignment)
                if device_metadata is None:
                    raise RuntimeError('Invalid A3 SHMEM source records after receive retry')
        if handle is None:
            if cached is None:
                if device_metadata is None:
                    metadata, psum_rank = self._dispatch_metadata(rec, rows, num_topk)
                else:
                    metadata, psum_rank = device_metadata
                if cache_key is not None:
                    self._route_cache = _RouteCache(topk_idx, cache_key, layout, metadata, psum_rank)
            else:
                metadata, psum_rank = cached.metadata, cached.psum_rank
            num_recv_tokens = metadata.size(0) if do_cpu_sync else self.table_rows
            if num_recv_tokens > metadata.size(0):
                padding = metadata.new_full((num_recv_tokens - metadata.size(0), num_topk + 2), -1)
                handle_metadata = torch.cat((metadata, padding), dim=0)
            else:
                handle_metadata = metadata.clone() if cache_key is not None else metadata
            if handle_fields is None:
                handle_fields = layout.snapshot_handle_fields()
            expert_ends, expert_counts, remote_slots, forward_slots = handle_fields
            handle = EPHandle(True, num_experts, alignment, tmax, num_sms, topk_idx,
                              num_recv_tokens, layout.expanded_rows, layout.aligned_counts.copy(),
                              psum_rank.clone(), expert_ends, expert_counts,
                              handle_metadata, remote_slots, forward_slots)
            handle._a3_owner = self._handle_owner
            handle._a3_shmem_layout = layout

        if topk_weights is not None and expanded_weights is None:
            weight_bits = rec[:, 2]
            if has_padding:
                weight_bits = weight_bits.masked_fill(rec[:, 0] < 0, 0)
            else:
                weight_bits = weight_bits.clone()
            expanded_weights = weight_bits.view(torch.float32)
        # All dispatch results must survive reuse of the symmetric workspace.
        if expanded is None:
            expanded = self.payload[:layout.expanded_rows].clone()
        if defer_epilogue:
            self._workspace_event = self.capture()
        profile.mark('output')
        profile.report('dispatch')

        def epilogue():
            if cumulative_local_expert_recv_stats is not None:
                cumulative_local_expert_recv_stats.add_(layout.expert_counts)
            return expanded, None, expanded_weights, handle

        result = self._finish(epilogue, async_with_compute_stream, defer_epilogue,
                              (expanded, expanded_weights, cumulative_local_expert_recv_stats, layout.expert_counts))
        if not defer_epilogue:
            self._workspace_event = self.capture()
        return result

    def _combine_plan(self, handle, with_weights):
        meta = handle.recv_src_metadata
        key = (None if meta.is_inference() else meta._version, with_weights)
        cached = getattr(handle, '_a3_combine_plan', None)
        if cached is not None and cached[0] is meta and cached[1] == key:
            return cached[2:]
        topk_idx = handle.topk_idx
        num_topk = topk_idx.size(1)
        flat = meta[:, :num_topk].reshape(-1)
        valid = (flat >= 0).nonzero().flatten()
        src_rows = flat[valid]
        tokens = meta[:, -2].contiguous()[valid // num_topk]
        owners = tokens // self.num_max_tokens_per_rank
        owner_rows = (tokens % self.num_max_tokens_per_rank) * num_topk + valid % num_topk
        plan = torch.empty((src_rows.numel(), 6), dtype=torch.int64, device=meta.device)
        if src_rows.numel():
            plan[:, 0] = self.y_off + owner_rows * self.row_bytes
            plan[:, 1] = src_rows * self.row_bytes
            plan[:, 2] = self.records_off + owner_rows * 4 if with_weights else -1
            plan[:, 3] = torch.arange(src_rows.numel(), device=meta.device) * 4 if with_weights else 0
            plan[:, 4] = self.row_bytes
            plan[:, 5] = owners | ((4 if with_weights else 0) << 32)
        padding = ((topk_idx < 0) | (topk_idx >= handle.num_experts)).reshape(-1).nonzero().flatten()
        if not meta.is_inference():
            handle._a3_combine_plan = (meta, key, plan, src_rows, padding)
        return plan, src_rows, padding

    def combine(self, x, handle, topk_weights=None, bias=None, num_sms=0, num_qps=0,
                previous_event=None, async_with_compute_stream=False,
                allocate_on_comm_stream=False, defer_epilogue=False,
                use_fp32_output=False, *, routing_weights=None):
        if hasattr(handle, '_a3_hccl_plan'):
            return super().combine(x, handle, topk_weights, bias, num_sms, num_qps, previous_event,
                                   async_with_compute_stream, allocate_on_comm_stream, defer_epilogue,
                                   use_fp32_output, routing_weights=routing_weights)
        if num_qps:
            raise NotImplementedError('Explicit QP counts are unavailable on A3')
        self._wait(previous_event)
        self._check_handle(handle)
        self._check_combine_inputs(x, handle, topk_weights)
        self._check_device(x)
        if x.size(1) != self.hidden:
            raise ValueError('Fused A3 combine requires the configured hidden size')
        if self._workspace_event is not None:
            self._workspace_event.current_stream_wait()

        profile = _Profile(self.rank)
        profile.mark('start')
        topk_idx = handle.topk_idx
        self._check_routing_weights(routing_weights, topk_idx)
        num_tokens, num_topk = topk_idx.shape
        num_local_experts = handle.num_experts // self.ranks
        plan, src_rows, padding = self._combine_plan(handle, topk_weights is not None)
        y_full = self.y[:num_tokens]
        if routing_weights is None and padding.numel():
            y_flat = y_full.view(-1, self.hidden)
            if padding.numel() * 4 > y_flat.size(0):
                y_flat.zero_()
            else:
                y_flat.index_fill_(0, padding, 0)

        # Combine returns only the weight bits. Reuse the beginning of the dispatch
        # record region as a packed FP32 table indexed by the owner's (token, k).
        w_full = None
        send_weights = None
        if topk_weights is not None:
            w_full = self.records.view(-1)[:num_tokens * num_topk].view(torch.float32).view(num_tokens, num_topk)
            w_full.zero_()
            send_weights = topk_weights.reshape(-1).index_select(0, src_rows)
        self._prepare_plan()
        payload = x.contiguous()
        self._launch_plan(plan, payload, send_weights)
        self._complete_plan()
        profile.mark('transfer')
        if w_full is not None:
            w_full = w_full.clone()
        bias_0, bias_1 = EPBuffer._unpack_bias(bias)
        if defer_epilogue:
            # A later combine may receive into self.y before the callback runs.
            y_full = y_full.clone()
            self._workspace_event = self.capture()

        def epilogue():
            if not num_tokens:
                dtype = torch.float32 if use_fp32_output else y_full.dtype
                return y_full.new_empty((0, self.hidden), dtype=dtype), w_full
            bias_sum = self._combine_bias(bias_0, bias_1)
            fused = (not use_fp32_output and bias_sum is None
                     and os.environ.get('DEEP_EP_A3_FUSED_EPILOGUE', '1') == '1')
            if routing_weights is not None:
                if fused and _C.a3_weighted_reduce_fits(num_topk, self.hidden):
                    combined_x = y_full.new_empty((num_tokens, self.hidden))
                    routes = topk_idx.contiguous()
                    gates = routing_weights.contiguous()
                    stream = torch.npu.current_stream()
                    routes.record_stream(stream)
                    gates.record_stream(stream)
                    _C.a3_weighted_reduce(y_full.data_ptr(), routes.data_ptr(), gates.data_ptr(),
                                          combined_x.data_ptr(), num_tokens, num_topk, self.hidden,
                                          handle.num_experts, routes.dtype == torch.int64, self._num_cores)
                else:
                    combined_x = self._weighted_reduce(y_full, topk_idx, routing_weights, handle.num_experts,
                                                        bias_sum, use_fp32_output)
            elif fused and _C.a3_epilogue_fits(num_topk, self.hidden):
                owners = topk_idx // num_local_experts
                sorted_owners, perm = torch.sort(owners.float(), dim=-1, stable=True)
                perm = perm.to(torch.int32).contiguous()
                run_end = torch.ones_like(perm)
                run_end[:, :-1] = sorted_owners[:, :-1] != sorted_owners[:, 1:]
                combined_x = y_full.new_empty((num_tokens, self.hidden))
                _C.a3_epilogue_launch(y_full.data_ptr(), perm.data_ptr(), run_end.data_ptr(), 0,
                                      combined_x.data_ptr(), num_tokens, num_topk, self.hidden, self._num_cores)
            else:
                owners = topk_idx // num_local_experts
                combined_x = self._ordered_accumulate(
                    self._grouped_reduce(y_full, owners), bias_sum, use_fp32_output)
            profile.mark('reduce')
            profile.report('combine')
            return combined_x, w_full

        result = self._finish(epilogue, async_with_compute_stream, defer_epilogue,
                              (y_full, w_full, topk_idx, bias_0, bias_1, routing_weights))
        if not defer_epilogue:
            self._workspace_event = self.capture()
        return result

    def print_memory_usage(self):
        super().print_memory_usage()
        print(f'A3 EP rank {self.rank}: {self.heap_bytes} bytes of SHMEM heap capacity')

    def destroy(self):
        if self._destroyed:
            return
        with torch.npu.device(self._device):
            torch.npu.synchronize()
            dist.barrier(group=self.group)
            self.payload = self.y = self.records = None
            self.shmem_C.close()
        self._route_cache = None
        self._workspace_event = None
        self._dispatch_header_cpu = None
        self._dispatch_receive_status = None
        self._dispatch_round_streams = None
        super().destroy()
