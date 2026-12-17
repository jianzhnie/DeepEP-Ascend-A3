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
from ..utils.math import align


@dataclass(frozen=True)
class _DispatchLayout:
    plan: torch.Tensor
    tokens: torch.Tensor
    weight_indices: torch.Tensor
    expanded_rows: int
    expected_rows: int
    expert_counts: torch.Tensor
    aligned_counts: list[int]
    expert_ends: torch.Tensor
    remote_slots: torch.Tensor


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
        self._route_cache_enabled = os.environ.get('DEEP_EP_A3_ROUTE_CACHE', '1') == '1'
        self._allocate_symmetric_regions()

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
        starts = np.zeros_like(totals)
        for expert in range(1, totals.shape[1]):
            starts[:, expert] = align(starts[:, expert - 1] + totals[:, expert - 1], expert_alignment)
        ends = starts + totals
        # Input order is [source, destination, expert]. Within each expert, preceding
        # sources occupy the first slots in ascending process-group rank order.
        preceding = counts_all.cumsum(axis=0, dtype=np.int64) - counts_all
        offsets = starts[:, None, :] + preceding.transpose(1, 0, 2)
        return starts, offsets, align(int(ends.max()), expert_alignment), ends

    def _check_device(self, x):
        if x.device != self.payload.device or torch.npu.current_device() != self._device:
            raise ValueError('Fused A3 EP must run on the NPU that owns its symmetric workspace')

    def _launch_plan(self, plan, payload_src, records_src):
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
            for tensor in (plan, payload_src, records_src):
                if tensor.numel():
                    tensor.record_stream(stream)
        _C.a3_shmem_launch_plan(payload_src.data_ptr(), records_src.data_ptr(), self.sym_base,
                               plan.data_ptr(), plan.size(0), self._num_cores, self.plan_ub_bytes,
                               self.ffts_addr)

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

    def _build_dispatch_layout(self, topk_idx, num_experts, alignment):
        device = topk_idx.device
        num_topk = topk_idx.size(1)
        num_local_experts = num_experts // self.ranks
        valid = (topk_idx >= 0) & (topk_idx < num_experts)
        tokens, ks = valid.nonzero(as_tuple=True)
        experts = topk_idx[tokens, ks].to(torch.int64)
        # Float32 keys use the AiCore sort. Keep large expert IDs in integer order.
        order = torch.argsort(experts.float() if num_experts <= 2**24 else experts, stable=True)
        tokens, ks, experts = tokens[order], ks[order], experts[order]
        destinations, local_experts = experts // num_local_experts, experts % num_local_experts
        counts = torch.bincount(experts, minlength=num_experts)
        local_counts = counts.view(self.ranks, num_local_experts).to(torch.int32)
        gathered = [torch.empty_like(local_counts) for _ in range(self.ranks)]
        dist.all_gather(gathered, local_counts, group=self.group)
        counts_all = torch.stack(gathered).cpu().numpy()
        _, offsets, required, ends = self.compute_layout(counts_all, alignment)
        if required > self.num_expanded_max:
            return None

        # A plan entry covers a contiguous range in one (destination, expert) segment.
        end_offsets = counts.cumsum(0)
        position = torch.arange(tokens.numel(), device=device) - (end_offsets - counts)[experts]
        peer_offsets = torch.from_numpy(offsets[:, self.rank, :].copy()).to(device)
        dst_rows = peer_offsets[destinations, local_experts] + position
        heads = (position % self.rows_per_put == 0).nonzero().flatten()
        chunk_rows = torch.clamp(counts[experts[heads]] - position[heads], max=self.rows_per_put)
        plan = torch.empty((heads.numel(), 6), dtype=torch.int64, device=device)
        if heads.numel():
            plan[:, 0] = dst_rows[heads] * self.row_bytes
            plan[:, 1] = heads * self.row_bytes
            plan[:, 2] = self.records_off + dst_rows[heads] * self.record_bytes
            plan[:, 3] = heads * self.record_bytes
            plan[:, 4] = chunk_rows * self.row_bytes
            plan[:, 5] = destinations[heads] | ((chunk_rows * self.record_bytes) << 32)

        weights = tokens * num_topk + ks
        remote_slots = torch.full_like(topk_idx, -1, dtype=torch.int32)
        if tokens.numel():
            owner = torch.where(valid, topk_idx // num_local_experts, -1)
            one_hot = (owner.unsqueeze(-1) == torch.arange(self.ranks, device=device)).to(torch.int32)
            first = (one_hot.cumsum(1) == 1).reshape(-1, self.ranks)
            chosen = (destinations != self.rank) & first[weights, destinations]
            if bool(chosen.any().item()):
                remote_slots[tokens[chosen], ks[chosen]] = dst_rows[chosen].to(torch.int32)

        my_counts = counts_all[:, self.rank, :].sum(axis=0)
        return _DispatchLayout(plan, tokens, weights, align(int(ends[self.rank].max()), alignment),
                               int(my_counts.sum()), torch.tensor(my_counts, dtype=torch.int32, device=device),
                               [align(int(count), alignment) for count in my_counts],
                               torch.tensor(ends[self.rank], dtype=torch.int32, device=device), remote_slots)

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
            tokens = rec[rows, 0].to(torch.int64)
            ks = rec[rows, 1].to(torch.int64)
            keys = tokens * num_topk + ks
            # Sort scatter keys for the Ascend indexing kernel.
            order = torch.argsort(keys.float() if self.table_rows * num_topk <= 2**24 else keys, stable=True)
            slots[tokens[order], ks[order]] = rows[order].to(torch.int32)
        k = torch.arange(num_topk, device=device)
        master = torch.where(slots >= 0, k, -1).amax(dim=1)
        valid = (master >= 0).nonzero().flatten()
        metadata = torch.cat((slots[valid].to(torch.int64), valid[:, None], master[valid, None]), dim=1)
        source_ranks = valid // self.num_max_tokens_per_rank
        psum_rank = torch.bincount(source_ranks, minlength=self.ranks).cumsum(0).to(torch.int32)
        return metadata, psum_rank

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
        if layout is None:
            layout = self._build_dispatch_layout(topk_idx, num_experts, alignment)
            if layout is None:
                return super().dispatch(
                    x=x, topk_idx=topk_idx, topk_weights=topk_weights,
                    cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
                    num_experts=num_experts, num_max_tokens_per_rank=tmax, expert_alignment=alignment,
                    num_sms=num_sms, async_with_compute_stream=async_with_compute_stream,
                    do_cpu_sync=do_cpu_sync, do_expand=True, do_zero_padding=do_zero_padding,
                    defer_epilogue=defer_epilogue)
        profile.mark('layout')

        self.payload[:layout.expanded_rows].zero_()
        self.records[:layout.expanded_rows].fill_(-1)
        weights = (topk_weights.reshape(-1).index_select(0, layout.weight_indices).view(torch.int32)
                   if topk_weights is not None else torch.zeros_like(layout.tokens, dtype=torch.int32))
        send_records = torch.stack(((layout.tokens + self.rank * tmax).to(torch.int32),
                                    (layout.weight_indices % num_topk).to(torch.int32), weights), dim=1).contiguous()
        send = x.index_select(0, layout.tokens).contiguous()
        self._prepare_plan()
        self._launch_plan(layout.plan, send, send_records)
        self._complete_plan()
        profile.mark('transfer')

        rec = self.records[:layout.expanded_rows]
        rows = self._dispatch_rows(rec, layout.expected_rows)
        if handle is None:
            if cached is None:
                metadata, psum_rank = self._dispatch_metadata(rec, rows, num_topk)
                if cache_key is not None:
                    self._route_cache = _RouteCache(topk_idx, cache_key, layout, metadata, psum_rank)
            else:
                metadata, psum_rank = cached.metadata, cached.psum_rank
            num_recv_tokens = metadata.size(0) if do_cpu_sync else self.table_rows
            handle_metadata = metadata.clone()
            if num_recv_tokens > metadata.size(0):
                padding = metadata.new_full((num_recv_tokens - metadata.size(0), num_topk + 2), -1)
                handle_metadata = torch.cat((metadata, padding), dim=0)
            handle = EPHandle(True, num_experts, alignment, tmax, num_sms, topk_idx,
                              num_recv_tokens, layout.expanded_rows, layout.aligned_counts.copy(),
                              psum_rank.clone(), layout.expert_ends.clone(), layout.expert_counts.clone(),
                              handle_metadata, layout.remote_slots.clone(), layout.remote_slots.clone())
            handle._a3_owner = self._handle_owner
            handle._a3_shmem_layout = layout

        expanded_weights = None
        if topk_weights is not None:
            expanded_weights = topk_weights.new_zeros(layout.expanded_rows)
            if rows.numel():
                expanded_weights[rows] = rec[rows, 2].view(torch.float32)
        # All dispatch results must survive reuse of the symmetric workspace.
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
                              (cumulative_local_expert_recv_stats, layout.expert_counts))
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
                use_fp32_output=False):
        if hasattr(handle, '_a3_hccl_plan'):
            return super().combine(x, handle, topk_weights, bias, num_sms, num_qps, previous_event,
                                   async_with_compute_stream, allocate_on_comm_stream, defer_epilogue,
                                   use_fp32_output)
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
        num_tokens, num_topk = topk_idx.shape
        num_local_experts = handle.num_experts // self.ranks
        plan, src_rows, padding = self._combine_plan(handle, topk_weights is not None)
        y_full = self.y[:num_tokens]
        y_flat = y_full.view(-1, self.hidden)
        if padding.numel() * 4 > y_flat.size(0):
            y_flat.zero_()
        elif padding.numel():
            y_flat.index_fill_(0, padding, 0)

        # Combine returns only the weight bits. Reuse the beginning of the dispatch
        # record region as a packed FP32 table indexed by the owner's (token, k).
        w_full = None
        send_weights = self.records[:0]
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
            owners = topk_idx // num_local_experts
            if (not use_fp32_output and bias_sum is None
                    and os.environ.get('DEEP_EP_A3_FUSED_EPILOGUE', '1') == '1'
                    and _C.a3_epilogue_fits(num_topk, self.hidden)):
                sorted_owners, perm = torch.sort(owners.float(), dim=-1, stable=True)
                perm = perm.to(torch.int32).contiguous()
                run_end = torch.ones_like(perm)
                run_end[:, :-1] = sorted_owners[:, :-1] != sorted_owners[:, 1:]
                combined_x = y_full.new_empty((num_tokens, self.hidden))
                _C.a3_epilogue_launch(y_full.data_ptr(), perm.data_ptr(), run_end.data_ptr(), 0,
                                      combined_x.data_ptr(), num_tokens, num_topk, self.hidden, self._num_cores)
            else:
                combined_x = self._ordered_accumulate(
                    self._grouped_reduce(y_full, owners), bias_sum, use_fp32_output)
            profile.mark('reduce')
            profile.report('combine')
            return combined_x, w_full

        result = self._finish(epilogue, async_with_compute_stream, defer_epilogue,
                              (y_full, topk_idx, bias_0, bias_1))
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
        super().destroy()
