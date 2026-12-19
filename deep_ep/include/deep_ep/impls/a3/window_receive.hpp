#pragma once

#include <deep_ep/impls/a3/layout_io.hpp>
#include <deep_ep/impls/a3/window_config.hpp>
#include <deep_ep/common/exception.hpp>

namespace deep_ep::a3 {

// SGL Normal (fb399e86): NotifyDispatch builds inclusive (expert, source)
// prefixes per round. Buffer::intranode_dispatch sums those prefixes and
// CamMoeDispatchNormal places each source's rounds consecutively per expert.
// One AIV owns one source, including its disjoint ranges in both permutations.
extern "C" __global__ __vector__ void a3_window_receive_impl(
        __gm__ int32_t* src_addr, __gm__ int32_t* head_addr, __gm__ int32_t* ends_addr,
        __gm__ int32_t* gates_addr, __gm__ int64_t* meta_addr, __gm__ int64_t* slots_addr,
        __gm__ int64_t* order_addr, __gm__ int32_t* ordered_addr, int32_t metadata_rows) {
    using namespace AscendC;
    using namespace dispatch_layout;
    using namespace window_receive;
    const int32_t source = GetBlockIdx();
    const int32_t ranks = GetBlockNum();
    GlobalTensor<int32_t> src, head, ends;
    GlobalTensor<int64_t> metadata, slots, order;
    // Reorder the FP32 payload as words, including signed zeros and NaN bits.
    GlobalTensor<int32_t> gates, ordered;
    src.SetGlobalBuffer(src_addr);
    head.SetGlobalBuffer(head_addr);
    ends.SetGlobalBuffer(ends_addr);
    metadata.SetGlobalBuffer(meta_addr);
    slots.SetGlobalBuffer(slots_addr);
    order.SetGlobalBuffer(order_addr);
    if (gates_addr != nullptr) {
        gates.SetGlobalBuffer(gates_addr);
        ordered.SetGlobalBuffer(ordered_addr);
    }

    // 64 KiB token heads + 3 x 32 KiB (links, rows, FP32 gates) + tiles.
    TPipe pipe;
    TBuf<> prefix_buf, first_buf, next_buf, row_buf, gate_buf, src_buf, meta_buf, slot_buf, out_buf;
    pipe.InitBuffer(prefix_buf, (kExperts + ranks) * sizeof(int32_t));
    pipe.InitBuffer(first_buf, kTokens * sizeof(int32_t));
    pipe.InitBuffer(next_buf, kMaxRoutes * sizeof(int32_t));
    pipe.InitBuffer(row_buf, kMaxRoutes * sizeof(int32_t));
    pipe.InitBuffer(gate_buf, kMaxRoutes * sizeof(int32_t));
    pipe.InitBuffer(src_buf, kTile * 3 * sizeof(int32_t));
    pipe.InitBuffer(meta_buf, kTile * kWidth * sizeof(int64_t));
    pipe.InitBuffer(slot_buf, kTile * sizeof(int64_t));
    pipe.InitBuffer(out_buf, kTile * sizeof(int32_t));
    auto prefix = prefix_buf.Get<int32_t>();
    auto first = first_buf.Get<int32_t>();
    auto links = next_buf.Get<int32_t>();
    auto rows = row_buf.Get<int32_t>();
    auto weights = gate_buf.Get<int32_t>();
    auto triples = src_buf.Get<int32_t>();
    auto meta = meta_buf.Get<int64_t>();
    auto slot_tile = slot_buf.Get<int64_t>();
    auto out = out_buf.Get<int32_t>();
    Duplicate(first, static_cast<int32_t>(-1), kTokens);
    load(prefix, head, kExperts);
    load(prefix[kExperts], ends, ranks);
    sync<HardEvent::MTE2_S>();
    sync<HardEvent::V_S>();

    const int32_t meta_begin = source == 0 ? 0 : prefix.GetValue(kExperts + source - 1);
    const int32_t meta_end = prefix.GetValue(kExperts + source);
    const int32_t valid_rows = prefix.GetValue(kExperts + ranks - 1);
    if (meta_begin < 0 || meta_end < meta_begin || meta_end > valid_rows || valid_rows > metadata_rows ||
        meta_end - meta_begin > kTokens || (metadata_rows != valid_rows && metadata_rows != ranks * kTokens)) {
        EP_DEVICE_ASSERT(false);
        return;
    }
    // Derive the source-major AlltoAllV range from the same expert prefixes.
    int32_t weight_base = 0, route_count = 0;
    for (int32_t e = 0; e < kExperts; e += ranks) {
        const int32_t start = e == 0 ? 0 : prefix.GetValue(e - 1);
        const int32_t begin = source == 0 ? start : prefix.GetValue(e + source - 1);
        const int32_t end = prefix.GetValue(e + source);
        const int32_t expert_end = prefix.GetValue(e + ranks - 1);
        if (start < 0 || begin < start || end < begin || end > expert_end || expert_end > kTokens * kTopK) {
            EP_DEVICE_ASSERT(false);
            return;
        }
        weight_base += begin - start;
        route_count += end - begin;
    }
    if (route_count > kMaxRoutes || weight_base + route_count > kTokens * kTopK ||
        meta_end - meta_begin > route_count || prefix.GetValue(kExperts - 1) != kTokens * kTopK) {
        EP_DEVICE_ASSERT(false);
        return;
    }
    // With do_cpu_sync=False, distribute the unused metadata tail over all
    // sources, including sources without routes. It never overlaps live rows.
    if (valid_rows < metadata_rows) {
        auto padding = meta_buf.Get<int32_t>();
        Duplicate(padding, static_cast<int32_t>(-1), kTile * kWidth * 2);
        sync<HardEvent::V_MTE3>();
        for (int32_t row = valid_rows + source * kTile; row < metadata_rows; row += ranks * kTile) {
            const int32_t n = smaller(kTile, metadata_rows - row);
            store(metadata[row * kWidth], meta, n * kWidth);
        }
        sync<HardEvent::MTE3_S>();
    }
    if (route_count == 0)
        return;
    const bool unique = meta_end - meta_begin == route_count;
    // The first nonempty triple tile fences both reads on the same MTE2
    // pipeline. The empty-source path above issues no gate DMA.
    if (gates_addr != nullptr)
        load(weights, gates[weight_base], route_count);

    // A node packs (source-local route index, top-k slot). Insert into a
    // short ordered list only when a token has multiple local expert hits.
    int32_t index = 0;
    for (int32_t i = source; i < kExperts; i += ranks) {
        const int32_t begin = i == 0 ? 0 : prefix.GetValue(i - 1);
        const int32_t end = prefix.GetValue(i);
        for (int32_t start = begin; start < end; start += kTile) {
            const int32_t n = smaller(kTile, end - start);
            load(triples, src[start * 3], 3 * n);
            sync<HardEvent::MTE2_S>();
            for (int32_t j = 0; j < n; ++j, ++index) {
                const int32_t token = triples.GetValue(3 * j + 1);
                const int32_t slot = triples.GetValue(3 * j + 2);
                if (triples.GetValue(3 * j) != source || token < 0 || token >= kTokens || slot < 0 || slot >= kTopK) {
                    EP_DEVICE_ASSERT(false);
                    return;
                }
                const int32_t entry = (index << 3) | slot;
                rows.SetValue(index, start + j);
                if (unique) {
                    first.SetValue(token, entry);
                    continue;
                }
                int32_t prev = -1, node = first.GetValue(token);
                while (node >= 0 && (node & 7) < slot) {
                    prev = node >> 3;
                    node = links.GetValue(prev);
                }
                if (node >= 0 && (node & 7) == slot) {
                    EP_DEVICE_ASSERT(false);
                    return;
                }
                if (prev < 0)
                    first.SetValue(token, entry);
                else
                    links.SetValue(prev, entry);
                links.SetValue(index, node);
            }
            sync<HardEvent::S_MTE2>();
        }
    }

    // Compact in token order. Metadata counts unique tokens, whereas slots
    // count routes, so flush the two tiles independently.
    int32_t token_row = meta_begin, pos = 0, buffered = 0, pending = 0;
    for (int32_t token = 0; token < kTokens; ++token) {
        int32_t node = first.GetValue(token);
        if (node < 0)
            continue;
        if (token_row >= meta_end) {
            EP_DEVICE_ASSERT(false);
            return;
        }
        const int32_t offset = buffered * kWidth;
        for (int32_t k = 0; k < kTopK; ++k)
            meta.SetValue(offset + k, -1);
        int32_t master = -1;
        do {
            const int32_t local = node >> 3;
            master = node & 7;
            const int32_t row = rows.GetValue(local);
            meta.SetValue(offset + master, row);
            slot_tile.SetValue(pending++, row);
            // The native row is consumed. Reuse its UB entry for the inverse.
            rows.SetValue(local, pos++);
            node = unique ? -1 : links.GetValue(local);
            if (pending == kTile || pos == route_count) {
                sync<HardEvent::S_MTE3>();
                store(slots[weight_base + pos - pending], slot_tile, pending);
                sync<HardEvent::MTE3_S>();
                pending = 0;
            }
        } while (node >= 0);
        meta.SetValue(offset + kTopK, source * kTokens + token);
        meta.SetValue(offset + kTopK + 1, master);
        ++token_row;
        if (++buffered == kTile || token_row == meta_end) {
            sync<HardEvent::S_MTE3>();
            store(metadata[(token_row - buffered) * kWidth], meta, buffered * kWidth);
            sync<HardEvent::MTE3_S>();
            buffered = 0;
        }
    }
    if (token_row != meta_end || pos != route_count) {
        EP_DEVICE_ASSERT(false);
        return;
    }

    // Consecutive writes in native expert order. Preserve the inverse even
    // without gates: a later cached call may supply new FP32 weights.
    index = 0;
    for (int32_t i = source; i < kExperts; i += ranks) {
        const int32_t begin = i == 0 ? 0 : prefix.GetValue(i - 1);
        const int32_t end = prefix.GetValue(i);
        for (int32_t start = begin; start < end; start += kTile) {
            const int32_t n = smaller(kTile, end - start);
            for (int32_t j = 0; j < n; ++j) {
                const int32_t local = rows.GetValue(index++);
                slot_tile.SetValue(j, weight_base + local);
                if (gates_addr != nullptr)
                    out.SetValue(j, weights.GetValue(local));
            }
            sync<HardEvent::S_MTE3>();
            store(order[start], slot_tile, n);
            if (gates_addr != nullptr)
                store(ordered[start], out, n);
            sync<HardEvent::MTE3_S>();
        }
    }
}

}  // namespace deep_ep::a3
