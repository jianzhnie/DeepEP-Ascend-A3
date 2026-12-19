#pragma once

#include <deep_ep/impls/a3/layout_io.hpp>

namespace deep_ep::a3 {

namespace dispatch_layout {

constexpr int32_t kRoutesPerTile = 256;
constexpr int32_t kPlanEntriesPerTile = 32;
constexpr int32_t kPlanWords = 6;

__aicore__ inline int64_t aligned(int64_t n, int32_t alignment) {
    return (n + alignment - 1) / alignment * alignment;
}

struct Geometry {
    static constexpr int32_t kDestination = 0;
    static constexpr int32_t kSendStart = 1;
    static constexpr int32_t kPlanStart = 2;
    static constexpr int32_t kLocalCount = 3;
    static constexpr int32_t kFields = 4;
};

}  // namespace dispatch_layout

#if DEEP_EP_A3_LAYOUT_STAGE == 1
// Adapted from DispatchLayout::Process in sgl-project/sgl-kernel-npu
// (fb399e86f378e6fce52ad4f548f6ac925c705c0a, MIT, see sgl-dispatch-layout.LICENSE).
extern "C" __global__ __aicore__ void a3_route_histogram_impl(
        __gm__ int64_t* route_addr, __gm__ int32_t* histogram_addr,
        int32_t num_tokens, int32_t topk, int32_t num_experts, int32_t expert_stride, int32_t ranks,
        int32_t tokens_per_block, int32_t recv_splits, int32_t recv_band) {
    using namespace AscendC;
    using namespace dispatch_layout;
    const auto block = static_cast<int32_t>(GetBlockIdx());
    const auto blocks = static_cast<int32_t>(GetBlockNum());
    const int32_t first_token = block * tokens_per_block;
    const int32_t last_token = smaller(num_tokens, first_token + tokens_per_block);
    const int32_t rank_stride = aligned(ranks * recv_splits, 8);
    const int32_t local_experts = num_experts / ranks;
    GlobalTensor<int64_t> routes;
    GlobalTensor<int32_t> histogram;
    routes.SetGlobalBuffer(route_addr);
    histogram.SetGlobalBuffer(histogram_addr);
    TPipe pipe;
    TBuf<> route_buf, count_buf, ranks_buf;
    pipe.InitBuffer(route_buf, kRoutesPerTile * sizeof(int64_t));
    pipe.InitBuffer(count_buf, expert_stride * sizeof(int32_t));
    pipe.InitBuffer(ranks_buf, rank_stride * sizeof(int32_t));
    auto ids = route_buf.Get<int64_t>();
    auto counts = count_buf.Get<int32_t>();
    auto per_rank = ranks_buf.Get<int32_t>();
    Duplicate(counts, static_cast<int32_t>(0), expert_stride);
    Duplicate(per_rank, static_cast<int32_t>(0), rank_stride);
    sync<HardEvent::V_MTE3>();
    store(histogram[block * expert_stride], counts, expert_stride);
    // The final row receives the sum passed to the HCCL count exchange.
    if (block == blocks - 1) {
        store(histogram[blocks * expert_stride], counts, expert_stride);
        store(histogram[(blocks + 1) * expert_stride], per_rank, rank_stride);
    }
    sync<HardEvent::MTE3_S>();
    sync<HardEvent::V_S>();
    int32_t slot = 0;
    int32_t token = first_token;
    uint64_t seen = 0;
    for (int32_t first = first_token * topk; first < last_token * topk; first += kRoutesPerTile) {
        const int32_t n = smaller(kRoutesPerTile, last_token * topk - first);
        load(ids, routes[first], n);
        sync<HardEvent::MTE2_S>();
        for (int32_t i = 0; i < n; ++i) {
            const int64_t expert = ids.GetValue(i);
            if (expert >= 0 && expert < num_experts) {
                counts.SetValue(expert, counts.GetValue(expert) + 1);
                // SGL also counts each token once per destination, even if
                // several of its expert routes go to that rank.
                const int32_t owner = static_cast<int32_t>(expert) / local_experts;
                const uint64_t bit = uint64_t{1} << owner;
                if ((seen & bit) == 0) {
                    const int32_t bucket = owner * recv_splits + token / recv_band;
                    per_rank.SetValue(bucket, per_rank.GetValue(bucket) + 1);
                    seen |= bit;
                }
            }
            if (++slot == topk) {
                seen = 0;
                slot = 0;
                ++token;
            }
        }
        sync<HardEvent::S_MTE2>();
    }
    // SGL's exclusive prefix: publish each partition's counts into all
    // subsequent rows. No core can add until every destination is cleared.
    SyncAll<true>();
    sync<HardEvent::S_MTE3>();
    SetAtomicAdd<int32_t>();
    for (int32_t next = block + 1; next <= blocks; ++next)
        store(histogram[next * expert_stride], counts, expert_stride);
    store(histogram[(blocks + 1) * expert_stride], per_rank, rank_stride);
    SetAtomicNone();
    PipeBarrier<PIPE_MTE3>();
}

#elif DEEP_EP_A3_LAYOUT_STAGE == 2
// Every rank sees the same HCCL count matrix and derives the same capacity and padding decisions.
// The host reads the expert geometry and the unique token prefixes in one header.
extern "C" __global__ __aicore__ void a3_dispatch_geometry_impl(
        __gm__ int32_t* gathered_addr, __gm__ int64_t* geometry_addr, __gm__ int64_t* header_addr,
        int32_t ranks, int32_t rank, int32_t num_experts, int32_t expert_stride,
        int32_t alignment, int32_t rows_per_put, int32_t recv_splits, int32_t send_rounds) {
    using namespace AscendC;
    using namespace dispatch_layout;
    const int32_t local_experts = num_experts / ranks;
    const int32_t count_stride = expert_stride + aligned(ranks * recv_splits, 8);
    const int32_t count_start = 6;
    constexpr int32_t kRounds = 4;
    const bool split_rounds = send_rounds != 0;
    const int32_t experts_per_round = split_rounds ? local_experts / send_rounds : local_experts;
    const int32_t rounds_start = count_start + 2 * local_experts;
    const int32_t prefix_start = rounds_start + 2 * send_rounds;
    const int32_t header_size = prefix_start + ranks * recv_splits;
    GlobalTensor<int32_t> gathered;
    GlobalTensor<int64_t> geometry, header;
    gathered.SetGlobalBuffer(gathered_addr);
    geometry.SetGlobalBuffer(geometry_addr);
    header.SetGlobalBuffer(header_addr);
    TPipe pipe;
    TBuf<> count_buf, geometry_buf, header_buf;
    pipe.InitBuffer(count_buf, ranks * count_stride * sizeof(int32_t));
    pipe.InitBuffer(geometry_buf, Geometry::kFields * expert_stride * sizeof(int64_t));
    pipe.InitBuffer(header_buf, aligned(header_size, 4) * sizeof(int64_t));
    auto counts = count_buf.Get<int32_t>();
    auto fields = geometry_buf.Get<int64_t>();
    auto stats = header_buf.Get<int64_t>();
    load(counts, gathered, ranks * count_stride);
    sync<HardEvent::MTE2_S>();

    int64_t round_next[kRounds] = {};
    int64_t round_payload_end[kRounds] = {};
    if (split_rounds) {
        for (int32_t dest = 0; dest < ranks; ++dest) {
            for (int32_t local = 0; local < local_experts; ++local) {
                const int64_t own = counts.GetValue(rank * count_stride + dest * local_experts + local);
                round_next[local / experts_per_round] += (own + rows_per_put - 1) / rows_per_put;
            }
        }
        int64_t offset = 0;
        for (int32_t round = 0; round < send_rounds; ++round) {
            const auto n = round_next[round];
            round_next[round] = offset;
            offset += n;
        }
    }
    int64_t required = 0, expanded = 0, received = 0, send_rows = 0, plan_rows = 0;
    bool group_has_padding = false;
    for (int32_t dest = 0; dest < ranks; ++dest) {
        int64_t expert_start = 0;
        for (int32_t local = 0; local < local_experts; ++local) {
            const int32_t expert = dest * local_experts + local;
            int64_t total = 0, preceding = 0;
            for (int32_t source = 0; source < ranks; ++source) {
                const int32_t count = counts.GetValue(source * count_stride + expert);
                total += count;
                if (source < rank)
                    preceding += count;
            }
            const int32_t own = counts.GetValue(rank * count_stride + expert);
            fields.SetValue(Geometry::kDestination * expert_stride + expert, expert_start + preceding);
            fields.SetValue(Geometry::kSendStart * expert_stride + expert, send_rows);
            const auto plan_count = (static_cast<int64_t>(own) + rows_per_put - 1) / rows_per_put;
            const auto round = split_rounds ? local / experts_per_round : 0;
            fields.SetValue(Geometry::kPlanStart * expert_stride + expert,
                            split_rounds ? round_next[round] : plan_rows);
            if (split_rounds)
                round_next[round] += plan_count;
            fields.SetValue(Geometry::kLocalCount * expert_stride + expert, own);
            send_rows += own;
            plan_rows += plan_count;
            if (dest == rank) {
                stats.SetValue(count_start + local, total);
                stats.SetValue(count_start + local_experts + local, expert_start + total);
                received += total;
            }
            const auto padded_total = aligned(total, alignment);
            group_has_padding |= padded_total != total;
            expert_start += padded_total;
            if (split_rounds && dest == rank && (local + 1) % experts_per_round == 0)
                round_payload_end[round] = expert_start;
        }
        if (dest == rank)
            expanded = expert_start;
        if (expert_start > required)
            required = expert_start;
    }
    stats.SetValue(0, required);
    stats.SetValue(1, expanded);
    stats.SetValue(2, received);
    stats.SetValue(3, send_rows);
    stats.SetValue(4, plan_rows);
    stats.SetValue(5, group_has_padding);
    for (int32_t round = 0; round < send_rounds; ++round) {
        stats.SetValue(rounds_start + round, round_next[round]);
        stats.SetValue(rounds_start + send_rounds + round, round_payload_end[round]);
    }
    int64_t tokens = 0;
    for (int32_t source = 0; source < ranks; ++source) {
        for (int32_t band = 0; band < recv_splits; ++band) {
            tokens += counts.GetValue(source * count_stride + expert_stride + rank * recv_splits + band);
            stats.SetValue(prefix_start + source * recv_splits + band, tokens);
        }
    }
    sync<HardEvent::S_MTE3>();
    for (int32_t field = 0; field < Geometry::kFields; ++field)
        store(geometry[field * expert_stride], fields[field * expert_stride], num_experts);
    store(header, stats, header_size);
    PipeBarrier<PIPE_MTE3>();
}

#elif DEEP_EP_A3_LAYOUT_STAGE == 3
extern "C" __global__ __aicore__ void a3_dispatch_plan_impl(
        __gm__ int64_t* route_addr, __gm__ int32_t* histogram_addr, __gm__ int64_t* geometry_addr,
        __gm__ int64_t* plan_addr, __gm__ int64_t* indices_addr, __gm__ int32_t* slots_addr,
        int32_t num_tokens, int32_t topk, int32_t num_experts, int32_t expert_stride,
        int32_t tokens_per_block, int32_t rank, int32_t local_experts, int32_t rows_per_put,
        int64_t row_bytes, int64_t records_off) {
    using namespace AscendC;
    using namespace dispatch_layout;
    const auto block = static_cast<int32_t>(GetBlockIdx());
    const int32_t first_token = block * tokens_per_block;
    const int32_t last_token = smaller(num_tokens, first_token + tokens_per_block);

    GlobalTensor<int64_t> routes, geometry, plan, indices;
    GlobalTensor<int32_t> histogram, slots;
    routes.SetGlobalBuffer(route_addr);
    histogram.SetGlobalBuffer(histogram_addr);
    geometry.SetGlobalBuffer(geometry_addr);
    plan.SetGlobalBuffer(plan_addr);
    indices.SetGlobalBuffer(indices_addr);
    slots.SetGlobalBuffer(slots_addr);

    TPipe pipe;
    TBuf<> route_buf, prefix_buf, geometry_buf, slots_buf, position_buf, key_buf, plan_buf;
    pipe.InitBuffer(route_buf, kRoutesPerTile * sizeof(int64_t));
    pipe.InitBuffer(prefix_buf, expert_stride * sizeof(int32_t));
    pipe.InitBuffer(geometry_buf, Geometry::kFields * expert_stride * sizeof(int64_t));
    pipe.InitBuffer(slots_buf, kRoutesPerTile * sizeof(int32_t));
    pipe.InitBuffer(position_buf, kRoutesPerTile * sizeof(int32_t));
    constexpr int32_t key_stride = 32 / sizeof(int64_t);
    pipe.InitBuffer(key_buf, kRoutesPerTile * 32);
    pipe.InitBuffer(plan_buf, kPlanEntriesPerTile * kPlanWords * sizeof(int64_t));
    auto ids = route_buf.Get<int64_t>();
    auto prefix = prefix_buf.Get<int32_t>();
    auto fields = geometry_buf.Get<int64_t>();
    auto remote = slots_buf.Get<int32_t>();
    auto send_positions = position_buf.Get<int32_t>();
    auto packed_keys = key_buf.Get<int64_t>();
    auto entries = plan_buf.Get<int64_t>();
    load(fields, geometry, Geometry::kFields * expert_stride);
    if (first_token < last_token)
        load(prefix, histogram[block * expert_stride], expert_stride);
    sync<HardEvent::MTE2_S>();

    int32_t token = -1;
    uint64_t seen = 0;
    for (int32_t first = first_token * topk; first < last_token * topk; first += kRoutesPerTile) {
        const int32_t n = smaller(kRoutesPerTile, last_token * topk - first);
        load(ids, routes[first], n);
        sync<HardEvent::MTE2_S>();
        for (int32_t i = 0; i < n; ++i) {
            const int32_t key = first + i;
            if (key / topk != token) {
                seen = 0;
                token = key / topk;
            }
            remote.SetValue(i, -1);
            const int64_t expert = ids.GetValue(i);
            if (expert < 0 || expert >= num_experts) {
                send_positions.SetValue(i, -1);
                continue;
            }
            const int32_t pos = prefix.GetValue(expert);
            prefix.SetValue(expert, pos + 1);
            const int32_t dest = expert / local_experts;
            const int64_t dst = fields.GetValue(Geometry::kDestination * expert_stride + expert) + pos;
            const uint64_t bit = uint64_t{1} << dest;
            if (dest != rank && (seen & bit) == 0)
                remote.SetValue(i, static_cast<int32_t>(dst));
            seen |= bit;

            send_positions.SetValue(i, fields.GetValue(Geometry::kSendStart * expert_stride + expert) + pos);
            packed_keys.SetValue(i * key_stride, key);
        }
        sync<HardEvent::S_MTE3>();
        store(slots[first], remote, n);
        // Every key owns a distinct UB staging line for this tile. Publish its
        // exact destination without draining MTE after each individual key.
        for (int32_t i = 0; i < n; ++i) {
            const int32_t pos = send_positions.GetValue(i);
            if (pos >= 0)
                store(indices[pos], packed_keys[i * key_stride], 1);
        }
        sync<HardEvent::MTE3_S>();
        sync<HardEvent::S_MTE2>();
    }

    // Experts within each round have contiguous plan positions. Flush the
    // current tile before crossing into another round's plan range.
    const auto blocks = static_cast<int32_t>(GetBlockNum());
    const int32_t experts_per_block = (num_experts + blocks - 1) / blocks;
    const int32_t first_expert = block * experts_per_block;
    const int32_t end_expert = smaller(num_experts, first_expert + experts_per_block);
    if (first_expert >= end_expert)
        return;
    int64_t plan_start = fields.GetValue(Geometry::kPlanStart * expert_stride + first_expert);
    constexpr int64_t record_bytes = 3 * sizeof(int32_t);
    int32_t buffered = 0;
    for (int32_t expert = first_expert; expert < end_expert; ++expert) {
        const int32_t count = fields.GetValue(Geometry::kLocalCount * expert_stride + expert);
        const int64_t entry = fields.GetValue(Geometry::kPlanStart * expert_stride + expert);
        if (plan_start + buffered != entry) {
            if (buffered) {
                sync<HardEvent::S_MTE3>();
                store(plan[plan_start * kPlanWords], entries, buffered * kPlanWords);
                sync<HardEvent::MTE3_S>();
                buffered = 0;
            }
            plan_start = entry;
        }
        const int64_t src = fields.GetValue(Geometry::kSendStart * expert_stride + expert);
        const int64_t dst = fields.GetValue(Geometry::kDestination * expert_stride + expert);
        for (int32_t pos = 0; pos < count; pos += rows_per_put) {
            const int64_t rows = smaller(count - pos, rows_per_put);
            const int32_t offset = buffered * kPlanWords;
            entries.SetValue(offset, (dst + pos) * row_bytes);
            entries.SetValue(offset + 1, (src + pos) * row_bytes);
            entries.SetValue(offset + 2, records_off + (dst + pos) * record_bytes);
            entries.SetValue(offset + 3, (src + pos) * record_bytes);
            entries.SetValue(offset + 4, rows * row_bytes);
            entries.SetValue(offset + 5, static_cast<int64_t>(expert / local_experts) | ((rows * record_bytes) << 32));
            if (++buffered == kPlanEntriesPerTile) {
                sync<HardEvent::S_MTE3>();
                store(plan[plan_start * kPlanWords], entries, buffered * kPlanWords);
                sync<HardEvent::MTE3_S>();
                plan_start += buffered;
                buffered = 0;
            }
        }
    }
    if (buffered) {
        sync<HardEvent::S_MTE3>();
        store(plan[plan_start * kPlanWords], entries, buffered * kPlanWords);
        PipeBarrier<PIPE_MTE3>();
    }
}
#elif DEEP_EP_A3_LAYOUT_STAGE == 4
__aicore__ inline void copy_receive_payload(
        __gm__ uint8_t* payload_addr, __gm__ uint8_t* output_addr, int64_t begin, int64_t end) {
    using namespace AscendC;
    using namespace dispatch_layout;
    constexpr int32_t kTileBytes = 64 * 1024;
    if (begin >= end)
        return;
    GlobalTensor<uint8_t> payload, output;
    payload.SetGlobalBuffer(payload_addr);
    output.SetGlobalBuffer(output_addr);
    TPipe pipe;
    // SGL's receive loop queues the next GM read before retiring the
    // current GM write. Each in-flight copy owns its UB buffer.
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> queue;
    pipe.InitBuffer(queue, 2, kTileBytes);
    auto first = queue.AllocTensor<uint8_t>();
    const int32_t first_size = end - begin < kTileBytes ? static_cast<int32_t>(end - begin) : kTileBytes;
    load(first, payload[begin], first_size);
    queue.EnQue(first);
    for (int64_t offset = begin; offset < end; offset += kTileBytes) {
        const int64_t next = offset + kTileBytes;
        if (next < end) {
            const int32_t next_size = end - next < kTileBytes ? static_cast<int32_t>(end - next) : kTileBytes;
            auto pending = queue.AllocTensor<uint8_t>();
            load(pending, payload[next], next_size);
            queue.EnQue(pending);
        }
        const int32_t n = end - offset < kTileBytes ? static_cast<int32_t>(end - offset) : kTileBytes;
        auto tile = queue.DeQue<uint8_t>();
        store(output[offset], tile, n);
        queue.FreeTensor(tile);
    }
}

__aicore__ inline void receive_metadata_section(
        __gm__ int32_t* records_addr, __gm__ int32_t* gathered_addr,
        __gm__ int64_t* metadata_addr, __gm__ int32_t* stats_addr, __gm__ const int32_t* token_ends_addr,
        int32_t ranks, int32_t rank, int32_t local_experts, int32_t alignment,
        int32_t capacity, int32_t topk, int32_t gathered_stride, int32_t recv_splits, int32_t section) {
    using namespace AscendC;
    using namespace dispatch_layout;
    constexpr int32_t kTileRows = 32;
    const auto count_stride = static_cast<int32_t>(aligned(local_experts, 8));
    const int32_t source = section / recv_splits;
    const int32_t band_size = (capacity + recv_splits - 1) / recv_splits;
    const int32_t band_offset = (section % recv_splits) * band_size;
    const int32_t band_tokens = smaller(band_size, capacity - band_offset);
    const auto slot_size = static_cast<int32_t>(aligned(band_size * topk, 8));
    const int32_t width = topk + 2;
    const int32_t token_base = source * capacity + band_offset;
    const int32_t output_start = section == 0 ? 0 : token_ends_addr[section - 1];
    const int32_t output_count = token_ends_addr[section] - output_start;
    GlobalTensor<int32_t> records, gathered, stats;
    GlobalTensor<int64_t> metadata;
    records.SetGlobalBuffer(records_addr);
    gathered.SetGlobalBuffer(gathered_addr);
    stats.SetGlobalBuffer(stats_addr);
    metadata.SetGlobalBuffer(metadata_addr);
    TPipe pipe;
    TBuf<> count_buf, slot_buf, recv_buf, out_buf, stat_buf;
    pipe.InitBuffer(count_buf, ranks * count_stride * sizeof(int32_t));
    pipe.InitBuffer(slot_buf, slot_size * sizeof(int32_t));
    pipe.InitBuffer(recv_buf, kTileRows * 3 * sizeof(int32_t));
    pipe.InitBuffer(out_buf, kTileRows * width * sizeof(int64_t));
    pipe.InitBuffer(stat_buf, 32);
    auto counts = count_buf.Get<int32_t>();
    auto slots = slot_buf.Get<int32_t>();
    auto recv = recv_buf.Get<int32_t>();
    auto out = out_buf.Get<int64_t>();
    auto summary = stat_buf.Get<int32_t>();
    Duplicate(slots, static_cast<int32_t>(-1), slot_size);
    for (int32_t peer = 0; peer < ranks; ++peer)
        load(counts[peer * count_stride], gathered[peer * gathered_stride + rank * local_experts], local_experts);
    sync<HardEvent::V_S>();
    sync<HardEvent::MTE2_S>();

    int32_t expert_start = 0;
    int32_t valid = 0;
    for (int32_t expert = 0; expert < local_experts; ++expert) {
        int32_t total = 0, preceding = 0;
        for (int32_t peer = 0; peer < ranks; ++peer) {
            const int32_t count = counts.GetValue(peer * count_stride + expert);
            total += count;
            if (peer < source)
                preceding += count;
        }
        const int32_t first = expert_start + preceding;
        const int32_t end = first + counts.GetValue(source * count_stride + expert);
        for (int32_t start = first; start < end; start += kTileRows) {
            const int32_t n = smaller(kTileRows, end - start);
            load(recv, records[static_cast<int64_t>(start) * 3], n * 3);
            sync<HardEvent::MTE2_S>();
            for (int32_t i = 0; i < n; ++i) {
                const int64_t token = static_cast<int64_t>(recv.GetValue(i * 3)) - token_base;
                const int32_t k = recv.GetValue(i * 3 + 1);
                if (token >= 0 && token < band_tokens && k >= 0 && k < topk) {
                    const int32_t key = token * topk + k;
                    if (slots.GetValue(key) < 0) {
                        slots.SetValue(key, start + i);
                        ++valid;
                    }
                }
            }
            sync<HardEvent::S_MTE2>();
        }
        expert_start += aligned(total, alignment);
    }

    int32_t tokens = 0, buffered = 0;
    bool overflow = false;
    for (int32_t token = 0; token < band_tokens; ++token) {
        int32_t master = -1;
        for (int32_t k = 0; k < topk; ++k) {
            const int32_t row = slots.GetValue(token * topk + k);
            out.SetValue(buffered * width + k, row);
            if (row >= 0)
                master = k;
        }
        if (master < 0)
            continue;
        if (tokens + buffered == output_count) {
            overflow = true;
            break;
        }
        out.SetValue(buffered * width + topk, token_base + token);
        out.SetValue(buffered * width + topk + 1, master);
        if (++buffered == kTileRows) {
            sync<HardEvent::S_MTE3>();
            store(metadata[(static_cast<int64_t>(output_start) + tokens) * width], out, buffered * width);
            sync<HardEvent::MTE3_S>();
            tokens += buffered;
            buffered = 0;
        }
    }
    summary.SetValue(0, valid);
    summary.SetValue(1, !overflow && tokens + buffered == output_count ? 1 : 0);
    sync<HardEvent::S_MTE3>();
    if (buffered)
        store(metadata[(static_cast<int64_t>(output_start) + tokens) * width], out, buffered * width);
    store(stats[section * 2], summary, 2);
    PipeBarrier<PIPE_MTE3>();
}

extern "C" __global__ __aicore__ void a3_receive_metadata_impl(
        __gm__ int32_t* records_addr, __gm__ int32_t* gathered_addr,
        __gm__ int64_t* metadata_addr, __gm__ int32_t* stats_addr, __gm__ const int32_t* token_ends_addr,
        __gm__ uint8_t* payload_addr, __gm__ uint8_t* output_addr, int64_t payload_bytes,
        int32_t ranks, int32_t rank, int32_t local_experts, int32_t alignment,
        int32_t capacity, int32_t topk, int32_t gathered_stride, int32_t recv_splits) {
    using namespace AscendC;
    using namespace dispatch_layout;
    const auto section = static_cast<int32_t>(GetBlockIdx());
    const int32_t metadata_blocks = ranks * recv_splits;
    const int32_t copy_blocks = GetBlockNum() - metadata_blocks;
    // Copy the first two thirds while the other AIVs build the slot tables.
    // For large outputs, those AIVs then copy the remaining tiles.
    constexpr int64_t kSharedCopyMinBytes = 512 * 1024 * 1024;
    const bool share_copy = copy_blocks == metadata_blocks && payload_bytes >= kSharedCopyMinBytes;
    const int64_t copy_end = share_copy ? aligned((payload_bytes * 2 + 2) / 3, 32) : payload_bytes;
    if (section >= metadata_blocks) {
        const int64_t block_bytes = aligned((copy_end + copy_blocks - 1) / copy_blocks, 32);
        const int64_t begin = (section - metadata_blocks) * block_bytes;
        copy_receive_payload(payload_addr, output_addr, begin, smaller(begin + block_bytes, copy_end));
        return;
    }
    receive_metadata_section(records_addr, gathered_addr, metadata_addr, stats_addr, token_ends_addr,
                             ranks, rank, local_experts, alignment, capacity, topk, gathered_stride,
                             recv_splits, section);
    if (copy_end < payload_bytes) {
        // copy_receive_payload starts its own TPipe at the same UB base.
        // Complete the metadata stores before MTE2 reuses that storage.
        sync<HardEvent::MTE3_MTE2>();
        const int64_t block_bytes = aligned((payload_bytes - copy_end + metadata_blocks - 1) / metadata_blocks, 32);
        const int64_t begin = copy_end + section * block_bytes;
        copy_receive_payload(payload_addr, output_addr, begin, smaller(begin + block_bytes, payload_bytes));
    }
}
#endif

}  // namespace deep_ep::a3
