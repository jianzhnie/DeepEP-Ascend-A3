#pragma once

#include <cstdint>
#include <format>
#include <deep_ep/common/exception.hpp>

#include "../../runtime/jit.hpp"

namespace deep_ep::a3 {

template <int stage>
inline const auto& dispatch_layout_kernel(const char* name) {
    static const auto kernel = jit->compile(name, std::format(R"(
#define DEEP_EP_A3_LAYOUT_STAGE {}
#include <deep_ep/impls/a3/dispatch_layout.hpp>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::a3::{}_impl);
}}
)", stage, name));
    return kernel;
}

inline void launch_route_histogram(uintptr_t routes, uintptr_t histogram, int num_tokens, int topk,
                                   int num_experts, int expert_stride, int ranks, int tokens_per_block, int blocks, int recv_splits, int recv_band) {
    jit->launch(dispatch_layout_kernel<1>("a3_route_histogram"), {.num_blocks = blocks},
                reinterpret_cast<void*>(routes), reinterpret_cast<void*>(histogram),
                num_tokens, topk, num_experts, expert_stride, ranks, tokens_per_block, recv_splits, recv_band);
}

inline void launch_dispatch_geometry(uintptr_t gathered, uintptr_t geometry, uintptr_t header,
                                     int ranks, int rank, int num_experts, int expert_stride,
                                     int alignment, int rows_per_put, int recv_splits, int send_rounds) {
    EP_HOST_ASSERT(ranks > 0 && num_experts > 0 && num_experts % ranks == 0);
    EP_HOST_ASSERT(send_rounds == 0 || (send_rounds == 4 && num_experts % (ranks * send_rounds) == 0));
    const int64_t bands = int64_t{ranks} * recv_splits;
    const int64_t count_stride = expert_stride + (bands + 7) / 8 * 8;
    const int64_t header_words = 6 + 2 * (num_experts / ranks) + 2 * send_rounds + bands;
    const int64_t ub_bytes = ranks * count_stride * 4 + 4LL * expert_stride * 8 + (header_words + 3) / 4 * 32;
    EP_HOST_ASSERT(ub_bytes <= runtime->get_num_ubuf_bytes_per_vec_core());
    jit->launch(dispatch_layout_kernel<2>("a3_dispatch_geometry"), {.num_blocks = 1},
                reinterpret_cast<void*>(gathered), reinterpret_cast<void*>(geometry),
                reinterpret_cast<void*>(header), ranks, rank, num_experts, expert_stride,
                alignment, rows_per_put, recv_splits, send_rounds);
}

inline void launch_dispatch_plan(uintptr_t routes, uintptr_t histogram, uintptr_t geometry,
                                 uintptr_t plan, uintptr_t indices, uintptr_t slots, int num_tokens,
                                 int topk, int num_experts, int expert_stride, int tokens_per_block,
                                 int blocks, int rank, int local_experts, int rows_per_put,
                                 int64_t row_bytes, int64_t records_off) {
    jit->launch(dispatch_layout_kernel<3>("a3_dispatch_plan"), {.num_blocks = blocks},
                reinterpret_cast<void*>(routes), reinterpret_cast<void*>(histogram),
                reinterpret_cast<void*>(geometry), reinterpret_cast<void*>(plan),
                reinterpret_cast<void*>(indices), reinterpret_cast<void*>(slots), num_tokens, topk,
                num_experts, expert_stride, tokens_per_block, rank, local_experts, rows_per_put,
                row_bytes, records_off);
}

inline void launch_receive_metadata(uintptr_t records, uintptr_t gathered, uintptr_t metadata,
                                    uintptr_t stats, uintptr_t token_ends, uintptr_t payload, uintptr_t output,
                                    int64_t payload_bytes, int ranks, int rank, int local_experts,
                                    int alignment, int capacity, int topk, int gathered_stride, int blocks, int recv_splits) {
    EP_HOST_ASSERT(ranks > 0 && recv_splits > 0 && blocks >= ranks * recv_splits);
    EP_HOST_ASSERT(capacity > 0 && topk > 0 && local_experts > 0);
    EP_HOST_ASSERT(payload_bytes == 0 || (payload && output && blocks > ranks * recv_splits));
    // The slot table and per-peer counts are independently aligned to 32 B.
    // The metadata AIV reuses UB for copying only after draining its writes.
    const int64_t band = (int64_t{capacity} + recv_splits - 1) / recv_splits;
    const int64_t table_bytes = ((band * topk + 7) / 8 + int64_t{ranks} * ((local_experts + 7) / 8)) * 32;
    const int64_t tile_bytes = 32 * (3 * 4 + (int64_t{topk} + 2) * 8) + 32;
    const int64_t ub_bytes = runtime->get_num_ubuf_bytes_per_vec_core();
    EP_HOST_ASSERT(table_bytes + tile_bytes <= ub_bytes);
    EP_HOST_ASSERT(payload_bytes == 0 || 2 * 64 * 1024 <= ub_bytes);
    jit->launch(dispatch_layout_kernel<4>("a3_receive_metadata"), {.num_blocks = blocks},
                reinterpret_cast<void*>(records), reinterpret_cast<void*>(gathered),
                reinterpret_cast<void*>(metadata), reinterpret_cast<void*>(stats), reinterpret_cast<void*>(token_ends),
                reinterpret_cast<void*>(payload), reinterpret_cast<void*>(output), payload_bytes,
                ranks, rank, local_experts, alignment, capacity, topk, gathered_stride, recv_splits);
}

}  // namespace deep_ep::a3
