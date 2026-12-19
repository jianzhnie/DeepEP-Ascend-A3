#pragma once

// Fused Ascend910_9392 (A3) data-plane kernel.
//
// Each core walks its slice of the transfer plan and issues, per entry:
//   * one SHMEM MTE put of payload rows from local GM into the destination PE's
//     symmetric buffer, so the row lands directly in its final expanded slot;
//   * an optional MTE put of routing records (dispatch) or FP32 weights (combine).
//
// Both writes use the MTE path on purpose: the per-word `aclshmemx_signal_op` and
// local scalar GM stores this kernel used earlier dropped entries intermittently on
// this A3 + cann-shmem build, while MTE payload writes were reliable in every run.
//
// Entries whose destination is this rank are serviced with plain local copies
// (GM -> UB -> GM) because loopback RMA does not deliver on this part.

#include <kernel_operator.h>
#include <c_api/vector_datamove/vector_datamove.h>

// shmem chooses AscendC::SyncAll for its intra-device core sync while
// __CCE_AICORE_ENABLE_MIX__ is defined; that instruction needs an FFTS sync base
// which this build never sets, so it faults on A2/A3 (507015). Undefining the
// macro for the shmem headers selects the portable GM-flag core sync instead.
// Same fix MoonEP carries in ascend_moonep/kernels/shmem_barrier.h.
#pragma push_macro("__CCE_AICORE_ENABLE_MIX__")
#undef __CCE_AICORE_ENABLE_MIX__

// Angle brackets on purpose: DeepJIT's include parser rejects quoted includes, and
// keeping shmem out of the tracked include prefixes means its own (quoted)
// internals are not parsed or hashed.
#include <shmem.h>

#pragma pop_macro("__CCE_AICORE_ENABLE_MIX__")

namespace deep_ep::a3 {

// Offsets are relative to sym_base, x and meta_src. A negative destination
// offset disables a write. Each entry occupies six int64 values in the host tensor.
struct alignas(8) PlanEntry {
    int64_t dst_offset_bytes;
    int64_t src_offset_bytes;
    int64_t record_dst_offset;
    int64_t src_record_offset;
    int64_t payload_bytes;
    int32_t dst_rank;
    int32_t record_bytes;
};
static_assert(sizeof(PlanEntry) == 6 * sizeof(int64_t));

__global__ __aicore__ void a3_shmem_plan_impl(
        __gm__ uint8_t* x,
        __gm__ uint8_t* meta_src,
        __gm__ uint8_t* sym_base,
        __gm__ const PlanEntry* plan,
        __gm__ const int64_t* route_keys,
        const int32_t row_bytes,
        const int32_t topk,
        const int32_t global_token_start,
        int32_t num_entries,
        const uint64_t ffts_addr,
        __gm__ const int64_t* route_header,
        const int64_t max_expanded) {
    if (route_header != nullptr) {
        // Every rank skips early puts if any receiver needs a payload clear,
        // or if the group exceeds SHMEM capacity and must fall back to HCCL.
        const int64_t used = route_header[4];
        if (route_header[0] > max_expanded || route_header[5] != 0 || used <= 0 || used > num_entries)
            return;
        num_entries = static_cast<int32_t>(used);
    }
    // A2/A3 shmem device code needs the FFTS/sync base configured by the kernel
    // itself; the host passes the value from libshmem's `util_get_ffts_config()`.
    util_set_ffts_config(ffts_addr);
    const auto core = static_cast<int32_t>(AscendC::GetBlockIdx());
    const auto num_cores = static_cast<int32_t>(AscendC::GetBlockNum());
    const auto my_rank = aclshmem_my_pe();
    // Nonblocking puts own their UB sources until quiet(). Keep local
    // copies in separate slots, and drain before reusing remote staging.
#ifndef DEEP_EP_A3_LARGE_PUT
#define DEEP_EP_A3_LARGE_PUT 0
#endif
    static_assert(DEEP_EP_A3_LARGE_PUT == 0 || DEEP_EP_A3_LARGE_PUT == 1);
    constexpr int32_t kNumSlots = DEEP_EP_A3_LARGE_PUT ? 2 : 3;
    constexpr uint32_t kUbSlotBytes = (DEEP_EP_A3_LARGE_PUT ? 48 : 32) * 1024;
    constexpr uint32_t kUbRecordSlotBytes = 4 * 1024;
    static_assert(64 + (kNumSlots + 1) * (kUbSlotBytes + kUbRecordSlotBytes)
                  <= 180 * 1024, "A3 staging pool exceeds conservative UB budget");
    __ubuf__ uint8_t* ub_put_base = reinterpret_cast<__ubuf__ uint8_t*>(64);
    __ubuf__ uint8_t* ub_record_base = ub_put_base + kNumSlots * kUbSlotBytes;
    __ubuf__ uint8_t* ub_local = ub_record_base + kNumSlots * kUbRecordSlotBytes;
    __ubuf__ uint8_t* ub_record_local = ub_local + kUbSlotBytes;

    // Consecutive entries usually target the same peer.
    const int32_t block = (num_entries + num_cores - 1) / num_cores;
    const int32_t begin = core * block;
    const int32_t end = (begin + block < num_entries) ? (begin + block) : num_entries;
    int32_t pending = 0;
    for (int32_t i = begin; i < end; ++i) {
        const auto dst_rank = plan[i].dst_rank;
        const bool is_local = dst_rank == my_rank;
        const auto ub_slot = (i - begin) % kNumSlots;
        __ubuf__ uint8_t* ub_put = ub_put_base + ub_slot * kUbSlotBytes;
        __ubuf__ uint8_t* ub_record = ub_record_base + ub_slot * kUbRecordSlotBytes;
        const uint32_t sync_id = EVENT_ID0 + ub_slot;
        // Consecutive rows in one dispatch segment can share a transfer.
        const auto payload_bytes = plan[i].payload_bytes;
        const auto record_num_bytes = plan[i].record_bytes;
        constexpr int32_t kDispatchRecordWords = 3;
        constexpr int32_t kDispatchRecordBytes = kDispatchRecordWords * sizeof(int32_t);
        const auto first_route = plan[i].src_record_offset / kDispatchRecordBytes;
        if (plan[i].dst_offset_bytes >= 0 and payload_bytes > 0) {
            __ubuf__ uint8_t* ub_stage = is_local ? ub_local : ub_put;
            if (row_bytes == 0) {
                asc_copy_gm2ub_align_sync(ub_stage, x + plan[i].src_offset_bytes,
                                          static_cast<uint32_t>(payload_bytes));
            } else {
                for (int32_t offset = 0; offset < payload_bytes; offset += row_bytes) {
                    const auto token = route_keys[first_route + offset / row_bytes] / topk;
                    asc_copy_gm2ub_align_sync(ub_stage + offset, x + token * row_bytes, row_bytes);
                }
            }
            if (is_local) {
                asc_copy_ub2gm_align_sync(sym_base + plan[i].dst_offset_bytes, ub_stage,
                                          static_cast<uint32_t>(payload_bytes));
            } else {
                aclshmemx_mte_put_nbi(sym_base + plan[i].dst_offset_bytes, ub_stage,
                                      static_cast<uint32_t>(payload_bytes), dst_rank, sync_id);
            }
        }
        if (plan[i].record_dst_offset >= 0 and record_num_bytes > 0) {
            if (route_keys != nullptr) {
                // SGL CamMoeDispatchNormal::FillTriple builds metadata in the
                // send kernel. EPBuffer packs rank and token into a global ID
                // and carries the unmodified FP32 weight bits in the third word.
                auto* record_base = is_local ? ub_record_local : ub_record;
                auto* words = reinterpret_cast<__ubuf__ int32_t*>(record_base);
                const auto* weights = reinterpret_cast<__gm__ const int32_t*>(meta_src);
                for (int32_t row = 0; row < record_num_bytes / kDispatchRecordBytes; ++row) {
                    const auto key = route_keys[first_route + row];
                    words[row * kDispatchRecordWords] = global_token_start + key / topk;
                    words[row * kDispatchRecordWords + 1] = key % topk;
                    words[row * kDispatchRecordWords + 2] = weights != nullptr ? weights[key] : 0;
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID7);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID7);
                if (is_local) {
                    asc_copy_ub2gm_align_sync(sym_base + plan[i].record_dst_offset, record_base,
                                              static_cast<uint32_t>(record_num_bytes));
                } else {
                    aclshmemx_mte_put_nbi(sym_base + plan[i].record_dst_offset, record_base,
                                          static_cast<uint32_t>(record_num_bytes), dst_rank, sync_id);
                }
            } else if (is_local) {
                asc_copy_gm2ub_align_sync(ub_record_local, meta_src + plan[i].src_record_offset,
                                          static_cast<uint32_t>(record_num_bytes));
                asc_copy_ub2gm_align_sync(sym_base + plan[i].record_dst_offset, ub_record_local,
                                          static_cast<uint32_t>(record_num_bytes));
            } else {
                aclshmemx_mte_put_nbi(sym_base + plan[i].record_dst_offset,
                                      meta_src + plan[i].src_record_offset,
                                      ub_record, kUbRecordSlotBytes,
                                      static_cast<uint32_t>(record_num_bytes), dst_rank, sync_id);
            }
        }
        // Drain every `kNumSlots` entries: staged sources are reused only after this
        // point, so the pool can never be overwritten while a put is in flight.
        if (++pending >= kNumSlots) {
            aclshmem_quiet();
            pending = 0;
        }
    }

    aclshmem_quiet();
    // Local writes must reach DDR before the host reads the regions back.
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

}  // namespace deep_ep::a3
