#pragma once

// Fused Ascend910_9392 (A3) data-plane kernel.
//
// The host builds a transfer plan; each core walks its slice and issues, per entry:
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
        const int32_t num_entries,
        const uint64_t ffts_addr) {
    // A2/A3 shmem device code needs the FFTS/sync base configured by the kernel
    // itself; the host passes the value from libshmem's `util_get_ffts_config()`.
    util_set_ffts_config(ffts_addr);
    const auto core = static_cast<int32_t>(AscendC::GetBlockIdx());
    const auto num_cores = static_cast<int32_t>(AscendC::GetBlockNum());
    const auto my_rank = aclshmem_my_pe();
    // Remote puts are non-blocking, so the local (synchronous) copies must not share
    // their UB staging: reusing it would overwrite a row while its put is still in
    // flight, which showed up as a handful of corrupted rows per dispatch.
    // Non-blocking puts keep their source staged in UB until they complete, so a
    // single staging buffer per purpose is reused by the next iteration before the
    // previous put has drained: with many entries per core that corrupts the payload
    // and records (it looked like "half the rows are missing" at 8 ranks, while 2
    // ranks - 1-2 entries per core - were perfect). Ping-pong every buffer instead.
    // Staging pool sized so that a slot is reused only after the matching drain:
    // `kNumSlots` in-flight puts, then one `aclshmem_quiet()` (see the loop). A
    // single staging buffer per purpose cannot work - a non-blocking put owns its
    // UB source until it completes - and draining after every entry serializes the
    // whole pipeline (that was the 55 ms dispatch).
    // Opt-in wider chunks: fewer slots keep the staging pool within DAV-2201 UB.
    // The host planner reads the same -D flag from DEEP_EP_A3_BISHENG_FLAGS.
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

    // Contiguous block per core, not round-robin: the plan is ordered by destination
    // rank, so a block gives each core one (or two) peers to serve. Round-robin had
    // every core interleaving writes to all seven peers, which is where the 3x
    // slowdown under 8-rank concurrency came from (single-rank kernel: 12.5 ms,
    // concurrent: ~40 ms).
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
        // Rotate the pipeline sync id: reusing one id makes each put wait for the
        // previous one on that id, which serializes the transfers (measured: 55 ms
        // for a payload the link moves in ~4 ms).
        const uint32_t sync_id = EVENT_ID0 + (ub_slot % 4);
        // Consecutive rows in one dispatch segment can share a transfer.
        const auto payload_bytes = plan[i].payload_bytes;
        const auto record_num_bytes = plan[i].record_bytes;
        if (plan[i].dst_offset_bytes >= 0 and payload_bytes > 0) {
            // Stage into UB and put *from UB* - the form MoonEP's proven-fast kernel
            // uses (`DispatchIssueShmemUbPut`). The GM-sourced staged 7-arg form used
            // before is the slow path here (~10 GB/s even with 80 KB transfers).
            // Remote puts are non-blocking, so the local (synchronous) copy must not
            // reuse their staging - doing so clobbers a row while its put is in flight
            // (and faulted the device in the cached-dispatch path).
            __ubuf__ uint8_t* ub_stage = is_local ? ub_local : ub_put;
            asc_copy_gm2ub_align_sync(ub_stage, x + plan[i].src_offset_bytes,
                                      static_cast<uint32_t>(payload_bytes));
            if (is_local) {
                asc_copy_ub2gm_align_sync(sym_base + plan[i].dst_offset_bytes, ub_stage,
                                          static_cast<uint32_t>(payload_bytes));
            } else {
                aclshmemx_mte_put_nbi(sym_base + plan[i].dst_offset_bytes, ub_stage,
                                      static_cast<uint32_t>(payload_bytes), dst_rank, sync_id);
            }
        }
        if (plan[i].record_dst_offset >= 0 and record_num_bytes > 0) {
            if (is_local) {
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
