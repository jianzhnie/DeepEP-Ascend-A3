#pragma once

// Fused Ascend910_9392 (A3) combine epilogue.
//
// The torch epilogue this replaces (`EPBufferA3._grouped_reduce` followed by
// `_ordered_accumulate`) walks the whole [num_tokens, topk, hidden] y buffer eight
// times in fp32 and permutes it twice, which measured 10.4 ms of a 16.6 ms combine on
// the benchmark shape - three times the 3.8 ms the actual transfer costs. Every row is
// independent and topk is small, so the whole thing is one pass over y here:
//
//   for each token row:
//     phase 1 (grouped run sums, in place in UB):
//       for p in 0..topk-1:  i = perm[p]
//           acc += (float) row[i]
//           if run_end[p]: row[i] = (bf16) acc; acc = 0     // last slot of its group
//           else:          row[i] = 0
//     phase 2 (ordered accumulation):
//       res = bias (or 0); for k in 0..topk-1: res += (float) row[k]
//       out = (bf16) res
//
// `perm` / `run_end` are the per-token stable ordering of the top-k slots by owning
// rank and its run boundaries; the host derives them from `topk_idx` (route-only, so
// they are cached alongside the rest of the routing).
//
// The fp32 accumulation order is exactly the reference's - run members in sorted k
// order, then the run sums in original k order - so the result stays bit-identical to
// `deep_ep.utils.refs`, which the tests compare with `torch.equal`. The only rounding
// is the bf16 store at each run end and of the final sum, both round-to-nearest-even
// (`asc_float2bfloat16_rn_sync`), matching `Tensor.to(torch.bfloat16)`.

#include <kernel_operator.h>
#include <c_api/vector_compute/vector_compute.h>
#include <c_api/vector_datamove/vector_datamove.h>

namespace deep_ep::a3 {

static constexpr int32_t kEpilogueMaxTopk = 16;

// Pure vector kernel: `__vector__` (not `__aicore__`) is what selects an AIV block for a
// kernel that runs no datamove-only schedule on the cube side; launching an `__aicore__`
// kernel with vector compute in it faults with "VEC instruction read/write UB out of
// bounds" on this part.
extern "C" __global__ __vector__ void a3_epilogue_impl(
        __gm__ uint8_t* y,
        __gm__ const int32_t* perm,
        __gm__ const int32_t* run_end,
        // Not `const`: the asc_copy_* overloads only exist for non-const GM pointers.
        __gm__ uint8_t* bias,
        __gm__ uint8_t* out,
        const int32_t num_tokens,
        const int32_t topk,
        const int32_t hidden,
        const int32_t has_bias) {
    const auto core = static_cast<int32_t>(get_block_idx());
    const auto num_cores = static_cast<int32_t>(get_block_num());
    const auto row_bytes = static_cast<uint32_t>(topk * hidden * 2);
    const auto slice_bytes = static_cast<uint32_t>(hidden * 2);
    const auto out_bytes = static_cast<uint32_t>(hidden * 2);

    // One vector op covers `kChunk` elements; the row buffer holds the whole
    // [topk, hidden] row, while the fp32 scratch only ever holds one chunk.
    constexpr int32_t kChunk = 2048;
    // UB layout: the whole [topk, hidden] row of this token, then the three chunk-sized
    // fp32 blocks (running sum, ordered result, cast staging).
    __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(32);
    __ubuf__ bfloat16_t* row = reinterpret_cast<__ubuf__ bfloat16_t*>(ub);
    __ubuf__ float* stage = reinterpret_cast<__ubuf__ float*>(ub + row_bytes);
    __ubuf__ float* acc = stage + kChunk;
    __ubuf__ float* res = acc + kChunk;
    const bool local_bias = has_bias != 0;

    const int32_t tokens_per_core = (num_tokens + num_cores - 1) / num_cores;
    const int32_t begin = core * tokens_per_core;
    int32_t end = begin + tokens_per_core;
    if (end > num_tokens) {
        end = num_tokens;
    }

    for (int32_t token = begin; token < end; ++token) {
        __gm__ uint8_t* token_row = y + static_cast<int64_t>(token) * row_bytes;
        asc_copy_gm2ub_align_sync(ub, token_row, row_bytes);

        for (int32_t off = 0; off < hidden; off += kChunk) {
            const uint32_t count = static_cast<uint32_t>((hidden - off < kChunk) ? (hidden - off) : kChunk);
            // Phase 1: grouped run sums, written back into the row in place. Each slot is
            // read exactly once (perm is a permutation), so overwriting is safe.
            asc_duplicate_sync(acc, 0.0f, count);
            for (int32_t p = 0; p < topk; ++p) {
                const int32_t slot = perm[token * topk + p];
                __ubuf__ bfloat16_t* slot_row = row + static_cast<int64_t>(slot) * hidden + off;
                asc_bfloat162float_sync(stage, slot_row, count);
                asc_add_sync(acc, acc, stage, count);
                if (run_end[token * topk + p] != 0) {
                    asc_float2bfloat16_rn_sync(slot_row, acc, count);
                    asc_duplicate_sync(acc, 0.0f, count);
                } else {
                    asc_duplicate_sync(slot_row, static_cast<bfloat16_t>(0.0f), count);
                }
            }

            // Phase 2: the run sums in original k order, starting from the bias.
            if (local_bias) {
                asc_copy_gm2ub_align_sync(reinterpret_cast<__ubuf__ uint8_t*>(res),
                                          bias + (static_cast<int64_t>(token) * hidden + off) * 4,
                                          count * 4);
            } else {
                asc_duplicate_sync(res, 0.0f, count);
            }
            for (int32_t k = 0; k < topk; ++k) {
                asc_bfloat162float_sync(stage, row + static_cast<int64_t>(k) * hidden + off, count);
                asc_add_sync(res, res, stage, count);
            }
            asc_float2bfloat16_rn_sync(reinterpret_cast<__ubuf__ bfloat16_t*>(stage),
                                       res, count);
            asc_copy_ub2gm_align_sync(out + (static_cast<int64_t>(token) * hidden + off) * 2,
                                      reinterpret_cast<__ubuf__ uint8_t*>(stage), count * 2);
        }
    }
}

}  // namespace deep_ep::a3
