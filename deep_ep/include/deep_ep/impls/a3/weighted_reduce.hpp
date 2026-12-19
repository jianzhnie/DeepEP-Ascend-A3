#pragma once

#include <kernel_operator.h>

namespace deep_ep::a3 {

// Adapted from SGL CamMoeCombineNormal::ReadBufferAndWeightedSum
// (sgl-project/sgl-kernel-npu fb399e86, MIT, see sgl-dispatch-layout.LICENSE).
// The SHMEM post-barrier publishes all slots before this kernel reads them.
extern "C" __global__ __vector__ void a3_weighted_reduce_impl(
        __gm__ bfloat16_t* rows_addr, __gm__ uint8_t* routes_addr, __gm__ float* weights,
        __gm__ bfloat16_t* output_addr, int32_t num_tokens, int32_t topk, int32_t hidden,
        int32_t num_experts, int32_t routes_are_int64) {
    using namespace AscendC;
    const int32_t blocks = GetBlockNum();
    const int32_t block = GetBlockIdx();
    const int32_t tokens_per_block = (num_tokens + blocks - 1) / blocks;
    const int32_t start = block * tokens_per_block;
    const int32_t end = start + tokens_per_block < num_tokens ? start + tokens_per_block : num_tokens;
    if (start >= end)
        return;

    const int32_t row_elements = topk * hidden;
    GlobalTensor<bfloat16_t> rows, output;
    rows.SetGlobalBuffer(rows_addr);
    output.SetGlobalBuffer(output_addr);
    TPipe pipe;
    TBuf<> rows_buf, cast_buf, sum_buf, output_buf;
    pipe.InitBuffer(rows_buf, row_elements * sizeof(bfloat16_t));
    pipe.InitBuffer(cast_buf, hidden * sizeof(float));
    pipe.InitBuffer(sum_buf, hidden * sizeof(float));
    pipe.InitBuffer(output_buf, hidden * sizeof(bfloat16_t));
    auto token_rows = rows_buf.Get<bfloat16_t>();
    auto cast = cast_buf.Get<float>();
    auto sum = sum_buf.Get<float>();
    auto output_row = output_buf.Get<bfloat16_t>();

    for (int32_t token = start; token < end; ++token) {
        DataCopy(token_rows, rows[static_cast<int64_t>(token) * row_elements], row_elements);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Duplicate(sum, 0.0f, hidden);
        for (int32_t slot = 0; slot < topk; ++slot) {
            const int64_t key = static_cast<int64_t>(token) * topk + slot;
            const int64_t expert = routes_are_int64 ? reinterpret_cast<__gm__ int64_t*>(routes_addr)[key]
                                                   : reinterpret_cast<__gm__ int32_t*>(routes_addr)[key];
            if (expert < 0 || expert >= num_experts)
                continue;
            const float scale = weights[key];
            Cast(cast, token_rows[slot * hidden], RoundMode::CAST_NONE, hidden);
            PipeBarrier<PIPE_V>();
            Muls(cast, cast, scale, hidden);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, cast, hidden);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_V>();
        Cast(output_row, sum, RoundMode::CAST_RINT, hidden);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(output[static_cast<int64_t>(token) * hidden], output_row, hidden);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        // The next token reuses both the DMA input and the vector output buffers.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
}

}  // namespace deep_ep::a3
