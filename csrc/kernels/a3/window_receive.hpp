#pragma once

#include <optional>
#include <tuple>

#include <deep_ep/common/exception.hpp>
#include <deep_ep/impls/a3/window_config.hpp>

#include "../../runtime/jit.hpp"
#include "../../utils/tensor.hpp"

namespace deep_ep::a3 {

inline auto launch_window_receive(const at::Tensor& src, const at::Tensor& head, const at::Tensor& ends,
                                  const std::optional<at::Tensor>& gates, int metadata_rows) {
    using namespace window_receive;
    constexpr int rows = kTokens * kTopK;
    const int ranks = static_cast<int>(ends.numel());
    EP_HOST_ASSERT(ranks == 16 || ranks == kMaxRanks);
    EP_HOST_ASSERT(kUbBytes <= runtime->get_num_ubuf_bytes_per_vec_core());
    EP_HOST_ASSERT((metadata_rows > 0 && metadata_rows <= rows) || metadata_rows == ranks * kTokens);
    EP_HOST_ASSERT(src.device().type() == TORCH_DEVICE_NPU);
    EP_HOST_ASSERT(src.device().index() == c10_npu::getCurrentNPUStream().device_index());
    const auto check_vector = [&](const at::Tensor& t, at::ScalarType dtype, int size) {
        EP_HOST_ASSERT(t.device() == src.device() && t.scalar_type() == dtype && t.is_contiguous());
        EP_HOST_ASSERT(t.dim() == 1 && t.numel() == size);
    };
    check_vector(src, at::kInt, rows * 3);
    check_vector(head, at::kInt, kExperts);
    check_vector(ends, at::kInt, ranks);
    if (gates)
        check_vector(*gates, at::kFloat, rows);

    static const auto kernel = jit->compile("a3_window_receive", R"(
#include <deep_ep/impls/a3/window_receive.hpp>

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&deep_ep::a3::a3_window_receive_impl);
}
)");
    const auto indices = src.options().dtype(at::kLong);
    auto metadata = at::empty({metadata_rows, kWidth}, indices);
    auto recv_slots = at::empty({rows}, indices);
    auto dispatch_order = at::empty({rows}, indices);
    std::optional<at::Tensor> ordered;
    if (gates)
        ordered = at::empty_like(*gates);
    jit->launch(kernel, {.num_blocks = ranks}, src.data_ptr(), head.data_ptr(), ends.data_ptr(),
                gates ? gates->data_ptr() : nullptr, metadata.data_ptr(), recv_slots.data_ptr(),
                dispatch_order.data_ptr(), ordered ? ordered->data_ptr() : nullptr, metadata_rows);
    return std::make_tuple(metadata, recv_slots, dispatch_order, ordered);
}

}  // namespace deep_ep::a3
