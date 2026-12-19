#pragma once

#include <cstdint>

#include <pybind11/pybind11.h>

#include "../kernels/a3/dispatch_layout.hpp"
#include "../kernels/a3/epilogue.hpp"
#include "../kernels/a3/fused.hpp"
#include "a3_shmem.hpp"

namespace deep_ep::a3 {

inline void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    register_shmem_apis(m);
    m.def("a3_route_histogram", &launch_route_histogram);
    m.def("a3_dispatch_geometry", &launch_dispatch_geometry);
    m.def("a3_dispatch_plan", &launch_dispatch_plan);
    m.def("a3_receive_metadata", &launch_receive_metadata);
    m.def("a3_copy_dispatch_payload", [](const at::Tensor& dst, const at::Tensor& src) {
        EP_HOST_ASSERT(dst.is_contiguous() && src.is_contiguous() && dst.device() == src.device());
        EP_HOST_ASSERT(src.device().type() == TORCH_DEVICE_NPU && src.scalar_type() == at::kBFloat16);
        EP_HOST_ASSERT(dst.scalar_type() == src.scalar_type() && dst.sizes() == src.sizes());
        const auto stream = c10_npu::getCurrentNPUStream();
        EP_HOST_ASSERT(src.device().index() == stream.device_index());
        ACL_CHECK(aclrtMemcpyAsync(dst.data_ptr(), dst.nbytes(), src.data_ptr(), src.nbytes(),
                                  ACL_MEMCPY_DEVICE_TO_DEVICE, stream.stream()));
    });

    m.def("a3_shmem_launch_plan",
          [](const int64_t& x, const int64_t& meta_src, const int64_t& sym_base, const int64_t& plan,
             const int& num_entries, const int& num_cores, const int& num_ubuf_bytes,
             const int64_t& ffts_addr, uintptr_t route_keys, int row_bytes, int topk, int global_token_start,
             uintptr_t route_header, int64_t max_expanded) -> void {
              launch_shmem_plan(reinterpret_cast<void*>(x), reinterpret_cast<void*>(meta_src),
                                reinterpret_cast<void*>(sym_base), reinterpret_cast<void*>(plan),
                                reinterpret_cast<void*>(route_keys), row_bytes, topk, global_token_start,
                                num_entries, num_cores, num_ubuf_bytes, ffts_addr,
                                reinterpret_cast<void*>(route_header), max_expanded);
          },
          py::arg("x"), py::arg("meta_src"), py::arg("sym_base"), py::arg("plan"),
          py::arg("num_entries"), py::arg("num_cores"), py::arg("num_ubuf_bytes"),
          py::arg("ffts_addr"), py::arg("route_keys") = 0, py::arg("row_bytes") = 0,
          py::arg("topk") = 0, py::arg("global_token_start") = 0,
          py::arg("route_header") = 0, py::arg("max_expanded") = 0);

    m.def("a3_epilogue_fits",
          [](const int& topk, const int& hidden, const int64_t& ubuf_bytes) -> bool {
              return epilogue_fits(topk, hidden, ubuf_bytes);
          },
          py::arg("topk"), py::arg("hidden"), py::arg("ubuf_bytes") = 196608);
    m.def("a3_weighted_reduce_fits", &weighted_reduce_fits);
    m.def("a3_weighted_reduce", &launch_weighted_reduce);

    m.def("a3_epilogue_launch",
          [](const int64_t& y, const int64_t& perm, const int64_t& run_end,
             const int64_t& bias, const int64_t& out, const int& num_tokens,
             const int& topk, const int& hidden, const int& num_cores,
             const int& num_ubuf_bytes) -> void {
              launch_epilogue(reinterpret_cast<void*>(y), reinterpret_cast<void*>(perm),
                              reinterpret_cast<void*>(run_end), reinterpret_cast<void*>(bias),
                              reinterpret_cast<void*>(out), num_tokens, topk, hidden,
                              num_cores, num_ubuf_bytes);
          },
          py::arg("y"), py::arg("perm"), py::arg("run_end"), py::arg("bias"), py::arg("out"),
          py::arg("num_tokens"), py::arg("topk"), py::arg("hidden"),
          py::arg("num_cores"), py::arg("num_ubuf_bytes") = 0);
}

}  // namespace deep_ep::a3
