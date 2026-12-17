#pragma once

#include <cstdint>

#include <pybind11/pybind11.h>

#include "../kernels/a3/epilogue.hpp"
#include "../kernels/a3/fused.hpp"
#include "a3_shmem.hpp"

namespace deep_ep::a3 {

inline void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    register_shmem_apis(m);

    m.def("a3_shmem_launch_plan",
          [](const int64_t& x, const int64_t& meta_src, const int64_t& sym_base, const int64_t& plan,
             const int& num_entries, const int& num_cores, const int& num_ubuf_bytes,
             const int64_t& ffts_addr) -> void {
              launch_shmem_plan(reinterpret_cast<void*>(x), reinterpret_cast<void*>(meta_src),
                                reinterpret_cast<void*>(sym_base), reinterpret_cast<void*>(plan),
                                num_entries, num_cores, num_ubuf_bytes, ffts_addr);
          },
          py::arg("x"), py::arg("meta_src"), py::arg("sym_base"), py::arg("plan"),
          py::arg("num_entries"), py::arg("num_cores"), py::arg("num_ubuf_bytes"),
          py::arg("ffts_addr"));

    m.def("a3_epilogue_fits",
          [](const int& topk, const int& hidden, const int64_t& ubuf_bytes) -> bool {
              return epilogue_fits(topk, hidden, ubuf_bytes);
          },
          py::arg("topk"), py::arg("hidden"), py::arg("ubuf_bytes") = 196608);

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
