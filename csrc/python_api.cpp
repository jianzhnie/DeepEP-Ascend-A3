#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#ifndef DEEP_EP_PORT_CANN91
#include "buffers/base.hpp"
#include "buffers/bucket.hpp"
#include "buffers/engram.hpp"
#include "buffers/ep.hpp"
#include "buffers/pp.hpp"
#include "comm/api.hpp"
#endif
#include "kernels/a3/epilogue.hpp"
#include "kernels/a3/fused.hpp"
#include "runtime/jit.hpp"
#include "utils/event.hpp"
#include <deep_ep/common/compiled.hpp>
#ifdef DEEP_EP_A3_SHMEM
#include "port/a3_shmem.hpp"
#endif

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME _C
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    using namespace deep_ep;

    m.doc() = "DeepEP communication buffers (Ascend)";
    config::register_apis(m);
    m.attr("topk_idx_t") = py::cast(torch::kInt64);

    py::class_<EventHandle>(m, "EventHandle")
        .def(py::init<>())
        .def("current_stream_wait", &EventHandle::current_stream_wait);

#ifndef DEEP_EP_PORT_CANN91
    comm::register_apis(m);
    base::register_apis(m);
#endif
#ifdef DEEP_EP_A3_SHMEM
    a3::register_shmem_apis(m);
#endif

#ifndef DEEP_EP_PORT_CANN91
    py::class_<EPBuffer, BufferBase>(m, "EPBuffer")
        .def(py::init<int, int, comm::ProcessGroup, int64_t, int64_t, bool, int, int, bool>())
        .def_readonly("context", &EPBuffer::context)
        .def_readonly("lb_storage", &EPBuffer::lb_storage)
        .def("reset", &EPBuffer::reset)
        .def("resize", &EPBuffer::resize)
        .def("lb_get_redundancy_mapping", &EPBuffer::lb_get_redundancy_mapping)
        .def("lb_prefetch_weights", &EPBuffer::lb_prefetch_weights)
        .def("lb_reduce_grads", &EPBuffer::lb_reduce_grads)
        .def("dispatch", &EPBuffer::dispatch)
        .def("combine", &EPBuffer::combine);

    py::class_<PPBuffer, BufferBase>(m, "PPBuffer")
        .def(py::init<int, int, comm::ProcessGroup, int64_t, int, bool, int, bool>())
        .def_readonly("context", &PPBuffer::context)
        .def_readonly("storage", &PPBuffer::storage)
        .def("send", &PPBuffer::send)
        .def("recv", &PPBuffer::recv);

    py::class_<EngramBuffer, BufferBase>(m, "EngramBuffer")
        .def(py::init<int, int, comm::ProcessGroup, int64_t, int64_t, bool, int, bool>())
        .def_readonly("context", &EngramBuffer::context)
        .def("set_config", &EngramBuffer::set_config)
        .def("write", &EngramBuffer::write)
        .def("fetch", &EngramBuffer::fetch);

    py::class_<BucketBuffer, BufferBase>(m, "BucketBuffer")
        .def(py::init<int64_t, bool, int, bool>())
        .def_readonly("contexts", &BucketBuffer::contexts)
        .def_readonly("storage", &BucketBuffer::storage)
        .def_property_readonly("active", &BucketBuffer::is_active)
        .def("invalidate", &BucketBuffer::invalidate)
        .def("configure", &BucketBuffer::configure)
        .def("send_recv", &BucketBuffer::send_recv)
        .def("reduce_scatter", &BucketBuffer::reduce_scatter)
        .def("all_reduce", &BucketBuffer::all_reduce)
        .def("all_gather", &BucketBuffer::all_gather)
        .def("ring_send_recv", &BucketBuffer::ring_send_recv);
#endif

#ifndef DEEP_EP_PORT_CANN91
    m.def("calculate_ep_buffer_size", &EPBuffer::calculate_buffer_size);
#endif
    m.def("get_num_allocation_alignment", []() {
        return kNumAllocationAlignmentBytes;
    });
    m.def("get_num_tma_alignment", []() {
        return kNumTMAAlignmentBytes;
    });
    m.def("get_num_rdma_alignment", []() {
        return kNumRDMAAlignmentBytes;
    });

    m.def("a3_shmem_launch_plan",
          [](const int64_t& x, const int64_t& meta_src, const int64_t& sym_base, const int64_t& plan,
             const int& num_entries, const int& num_cores, const int& num_ubuf_bytes,
             const int64_t& ffts_addr) -> void {
              a3::launch_shmem_plan(reinterpret_cast<void*>(x), reinterpret_cast<void*>(meta_src),
                                    reinterpret_cast<void*>(sym_base), reinterpret_cast<void*>(plan),
                                    num_entries, num_cores, num_ubuf_bytes, ffts_addr);
          },
          py::arg("x"), py::arg("meta_src"), py::arg("sym_base"), py::arg("plan"),
          py::arg("num_entries"), py::arg("num_cores"), py::arg("num_ubuf_bytes"),
          py::arg("ffts_addr"));

    m.def("a3_epilogue_fits",
          [](const int& topk, const int& hidden, const int64_t& ubuf_bytes) -> bool {
              return a3::epilogue_fits(topk, hidden, ubuf_bytes);
          },
          py::arg("topk"), py::arg("hidden"), py::arg("ubuf_bytes") = 196608);

    m.def("a3_epilogue_launch",
          [](const int64_t& y, const int64_t& perm, const int64_t& run_end,
             const int64_t& bias, const int64_t& out, const int& num_tokens,
             const int& topk, const int& hidden, const int& num_cores,
             const int& num_ubuf_bytes) -> void {
              a3::launch_epilogue(reinterpret_cast<void*>(y), reinterpret_cast<void*>(perm),
                                  reinterpret_cast<void*>(run_end), reinterpret_cast<void*>(bias),
                                  reinterpret_cast<void*>(out), num_tokens, topk, hidden,
                                  num_cores, num_ubuf_bytes);
          },
          py::arg("y"), py::arg("perm"), py::arg("run_end"), py::arg("bias"), py::arg("out"),
          py::arg("num_tokens"), py::arg("topk"), py::arg("hidden"),
          py::arg("num_cores"), py::arg("num_ubuf_bytes") = 0);
}
