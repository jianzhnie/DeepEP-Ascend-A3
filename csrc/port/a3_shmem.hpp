#pragma once

#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <string>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <shmem.h>
#include <torch_npu/csrc/aten/common/from_blob.h>

#include "utils/tensor.hpp"

namespace deep_ep::a3 {

class Shmem {
    struct CloseLibrary {
        void operator()(void* library) const { dlclose(library); }
    };
    std::unique_ptr<void, CloseLibrary> library;
    bool initialized = false;

    template <typename T>
    T symbol(const char* name) const {
        auto ptr = dlsym(library.get(), name);
        TORCH_CHECK(ptr != nullptr, "Missing SHMEM symbol ", name, ": ", dlerror());
        return reinterpret_cast<T>(ptr);
    }

public:
    Shmem(const std::string& path, bool use_stream_barrier) : library(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
        TORCH_CHECK(library != nullptr, "Cannot load A3 SHMEM library ", path, ": ", dlerror());
        // Check the ABI entry points before any rank enters UID bootstrap.
        symbol<decltype(&aclshmemx_get_uniqueid)>("aclshmemx_get_uniqueid");
        symbol<decltype(&aclshmemx_set_attr_uniqueid_args)>("aclshmemx_set_attr_uniqueid_args");
        symbol<decltype(&aclshmemx_init_attr)>("aclshmemx_init_attr");
        symbol<decltype(&aclshmem_align)>("aclshmem_align");
        symbol<decltype(&aclshmem_finalize)>("aclshmem_finalize");
        symbol<decltype(&aclshmem_barrier_all)>("aclshmem_barrier_all");
        if (use_stream_barrier)
            symbol<decltype(&aclshmemx_barrier_all_on_stream)>("aclshmemx_barrier_all_on_stream");
        symbol<uint64_t (*)()>("util_get_ffts_config");
        const auto status = symbol<decltype(&aclshmemx_init_status)>("aclshmemx_init_status")();
        TORCH_CHECK(status != ACLSHMEM_STATUS_IS_INITIALIZED,
                    "A3 fused EP requires exclusive use of the process-wide SHMEM runtime");
    }

    ~Shmem() {
        // Finalization is collective. Keep the library loaded if the process
        // tears down without an explicit close rather than unloading live SHMEM state.
        if (initialized)
            library.release();
    }

    pybind11::bytes get_unique_id() const {
        aclshmemx_uniqueid_t uid = ACLSHMEM_UNIQUEID_INITIALIZER;
        const auto rc = symbol<decltype(&aclshmemx_get_uniqueid)>("aclshmemx_get_uniqueid")(&uid);
        TORCH_CHECK(rc == 0, "aclshmemx_get_uniqueid failed with ", rc);
        return pybind11::bytes(reinterpret_cast<const char*>(&uid), sizeof(uid));
    }

    void init(int rank, int ranks, int64_t bytes, const std::string& uid_bytes) {
        TORCH_CHECK(!initialized && uid_bytes.size() == sizeof(aclshmemx_uniqueid_t),
                    "Invalid A3 SHMEM initialization");
        aclshmemx_uniqueid_t uid;
        std::memcpy(&uid, uid_bytes.data(), sizeof(uid));
        aclshmemx_init_attr_t attr{};
        const auto setup = symbol<decltype(&aclshmemx_set_attr_uniqueid_args)>("aclshmemx_set_attr_uniqueid_args");
        const auto rc = setup(rank, ranks, bytes, &uid, &attr);
        TORCH_CHECK(rc == 0, "aclshmemx_set_attr_uniqueid_args failed with ", rc);
        const auto init = symbol<decltype(&aclshmemx_init_attr)>("aclshmemx_init_attr");
        const auto init_rc = init(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
        TORCH_CHECK(init_rc == 0, "aclshmemx_init_attr failed with ", init_rc, " for heap bytes ", bytes);
        initialized = true;
    }

    uintptr_t allocate(size_t alignment, size_t bytes) {
        TORCH_CHECK(initialized, "A3 SHMEM is not initialized");
        auto* allocation = symbol<decltype(&aclshmem_align)>("aclshmem_align")(alignment, bytes);
        TORCH_CHECK(allocation != nullptr, "aclshmem_align failed for ", bytes, " bytes");
        return reinterpret_cast<uintptr_t>(allocation);
    }

    uint64_t ffts_addr() const {
        const auto address = symbol<uint64_t (*)()>("util_get_ffts_config")();
        TORCH_CHECK(address != 0, "SHMEM returned an empty A3 FFTS synchronization address");
        return address;
    }

    void barrier() const {
        symbol<decltype(&aclshmem_barrier_all)>("aclshmem_barrier_all")();
    }

    void stream_barrier(uintptr_t stream) const {
        symbol<decltype(&aclshmemx_barrier_all_on_stream)>("aclshmemx_barrier_all_on_stream")(
            reinterpret_cast<aclrtStream>(stream));
    }

    void close() {
        if (!initialized)
            return;
        // Finalize releases the entire heap, including the EP workspace. It is
        // also safe if only some ranks obtained a workspace from aclshmem_align.
        const auto rc = symbol<decltype(&aclshmem_finalize)>("aclshmem_finalize")();
        TORCH_CHECK(rc == 0, "aclshmem_finalize failed with ", rc);
        initialized = false;
    }
};

inline void register_shmem_apis(pybind11::module_& m) {
    namespace py = pybind11;
    py::class_<Shmem>(m, "A3Shmem")
        .def(py::init<const std::string&, bool>())
        .def("get_unique_id", &Shmem::get_unique_id)
        .def("init", &Shmem::init, py::call_guard<py::gil_scoped_release>())
        .def("allocate", &Shmem::allocate, py::call_guard<py::gil_scoped_release>())
        .def("ffts_addr", &Shmem::ffts_addr)
        .def("acl_shmem_barrier_all", &Shmem::barrier, py::call_guard<py::gil_scoped_release>())
        .def("acl_shmem_barrier_all_on_stream", &Shmem::stream_barrier, py::call_guard<py::gil_scoped_release>())
        .def("close", &Shmem::close, py::call_guard<py::gil_scoped_release>());
    m.def("a3_shmem_tensor", [](uintptr_t ptr, const std::vector<int64_t>& shape, at::ScalarType dtype, int device) {
        const auto options = at::TensorOptions().dtype(dtype).device(c10::Device(c10::DeviceType::PrivateUse1, device));
        return at_npu::native::from_blob(reinterpret_cast<void*>(ptr), shape, [](void*) {}, options);
    });
}

}  // namespace deep_ep::a3
