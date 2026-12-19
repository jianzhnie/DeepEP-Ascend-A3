#pragma once

#include <format>
#include <sstream>
#include <string>
#include <unordered_map>

#include <deep_ep/common/exception.hpp>

#include "../../runtime/jit.hpp"

namespace deep_ep::a3 {

// Launch the fused A3 plan kernel with payload and optional metadata puts.
// The kernel source lives in `deep_ep/include/deep_ep/impls/a3/shmem_plan.hpp`
// and needs the cann-shmem device headers, which are appended to the DeepJIT
// include path from DEEP_EP_A3_SHMEM_INCLUDES (see init_jit).
//
// `ffts_addr` is the sync-base address the shmem device path needs on A2/A3
// (host side: `util_get_ffts_config()` from libshmem).
inline void launch_shmem_plan(void* x, void* meta_src, void* sym_base, void* plan,
                              void* route_keys, int row_bytes, int topk, int global_token_start,
                              const int& num_entries,
                              const int& num_cores, const int& num_ubuf_bytes,
                              const int64_t& ffts_addr, void* route_header, int64_t max_expanded) {
    EP_HOST_ASSERT(num_cores > 0);
    EP_HOST_ASSERT(num_entries >= 0);
    EP_HOST_ASSERT(ffts_addr != 0);
    if (num_entries == 0)
        return;

    // Extra Bisheng flags are environment-driven so the device-side flag set can be
    // iterated without rebuilding the extension.
    const auto* extra = std::getenv("DEEP_EP_A3_BISHENG_FLAGS");
    const std::string flags = extra == nullptr ? "" : extra;
    // The flags select the UB staging layout and are part of the kernel cache key.
    static std::unordered_map<std::string, std::shared_ptr<deep_jit::ascend::Kernel>> kernels;
    auto& kernel = kernels[flags];
    if (not kernel) {
        deep_jit::ascend::CompilerOptions overrides;
        std::stringstream stream(flags);
        std::string flag;
        while (stream >> flag)
            overrides.extra_bisheng_flags.emplace_back(flag);
        kernel = jit->compile("a3_shmem_plan", std::format(R"(
#include <deep_ep/impls/a3/shmem_plan.hpp>
using namespace deep_ep;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&a3::a3_shmem_plan_impl);
}}
)"), overrides);
    }

    EP_HOST_ASSERT(num_ubuf_bytes > 0 && num_ubuf_bytes <= runtime->get_num_ubuf_bytes_per_vec_core());
    EP_HOST_ASSERT(row_bytes >= 0 && row_bytes % 32 == 0);
    EP_HOST_ASSERT(route_keys != nullptr || (row_bytes == 0 && route_header == nullptr));
    EP_HOST_ASSERT(route_keys == nullptr || topk > 0);
    jit->launch(kernel,
                {.num_blocks = num_cores, .num_ubuf_bytes = num_ubuf_bytes},
                x, meta_src, sym_base, plan, route_keys, row_bytes, topk, global_token_start, num_entries,
                static_cast<uint64_t>(ffts_addr), route_header, max_expanded);
}

}  // namespace deep_ep::a3
