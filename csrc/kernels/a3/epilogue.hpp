#pragma once

#include <format>
#include <memory>
#include <sstream>
#include <string>

#include <deep_ep/common/exception.hpp>

#include "../../runtime/jit.hpp"

namespace deep_ep::a3 {

// Launch the fused combine epilogue. The kernel source lives in
// `deep_ep/include/deep_ep/impls/a3/epilogue.hpp` and needs only the stock AscendC
// `c_api` headers, so no extra include path has to be configured.
//
// UB budget: `topk * hidden * 2` bytes for the token row plus three 2048-element fp32
// blocks. The caller checks the requirement against the device's UB size and falls back
// to the torch epilogue when it does not fit.
inline int64_t epilogue_ubuf_bytes(const int& topk, const int& hidden) {
    return static_cast<int64_t>(topk) * hidden * 2 + 3 * 2048 * 4 + 64;
}

// The whole [topk, hidden] row has to fit in UB alongside the chunk-sized fp32
// scratch: with a 192 KiB UB that covers every shape this repository exercises
// (topk 8 x hidden 3584 = 56 KiB, topk 8 x hidden 7168 = 112 KiB) but not, say,
// topk 16 x hidden 7168. The caller falls back to the torch epilogue in that case.
inline bool epilogue_fits(const int& topk, const int& hidden, const int64_t& ubuf_bytes) {
    return topk > 0 and topk <= 16 and hidden > 0 and hidden % 16 == 0
        and epilogue_ubuf_bytes(topk, hidden) <= ubuf_bytes;
}

inline void launch_epilogue(void* y, void* perm, void* run_end, void* bias, void* out,
                            const int& num_tokens, const int& topk, const int& hidden,
                            const int& num_cores, const int& num_ubuf_bytes) {
    // `num_ubuf_bytes` is only a capacity check here (the kernel addresses UB directly
    // and needs no dynamic-UB attribute), so 0 means "assume the full A3 UB".
    const int64_t ubuf_budget = num_ubuf_bytes > 0 ? num_ubuf_bytes : 196608;
    EP_HOST_ASSERT(num_tokens >= 0);
    EP_HOST_ASSERT(topk > 0 and topk <= 16);
    EP_HOST_ASSERT(hidden > 0 and hidden % 16 == 0);
    EP_HOST_ASSERT(epilogue_fits(topk, hidden, ubuf_budget));
    if (num_tokens == 0) {
        return;
    }

    deep_jit::ascend::CompilerOptions overrides;
    if (const auto* extra = std::getenv("DEEP_EP_A3_BISHENG_FLAGS"); extra != nullptr) {
        std::stringstream stream(extra);
        std::string flag;
        while (stream >> flag) {
            overrides.extra_bisheng_flags.emplace_back(flag);
        }
    }

    static std::shared_ptr<deep_jit::ascend::Kernel> cached_kernel;
    if (not cached_kernel) {
        cached_kernel = jit->compile("a3_epilogue", std::format(R"(
#include <deep_ep/impls/a3/epilogue.hpp>
using namespace deep_ep;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&a3::a3_epilogue_impl);
}}
)"), overrides);
    }

    const auto& kernel = cached_kernel;
    // `num_ubuf_bytes` is left unset on purpose: it is the dynamic-UB attribute for
    // *mix* kernels, and this one is a plain vector kernel that addresses UB directly.
    (void)num_ubuf_bytes;
    jit->launch(kernel,
                {.num_blocks = num_cores},
                y, perm, run_end, bias, out, num_tokens, topk, hidden,
                bias == nullptr ? 0 : 1);
}

}  // namespace deep_ep::a3
