#pragma once

#include <kernel_operator.h>

namespace deep_ep::a3::dispatch_layout {

__aicore__ inline int32_t smaller(int32_t a, int32_t b) {
    return a < b ? a : b;
}

template <AscendC::HardEvent event>
__aicore__ inline void sync() {
    AscendC::SetFlag<event>(EVENT_ID0);
    AscendC::WaitFlag<event>(EVENT_ID0);
}

template <typename T>
__aicore__ inline void load(AscendC::LocalTensor<T> dst, AscendC::GlobalTensor<T> src, int32_t n) {
    AscendC::DataCopyPad(dst, src, AscendC::DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0},
                        AscendC::DataCopyPadExtParams<T>{false, 0, 0, 0});
}

template <typename T>
__aicore__ inline void store(AscendC::GlobalTensor<T> dst, AscendC::LocalTensor<T> src, int32_t n) {
    AscendC::DataCopyPad(dst, src, AscendC::DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0});
}

}  // namespace deep_ep::a3::dispatch_layout
