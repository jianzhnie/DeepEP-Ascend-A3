#pragma once

#include <cstdint>

namespace deep_ep::a3::window_receive {

constexpr int32_t kTokens = 16384;
constexpr int32_t kTopK = 6;
constexpr int32_t kWidth = kTopK + 2;
constexpr int32_t kExperts = 256;
constexpr int32_t kMaxRanks = 32;
constexpr int32_t kMaxRoutes = 8192;  // Per (source, destination) pair.
constexpr int32_t kTile = 128;

// Each TPipe allocation is a multiple of 32 bytes, including the prefix
// buffer for both EP16 and EP32. Gate values occupy one word each.
constexpr int32_t kUbBytes =
    (kExperts + kMaxRanks + kTokens + 3 * kMaxRoutes + 4 * kTile) * sizeof(int32_t)
    + kTile * (kWidth + 1) * sizeof(int64_t);
static_assert(kUbBytes <= 192 * 1024, "Window receive exceeds A3 UB");
static_assert(kTopK <= 8, "Packed route nodes reserve three bits for the slot");

}  // namespace deep_ep::a3::window_receive
