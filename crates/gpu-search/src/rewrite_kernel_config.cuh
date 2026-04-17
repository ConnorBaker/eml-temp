#pragma once

#include <cstdint>

// Internal configuration for the flat-pool rewrite kernel.
inline constexpr int MAX_HITS = 1048576;

inline constexpr int POOL_SIZE = 128;
static_assert(POOL_SIZE <= UINT8_MAX, "POOL_SIZE must fit in uint8_t");

inline constexpr int INTERN_CAP = 32;
static_assert(INTERN_CAP <= POOL_SIZE, "INTERN_CAP cannot exceed POOL_SIZE");

inline constexpr int HYLO_STACK_SIZE = INTERN_CAP + 4;
inline constexpr uint32_t MAX_LEAVES = 16;

enum class SearchArity : uint8_t { UNARY, BINARY };
