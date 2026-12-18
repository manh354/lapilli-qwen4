// include/basalt/models/qwen4exp/decode/dflash_kernels.hpp - small conversions for the DFlash 2 block drafter.
#pragma once
#include <cstdint>
namespace basalt::kernels {
void dflash_f32_to_f16(const float* x, void* y_half, int64_t n, void* stream);
void dflash_f16_to_bf16(const void* src_half, uint16_t* dst, int64_t n, void* stream);
void dflash_copy_f32(float* dst, const float* src, int64_t n, void* stream);
void dflash_gather_bf16_f32(const uint16_t* ring, int64_t cap, int64_t pos0, int64_t rows, int64_t N, float* out,
                            void* stream);
}  // namespace basalt::kernels
