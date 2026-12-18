// src/models/qwen4exp/decode/dflash/dflash_kernels.cu - conversions for the DFlash 2 block drafter.
#include "basalt/models/qwen4exp/decode/dflash_kernels.hpp"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {

__global__ void dflash_f32_to_f16_kernel(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

__global__ void dflash_f16_to_bf16_kernel(const __half* s, uint16_t* d, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __bfloat16_as_ushort(__float2bfloat16(__half2float(s[i])));
}

__global__ void dflash_gather_bf16_f32_kernel(const uint16_t* ring, int64_t cap, int64_t pos0, int64_t rows, int64_t N,
                                              float* out) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = rows * N;
    if (idx >= total) return;
    const int64_t r = idx / N, c = idx % N;
    const int64_t cell = ((pos0 + r) % cap + cap) % cap;
    const uint16_t b = ring[cell * N + c];
    const __nv_bfloat16 v = __ushort_as_bfloat16(b);
    out[idx] = __bfloat162float(v);
}

__global__ void dflash_copy_f32_kernel(float* dst, const float* src, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
void dflash_copy_f32(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    dflash_copy_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
}
void dflash_f32_to_f16(const float* x, void* y_half, int64_t n, void* stream) {
    if (n <= 0) return;
    dflash_f32_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, (__half*) y_half, n);
}
void dflash_f16_to_bf16(const void* src_half, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    dflash_f16_to_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const __half*) src_half, dst, n);
}
void dflash_gather_bf16_f32(const uint16_t* ring, int64_t cap, int64_t pos0, int64_t rows, int64_t N, float* out,
                            void* stream) {
    const int64_t total = rows * N;
    if (total <= 0) return;
    dflash_gather_bf16_f32_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(ring, cap, pos0, rows, N, out);
}

}  // namespace basalt::kernels
