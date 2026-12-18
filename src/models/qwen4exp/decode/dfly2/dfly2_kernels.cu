// src/models/qwen4exp/decode/dfly2/dfly2_kernels.cu - DFly2-QSA block drafter kernels (V100 path).
#include "basalt/models/qwen4exp/decode/dfly2_kernels.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace basalt::kernels {

__global__ void dfly2_gemm_f16_kernel(const float* __restrict__ X, const __half* __restrict__ W,
                                      float* __restrict__ Y, int rows, int out, int in) {
    const int o = blockIdx.x;
    const __half* w = W + (size_t) o * (size_t) in;
    float acc[8];
    for (int r = 0; r < 8; ++r) acc[r] = 0.f;
    for (int i = threadIdx.x; i < in; i += blockDim.x) {
        const float wv = __half2float(w[i]);
        for (int r = 0; r < rows; ++r) acc[r] += X[(size_t) r * (size_t) in + i] * wv;
    }
    extern __shared__ float sm[];
    for (int r = 0; r < rows; ++r) sm[r * blockDim.x + threadIdx.x] = acc[r];
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int r = 0; r < rows; ++r) {
            float s = 0.f;
            for (int t = 0; t < (int) blockDim.x; ++t) s += sm[r * blockDim.x + t];
            Y[(size_t) r * (size_t) out + o] = s;
        }
    }
}

void dfly2_gemm_f16(const float* X, const void* W, float* Y, int rows, int out, int in, void* stream) {
    if (rows <= 0 || out <= 0 || in <= 0) return;
    dfly2_gemm_f16_kernel<<<out, 256, (size_t) rows * 256 * sizeof(float), (cudaStream_t) stream>>>(
        X, (const __half*) W, Y, rows, out, in);
}

__global__ void dfly2_attn_kernel(const float* __restrict__ q, const __half* __restrict__ K,
                                  const __half* __restrict__ V, int T, int prefix, int NH, int NKV, int HD,
                                  int causal, float* __restrict__ out) {
    const int row = blockIdx.x / NH;
    const int head = blockIdx.x % NH;
    const int kvh = head / (NH / NKV);
    const int upto = causal ? prefix + row + 1 : prefix + T;
    extern __shared__ float sm[];
    __shared__ float red[32];
    const float* qh = q + ((size_t) row * NH + head) * (size_t) HD;
    for (int j = 0; j < upto; ++j) {
        const __half* kk = K + ((size_t) j * NKV + kvh) * (size_t) HD;
        float dot = 0.f;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) dot += qh[d] * __half2float(kk[d]);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x == 0) {
            float s = 0.f;
            for (int w = 0; w < (int) (blockDim.x >> 5); ++w) s += red[w];
            sm[j] = s * (1.0f / sqrtf((float) HD));
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float mx = -1e30f;
        for (int j = 0; j < upto; ++j) if (sm[j] > mx) mx = sm[j];
        float sum = 0.f;
        for (int j = 0; j < upto; ++j) { sm[j] = expf(sm[j] - mx); sum += sm[j]; }
        for (int j = 0; j < upto; ++j) sm[j] /= sum;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float a = 0.f;
        for (int j = 0; j < upto; ++j) a += sm[j] * __half2float(V[((size_t) j * NKV + kvh) * (size_t) HD + d]);
        out[((size_t) row * NH + head) * (size_t) HD + d] = a;
    }
}

void dfly2_attn(const float* q, const void* K, const void* V, int T, int prefix, int NH, int NKV, int HD,
                int causal, float* out, void* stream) {
    const size_t sh = (size_t) (prefix + T) * sizeof(float);
    dfly2_attn_kernel<<<T * NH, 256, sh, (cudaStream_t) stream>>>(
        q, (const __half*) K, (const __half*) V, T, prefix, NH, NKV, HD, causal, out);
}

__global__ void dfly2_gather_kv_kernel(const int32_t* __restrict__ ids, int width, const int8_t* __restrict__ kq,
                                       const int8_t* __restrict__ vq, const uint16_t* __restrict__ ks,
                                       const uint16_t* __restrict__ vs, const int32_t* __restrict__ page_table,
                                       int page_size, int n_kv, int head_dim, __half* __restrict__ kout,
                                       __half* __restrict__ vout) {
    const int cell = blockIdx.x;
    if (cell >= width) return;
    const int id = ids[cell];
    const int page = page_table[id / page_size];
    const int off = id % page_size;
    const int groups = head_dim / 64;
    for (int i = threadIdx.x; i < n_kv * head_dim; i += blockDim.x) {
        const int h = i / head_dim, d = i % head_dim;
        const size_t row = ((size_t) page * n_kv + h) * (size_t) page_size + (size_t) off;
        const float sck = __half2float(((const __half*) ks)[row * groups + d / 64]);
        const float scv = __half2float(((const __half*) vs)[row * groups + d / 64]);
        const size_t dst = ((size_t) cell * n_kv + h) * (size_t) head_dim + d;
        kout[dst] = __float2half((float) kq[row * head_dim + d] * sck);
        vout[dst] = __float2half((float) vq[row * head_dim + d] * scv);
    }
}

void dfly2_gather_kv(const int32_t* ids, int width, const int8_t* kq, const int8_t* vq, const uint16_t* ks,
                     const uint16_t* vs, const int32_t* page_table, int page_size, int n_kv, int head_dim,
                     void* kout, void* vout, void* stream) {
    if (width <= 0) return;
    dfly2_gather_kv_kernel<<<width, 256, 0, (cudaStream_t) stream>>>(
        ids, width, kq, vq, ks, vs, page_table, page_size, n_kv, head_dim, (__half*) kout, (__half*) vout);
}

__global__ void dfly2_dot_kernel(const float* __restrict__ h, const float* __restrict__ w, float bias,
                                 int rows, int cols, float* __restrict__ out) {
    const int r = blockIdx.x;
    float s = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s += h[(size_t) r * cols + i] * w[i];
    __shared__ float red[32];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = bias;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += red[i];
        out[r] = t;
    }
}

void dfly2_dot_f32(const float* h, const float* w, float bias, int rows, int cols, float* out, void* stream) {
    dfly2_dot_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(h, w, bias, rows, cols, out);
}

}  // namespace basalt::kernels

namespace basalt::kernels {
__global__ void dfly2_add_mul_kernel(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ g, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i] * g[i];
}
void dfly2_add_mul(float* x, const float* y, const float* gate, int64_t n, void* stream) {
    if (n <= 0) return;
    dfly2_add_mul_kernel<<<unsigned((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, y, gate, n);
}
}  // namespace basalt::kernels
