// include/basalt/models/qwen4exp/decode/dfly2_kernels.hpp - small kernels of the DFly2-QSA block drafter.
#pragma once
#include <cstdint>
namespace basalt::kernels {
/// Y[rows][out] = X[rows][in] . W[out][in]^T   (W F16 rows, F32 accumulate)
void dfly2_gemm_f16(const float* X, const void* W, float* Y, int rows, int out, int in, void* stream);
/// attention: q [T][NH][HD] f32; K/V [prefix+T][NKV][HD] f16 (the prefix rows then the block's own rows).
/// causal=0: every row sees all prefix+T keys.  causal=1: row t sees prefix+t+1 keys.
void dfly2_attn(const float* q, const void* K, const void* V, int T, int prefix, int NH, int NKV, int HD,
                int causal, float* out, void* stream);
/// gather selected cells of the target's INT8 QSA cache (codes + fp16 scale per 64 dims) into F16 [width][NKV][HD].
void dfly2_gather_kv(const int32_t* ids, int width, const int8_t* kq, const int8_t* vq, const uint16_t* ks,
                     const uint16_t* vs, const int32_t* page_table, int page_size, int n_kv, int head_dim,
                     void* kout, void* vout, void* stream);
/// out[r] = dot(h[r], w) + bias   (rows x cols)
void dfly2_dot_f32(const float* h, const float* w, float bias, int rows, int cols, float* out, void* stream);
/// x[i] += y[i] * gate[i]
void dfly2_add_mul(float* x, const float* y, const float* gate, int64_t n, void* stream);
}  // namespace basalt::kernels
