// src/models/qwen4exp/kernels/hc8_gr.cu - the hyper-connection read on the matrices' 8-bit copies (int8, one f16 scale per 32
// values of a row; hc_fused.hpp) for every caller that does not run hc_fused_read: fused_gr_read, fused_gr_read_multi
// and gr_read hand such matrices here.  Three kernels:
//
//   norm : R' = R + bo_prev * 2 sigmoid(inj_prev / hc) into R_out (when apply),  rs[c] = rsqrt(mean(R'[c]^2) + eps)
//   down : lo[k] = silu((q_down[k] . xn) / hc),  inject[c] = q_inject[c] . xn,  xn = R' * w_norm * rs (on the fly)
//   up   : mixed[d] = mean_c xn[c,d] * sigmoid(q_up[c*n_embd + d] . lo)
//
// Every token's values come from the same operations in the same order whatever the token count.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "basalt/kernels/q8_1_finite.hpp"

#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int MT = kFusedGrMaxT;
constexpr int MAX_HC = 4;
constexpr int MAX_LR = 512;
constexpr int G8 = 32;
constexpr int DOWN_ROWS = 2;      // rows per down CTA
constexpr int DOWN_THREADS = 160;
constexpr int UP_THREADS = 256;

struct Hc8Gr {
    const float* R[MT];
    float* R_out[MT];
    const float* bo[MT];
    const float* inj_prev[MT];
    float* lo[MT];
    float* rs[MT];
    float* inj_out[MT];
    float* mixed[MT];
    const float* w_norm;
    const int8_t* qd;
    const uint16_t* sd;
    const int8_t* qu;
    const uint16_t* su;
    const int8_t* qi;
    const uint16_t* si;
    int sd_row, su_row, si_row;
    int T, n, hc, lr, ninj;
    bool apply;
    float eps;
    void* xq_dst;   // optional: quantize mixed -> q8_1 blocks (n/32 * 36 B per token) in the coop tail
};

__device__ __forceinline__ const float* src_of(const Hc8Gr& p, int t) { return p.apply ? p.R_out[t] : p.R[t]; }
__device__ __forceinline__ float s8(uint32_t w, int j) { return (float) (int) (int8_t) (w >> (8 * j)); }
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// one CTA per (stream, token)
__device__ void hc8_norm(const Hc8Gr& p, int c, int t) {
    __shared__ float red[32];
    const int n = p.n;
    const float* r = p.R[t] + (size_t) c * n;
    float w = 0.0f;
    if (p.apply) w = 2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc));
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = r[i];
        if (p.apply) {
            v = fmaf(p.bo[t][i], w, v);
            p.R_out[t][(size_t) c * n + i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int k = 0; k < (int) (blockDim.x >> 5); ++k) s += red[k];
        p.rs[t][c] = rsqrtf(s / (float) n + p.eps);
    }
}
__global__ void hc8_norm_kernel(Hc8Gr p) { hc8_norm(p, blockIdx.x, blockIdx.y); }

// DOWN_ROWS rows of [q_down; q_inject] per CTA; a thread takes whole scale groups
__device__ void hc8_down(const Hc8Gr& p, int blk) {
    __shared__ float red[DOWN_THREADS / 32][DOWN_ROWS][MT];
    const int D = p.n * p.hc, gpr = D / G8, nrows = p.lr + p.ninj;
    const int8_t* q[DOWN_ROWS];
    const uint16_t* s[DOWN_ROWS];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r) {
        const int k = min(blk * DOWN_ROWS + r, nrows - 1);
        if (k < p.lr) { q[r] = p.qd + (size_t) k * D; s[r] = p.sd + (size_t) k * p.sd_row; }
        else { q[r] = p.qi + (size_t) (k - p.lr) * D; s[r] = p.si + (size_t) (k - p.lr) * p.si_row; }
    }
    float acc[DOWN_ROWS][MT];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[r][t] = 0.0f;
    for (int g = threadIdx.x; g < gpr; g += blockDim.x) {
        const int col0 = g * G8, c = col0 / p.n;
        float wq[DOWN_ROWS][G8];
        float sc[DOWN_ROWS];
        {
            float wn[G8];
            const float4* w4 = reinterpret_cast<const float4*>(p.w_norm + col0);
#pragma unroll
            for (int j = 0; j < G8 / 4; ++j) {
                const float4 v = w4[j];
                wn[4 * j] = v.x; wn[4 * j + 1] = v.y; wn[4 * j + 2] = v.z; wn[4 * j + 3] = v.w;
            }
#pragma unroll
            for (int r = 0; r < DOWN_ROWS; ++r) {
                const uint4 a = reinterpret_cast<const uint4*>(q[r] + col0)[0];
                const uint4 b = reinterpret_cast<const uint4*>(q[r] + col0)[1];
                const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int i = 0; i < G8; ++i) wq[r][i] = s8(w[i >> 2], i & 3) * wn[i];
                sc[r] = f16f(s[r][g]);
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T) {
                const float4* x4 = reinterpret_cast<const float4*>(src_of(p, t) + col0);
                float d[DOWN_ROWS];
#pragma unroll
                for (int r = 0; r < DOWN_ROWS; ++r) d[r] = 0.0f;
#pragma unroll
                for (int j = 0; j < G8 / 4; ++j) {
                    const float4 v = x4[j];
#pragma unroll
                    for (int r = 0; r < DOWN_ROWS; ++r) {
                        d[r] = fmaf(wq[r][4 * j], v.x, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 1], v.y, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 2], v.z, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 3], v.w, d[r]);
                    }
                }
                const float rs = p.rs[t][c];
#pragma unroll
                for (int r = 0; r < DOWN_ROWS; ++r) acc[r][t] = fmaf(sc[r] * rs, d[r], acc[r][t]);
            }
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T) {
                float v = acc[r][t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) red[warp][r][t] = v;
            }
        }
    __syncthreads();
    if (threadIdx.x < DOWN_ROWS * MT) {
        const int r = threadIdx.x / MT, t = threadIdx.x % MT, k = blk * DOWN_ROWS + r;
        if (t < p.T && k < nrows) {
            float v = 0.0f;
            for (int w = 0; w < (int) (blockDim.x >> 5); ++w) v += red[w][r][t];
            if (k < p.lr) {
                const float x = v / (float) p.hc;
                p.lo[t][k] = x / (1.0f + expf(-x));
            } else {
                p.inj_out[t][k - p.lr] = v;
            }
        }
    }
}
__global__ void __launch_bounds__(DOWN_THREADS) hc8_down_kernel(Hc8Gr p) { hc8_down(p, blockIdx.x); }

// one warp per output column d: the hc rows c*n + d, lo staged in shared memory; a lane takes 4-value chunks
__device__ void hc8_up(const Hc8Gr& p, int blk) {
    __shared__ __align__(16) float slo[MT * MAX_LR];
    const int lr = p.lr;
    for (int i = threadIdx.x; i < p.T * lr; i += blockDim.x) slo[i] = p.lo[i / lr][i % lr];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d = blk * (UP_THREADS / 32) + warp;
    if (d >= p.n) return;
    const int nch = lr / 4;   // chunks of 4 per row
    float part[MAX_HC][MT];
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
        for (int t = 0; t < MT; ++t) part[c][t] = 0.0f;
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) {
        if (c < p.hc) {
            const size_t row = (size_t) c * p.n + d;
            const uint32_t* qr = reinterpret_cast<const uint32_t*>(p.qu + row * lr);
            const uint16_t* sr = p.su + row * p.su_row;
#pragma unroll
            for (int j = 0; j < MAX_LR / 128; ++j) {
                const int ch = lane + 32 * j;
                if (ch < nch) {
                    const uint32_t w = qr[ch];
                    const float sc = f16f(sr[ch / (G8 / 4)]);
                    const float q0 = s8(w, 0), q1 = s8(w, 1), q2 = s8(w, 2), q3 = s8(w, 3);
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        if (t < p.T) {
                            const float4 l = *reinterpret_cast<const float4*>(slo + t * lr + 4 * ch);
                            float v = q0 * l.x;
                            v = fmaf(q1, l.y, v);
                            v = fmaf(q2, l.z, v);
                            v = fmaf(q3, l.w, v);
                            part[c][t] = fmaf(sc, v, part[c][t]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
        for (int t = 0; t < MT; ++t)
            if (c < p.hc && t < p.T)
                for (int o = 16; o > 0; o >>= 1) part[c][t] += __shfl_xor_sync(0xffffffffu, part[c][t], o);
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < p.T && lane == t) {
            const float* src = src_of(p, t);
            float m = 0.0f;
#pragma unroll
            for (int c = 0; c < MAX_HC; ++c) {
                if (c < p.hc) {
                    const size_t i = (size_t) c * p.n + d;
                    const float xn = src[i] * p.w_norm[i] * p.rs[t][c];
                    m = fmaf(xn, 1.0f / (1.0f + expf(-part[c][t])), m);
                }
            }
            p.mixed[t][d] = m / (float) p.hc;
        }
    }
}
__global__ void __launch_bounds__(UP_THREADS) hc8_up_kernel(Hc8Gr p) { hc8_up(p, blockIdx.x); }


// ---- V100: the down read in column slices
constexpr int SK_COLS = 128;                    // columns per block (a slice stays within one stream: n % 128 == 0)
constexpr int SK_THREADS = 512;
constexpr int SK_PADG = 20;                     // one group of 16 columns every 20 floats: 8 distinct banks
constexpr int SK_PADW = SK_COLS / 16 * SK_PADG;
constexpr int SK_WARPS = SK_THREADS / 32;
constexpr int SK_AHEAD = 6;                     // groups of 4 rows loaded ahead per warp
constexpr int SK_MAX_S = 128;                   // slices at most (D <= 16384)
constexpr int SK_ROWS = MAX_LR + MAX_HC;
__device__ float g_sk_part[SK_MAX_S * MT * SK_ROWS];

__device__ __forceinline__ void sk_row(const Hc8Gr& p, int r, int D, const int8_t*& q, const uint16_t*& s) {
    if (r < p.lr) { q = p.qd + (size_t) r * D; s = p.sd + (size_t) r * p.sd_row; }
    else { q = p.qi + (size_t) (r - p.lr) * D; s = p.si + (size_t) (r - p.lr) * p.si_row; }
}

// 8 threads per row (16 columns each, one uint4 of weights), 4 rows per warp at a time: a row's sum takes 3 shuffles.
// One kernel per token count NT (fully unrolled), the weights converted once per row, two accumulators per token (a
// kernel generic in the token count measured 54% of its stalls on execution dependencies, at 23% occupancy). The slice
// of activations sits in shared memory in groups of 16 columns spaced 20 floats apart (not 16), so the 8 threads of a
// row see no bank conflict (the conflicts measured 3.7 us per token); 512 threads (no register spill).
template <int NT>
__global__ void __launch_bounds__(SK_THREADS) hc8_down_sk_kernel(Hc8Gr p) {
    __shared__ __align__(16) float xs[NT][SK_PADW];
    const int sl = blockIdx.x, k0 = sl * SK_COLS, c = k0 / p.n, D = p.n * p.hc, nrows = p.lr + p.ninj;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, sub = lane & 7, rq = lane >> 3;
    const int nq = (nrows + 3) / 4, g = (k0 + 16 * sub) / G8;
    // ALL the thread's weights load before the slice of activations (one pass: nrows <= 4 * SK_WARPS * SK_AHEAD), so
    // that the two memory waits overlap
    uint4 w[SK_AHEAD];
    float sf[SK_AHEAD];
#pragma unroll
    for (int a = 0; a < SK_AHEAD; ++a) {
        const int r = 4 * (warp + a * SK_WARPS) + rq;
        w[a] = make_uint4(0u, 0u, 0u, 0u); sf[a] = 0.0f;
        if (r < nrows) {
            const int8_t* q; const uint16_t* s;
            sk_row(p, r, D, q, s);
            w[a] = *reinterpret_cast<const uint4*>(q + k0 + 16 * sub);
            sf[a] = f16f(s[g]);
        }
    }
    for (int i = threadIdx.x; i < NT * SK_COLS; i += blockDim.x) {
        const int t = i / SK_COLS, j = i % SK_COLS;
        xs[t][(j >> 4) * SK_PADG + (j & 15)] = src_of(p, t)[k0 + j] * p.w_norm[k0 + j] * p.rs[t][c];
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < SK_AHEAD; ++a) {
        const int qd = warp + a * SK_WARPS, r = 4 * qd + rq;
        if (qd >= nq) break;
        const uint32_t wv[4] = {w[a].x, w[a].y, w[a].z, w[a].w};
        float wf[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = s8(wv[j >> 2], j & 3);
        float v[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(&xs[t][SK_PADG * sub]);
            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const float4 xa = x4[j], xb = x4[j + 1];
                d0 = fmaf(wf[4 * j], xa.x, d0);
                d1 = fmaf(wf[4 * j + 4], xb.x, d1);
                d0 = fmaf(wf[4 * j + 1], xa.y, d0);
                d1 = fmaf(wf[4 * j + 5], xb.y, d1);
                d0 = fmaf(wf[4 * j + 2], xa.z, d0);
                d1 = fmaf(wf[4 * j + 6], xb.z, d1);
                d0 = fmaf(wf[4 * j + 3], xa.w, d0);
                d1 = fmaf(wf[4 * j + 7], xb.w, d1);
            }
            v[t] = sf[a] * (d0 + d1);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) v[t] += __shfl_xor_sync(0xffffffffu, v[t], o);
            if (sub == t && r < nrows) g_sk_part[((size_t) sl * MT + t) * SK_ROWS + r] = v[t];
        }
    }
}

// ---- up on V100: 16 outputs d per block; the weights of the 4 streams (rows c*n + d, lr = 320 bytes) copied at once into
// shared memory (a stride of 81 words: no bank conflict), the scales and lo too; warp c, lane (d, half of K): a whole
// output per thread with no shuffle, the two halves joined by one shuffle per token; then mixed as in hc8_up.
constexpr int UV_D = 16;
constexpr int UV_LR = 320;
constexpr int UV_THREADS = 32 * MAX_HC;
constexpr int UV_WS = UV_LR / 4 + 1;            // words per row in shared memory (odd)
constexpr int UV_SS = UV_LR / G8 + 1;
template <int NT>
__global__ void __launch_bounds__(UV_THREADS) hc8_up_v_kernel(Hc8Gr p) {
    __shared__ uint32_t sw[MAX_HC * UV_D][UV_WS];
    __shared__ float ssc[MAX_HC * UV_D][UV_SS];
    __shared__ __align__(16) float slo[NT][UV_LR];
    __shared__ float pr[MAX_HC][NT][UV_D];
    const int d0 = blockIdx.x * UV_D, n = p.n, nrow = p.hc * UV_D;
    // A thread issues all its loads first (into registers), then stores them to shared memory: copying one load then one
    // store at a time measured flat at about 30 us
    constexpr int U4 = UV_LR / 16;                                  // uint4 per weight row
    constexpr int NW = MAX_HC * UV_D * U4 / UV_THREADS;             // weight uint4 per thread
    constexpr int NS = (MAX_HC * UV_D * (UV_LR / G8) + UV_THREADS - 1) / UV_THREADS;
    constexpr int NL = (MT * UV_LR / 4 + UV_THREADS - 1) / UV_THREADS;
    uint4 wr[NW];
    uint16_t sr[NS];
    float4 lr4[NL];
#pragma unroll
    for (int k = 0; k < NW; ++k) {
        const int idx = threadIdx.x + k * UV_THREADS, rr = idx / U4, wj = idx % U4, c = rr / UV_D, i = rr % UV_D;
        wr[k] = rr < nrow ? reinterpret_cast<const uint4*>(p.qu + ((size_t) c * n + d0 + i) * UV_LR)[wj] : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int k = 0; k < NS; ++k) {
        const int idx = threadIdx.x + k * UV_THREADS, rr = idx / (UV_LR / G8), j = idx % (UV_LR / G8), c = rr / UV_D, i = rr % UV_D;
        sr[k] = rr < nrow ? p.su[((size_t) c * n + d0 + i) * p.su_row + j] : (uint16_t) 0;
    }
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int idx = threadIdx.x + k * UV_THREADS, t = idx / (UV_LR / 4), j = idx % (UV_LR / 4);
        lr4[k] = t < NT ? reinterpret_cast<const float4*>(p.lo[t])[j] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int k = 0; k < NW; ++k) {
        const int idx = threadIdx.x + k * UV_THREADS, rr = idx / U4, wj = idx % U4;
        if (rr < nrow) {
            sw[rr][4 * wj] = wr[k].x; sw[rr][4 * wj + 1] = wr[k].y; sw[rr][4 * wj + 2] = wr[k].z; sw[rr][4 * wj + 3] = wr[k].w;
        }
    }
#pragma unroll
    for (int k = 0; k < NS; ++k) {
        const int idx = threadIdx.x + k * UV_THREADS, rr = idx / (UV_LR / G8), j = idx % (UV_LR / G8);
        if (rr < nrow) ssc[rr][j] = f16f(sr[k]);
    }
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int idx = threadIdx.x + k * UV_THREADS, t = idx / (UV_LR / 4), j = idx % (UV_LR / 4);
        if (t < NT) *reinterpret_cast<float4*>(&slo[t][4 * j]) = lr4[k];
    }
    __syncthreads();
    const int c = threadIdx.x >> 5, lane = threadIdx.x & 31, i = lane & (UV_D - 1), h = lane >> 4;
    if (c < p.hc) {
        const int rr = c * UV_D + i, kb = h * (UV_LR / 2);
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        for (int k = kb; k < kb + UV_LR / 2; k += G8) {
            float gs[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) gs[t] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < G8; kk += 4) {
                const uint32_t w = sw[rr][(k + kk) / 4];
                const float q0 = s8(w, 0), q1 = s8(w, 1), q2 = s8(w, 2), q3 = s8(w, 3);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float4 l = *reinterpret_cast<const float4*>(&slo[t][k + kk]);
                    float v = q0 * l.x;
                    v = fmaf(q1, l.y, v);
                    v = fmaf(q2, l.z, v);
                    v = fmaf(q3, l.w, v);
                    gs[t] += v;
                }
            }
            const float sc = ssc[rr][k / G8];
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = fmaf(sc, gs[t], acc[t]);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 16);   // half 0 + half 1, the same order for both
            if (h == 0) pr[c][t][i] = acc[t];
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < NT * UV_D; idx += blockDim.x) {
        const int t = idx / UV_D, ii = idx % UV_D, d = d0 + ii;
        if (d >= n) continue;
        const float* src = src_of(p, t);
        float m = 0.0f;
        for (int cc = 0; cc < p.hc; ++cc) {
            const size_t x = (size_t) cc * n + d;
            const float xn = src[x] * p.w_norm[x] * p.rs[t][cc];
            m = fmaf(xn, 1.0f / (1.0f + expf(-pr[cc][t][ii])), m);
        }
        p.mixed[t][d] = m / (float) p.hc;
    }
}
template <int NT> void uv_launch(const Hc8Gr& p, cudaStream_t st) {
    hc8_up_v_kernel<NT><<<(unsigned) ((p.n + UV_D - 1) / UV_D), UV_THREADS, 0, st>>>(p);
}
void uv_up(const Hc8Gr& p, cudaStream_t st) {
    switch (p.T) {
        case 1: uv_launch<1>(p, st); break;
        case 2: uv_launch<2>(p, st); break;
        case 3: uv_launch<3>(p, st); break;
        case 4: uv_launch<4>(p, st); break;
        case 5: uv_launch<5>(p, st); break;
        case 6: uv_launch<6>(p, st); break;
        case 7: uv_launch<7>(p, st); break;
        default: uv_launch<8>(p, st); break;
    }
}

template <int NT> void sk_launch(const Hc8Gr& p, int ns, cudaStream_t st) { hc8_down_sk_kernel<NT><<<(unsigned) ns, SK_THREADS, 0, st>>>(p); }
void sk_down(const Hc8Gr& p, int ns, cudaStream_t st) {
    switch (p.T) {
        case 1: sk_launch<1>(p, ns, st); break;
        case 2: sk_launch<2>(p, ns, st); break;
        case 3: sk_launch<3>(p, ns, st); break;
        case 4: sk_launch<4>(p, ns, st); break;
        case 5: sk_launch<5>(p, ns, st); break;
        case 6: sk_launch<6>(p, ns, st); break;
        case 7: sk_launch<7>(p, ns, st); break;
        default: sk_launch<8>(p, ns, st); break;
    }
}

__global__ void hc8_sk_reduce_kernel(Hc8Gr p, int nslices) {
    const int t = blockIdx.y, r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= p.lr + p.ninj) return;
    float v = 0.0f;
    for (int sl = 0; sl < nslices; ++sl) v += g_sk_part[((size_t) sl * MT + t) * SK_ROWS + r];   // fixed order
    if (r < p.lr) {
        const float x = v / (float) p.hc;
        p.lo[t][r] = x / (1.0f + expf(-x));
    } else {
        p.inj_out[t][r - p.lr] = v;
    }
}

// the current card takes the sliced read: compute capability < 8, or BASALT_HC8_SK=1 (=0: never)
bool hc8_sk_on() {
    static int forced = -2;
    if (forced == -2) {
        const char* e = std::getenv("BASALT_HC8_SK");
        forced = (e && *e) ? (std::atoi(e) != 0 ? 1 : 0) : -1;
    }
    if (forced >= 0) return forced == 1;
    static int known[16] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { (void) cudaGetLastError(); return false; }
    if (known[dev] == 0) {
        int major = 0;
        const bool q = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        if (!q) (void) cudaGetLastError();
        known[dev] = q && major < 8 ? 1 : 2;
    }
    return known[dev] == 1;
}

// ---- V100: the read in three kernels. Measured on the sliced read above (nvprof, counters): four kernels at 6-24%
// occupancy that wait on memory, ~43 us for ~7 MB of weights.
//   hc8_down4b_kernel: the norm folded into the slice (writes R', the slice's sum of squares, products on R' * w_norm)
//   hc8_red4b_kernel:  rs per stream, then lo and the injection (the sum of the slices, each times its stream's rs)
//   hc8_up4b_kernel:   4 threads per q_up row, 16 outputs d per block (the 4 streams), then mixed as in hc8_up
// Every token's values come from the same operations in the same order whatever the token count.
constexpr int V4_COLS = 128;                      // columns per slice (a slice stays within one stream)
constexpr int V4_DT = 672;                        // down kernel threads: 21 warps (4 passes of 4 rows cover 336 rows)
constexpr int V4_DROWS = V4_DT / 2;               // rows of [q_down; q_inject] at most
constexpr int V4_RT = 256;                        // sum kernel threads: 8 warps x 32 rows
constexpr int V4_RW = V4_RT / 32;
constexpr int V4_SPW = (SK_MAX_S + V4_RW - 1) / V4_RW;   // slices per warp at most
constexpr int V4_UD = 16;                         // outputs d per block of the up kernel
constexpr int V4_UT = 4 * MAX_HC * V4_UD;         // 256 threads: 4 per row
constexpr int V4_LR = 320;
constexpr int V4_LRP = V4_LR + V4_LR / 32 * 4;    // lo in shared memory: a 4-float offset every 32
__device__ float g_v4_ssq[SK_MAX_S * MT];         // sums of squares [slice][token]

// 16 8-bit integers to float without I2F: the bits of 2^23 + (q ^ 0x80), minus 2^23 + 128 (exact)
__device__ __forceinline__ void v4_cvt16(const uint4 w, float* f) {
    const uint32_t v[4] = {w.x ^ 0x80808080u, w.y ^ 0x80808080u, w.z ^ 0x80808080u, w.w ^ 0x80808080u};
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            f[4 * k + j] = __int_as_float((int) __byte_perm(v[k], 0x4B000000u, 0x7440u | (unsigned) j)) - 8388736.0f;
}

// 16 products w . x in two FMA chains (x in shared memory, 16-byte aligned)
__device__ __forceinline__ float v4_dot16(const float* wf, const float* x) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
        const float4 xa = x4[e], xb = x4[e + 1];
        d0 = fmaf(wf[4 * e], xa.x, d0);
        d1 = fmaf(wf[4 * e + 4], xb.x, d1);
        d0 = fmaf(wf[4 * e + 1], xa.y, d0);
        d1 = fmaf(wf[4 * e + 5], xb.y, d1);
        d0 = fmaf(wf[4 * e + 2], xa.z, d0);
        d1 = fmaf(wf[4 * e + 6], xb.z, d1);
        d0 = fmaf(wf[4 * e + 3], xa.w, d0);
        d1 = fmaf(wf[4 * e + 7], xb.w, d1);
    }
    return d0 + d1;
}

// One slice of 128 columns per block; 8 threads per row, one uint4 each (4 whole 128-byte lines per instruction), 4
// passes of 4 rows per warp (with 2 threads per row the kernel measured 31% of its stalls on the memory queue: 16 cache
// lines per instruction). What warp t < NT prepares (R, bo, inj, w_norm) is loaded BEFORE the weights (otherwise these
// small loads wait behind the 3 MB of weights).
constexpr int V4_PADG = 20;                       // one group of 16 columns every 20 floats: 8 distinct banks
constexpr int V4_PADW = V4_COLS / 16 * V4_PADG;
constexpr int V4_DW = V4_DT / 32;                 // 21 warps
constexpr int V4_DA = 4;                          // passes: 4 x 4 rows x 21 warps = 336 rows
template <int NT>
__global__ void __launch_bounds__(V4_DT, 1) hc8_down4b_kernel(Hc8Gr p) {
    __shared__ __align__(16) float xs[NT][V4_PADW];
    const int sl = blockIdx.x, k0 = sl * V4_COLS, n = p.n, c = k0 / n, D = n * p.hc, nrows = p.lr + p.ninj;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sub = lane & 7, rq = lane >> 3;
    const bool stage = warp < NT;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b = v, wn = v;
    float ij = 0.0f;
    if (stage) {
        const int t = warp, j = 4 * lane;
        v = *reinterpret_cast<const float4*>(p.R[t] + k0 + j);
        wn = *reinterpret_cast<const float4*>(p.w_norm + k0 + j);
        if (p.apply) {
            b = *reinterpret_cast<const float4*>(p.bo[t] + (k0 - c * n) + j);
            ij = p.inj_prev[t][c];
        }
    }
    // Branch-free loads (a thread without a row reads a valid one), converted after the barrier: with one load per branch
    // and its first use right behind it, the machine code issued the 4 loads one after the other
    uint4 w[V4_DA];
    uint16_t sh[V4_DA];
#pragma unroll
    for (int a = 0; a < V4_DA; ++a) {
        const int r = min(4 * (warp + V4_DW * a) + rq, nrows - 1);
        const bool inj = r >= p.lr;
        const int8_t* q = inj ? p.qi + (size_t) (r - p.lr) * D : p.qd + (size_t) r * D;
        const uint16_t* s = inj ? p.si + (size_t) (r - p.lr) * p.si_row : p.sd + (size_t) r * p.sd_row;
        w[a] = reinterpret_cast<const uint4*>(q + k0)[sub];
        sh[a] = s[k0 / G8 + (sub >> 1)];
    }
    if (stage) {   // R' = R + bo * 2 sigmoid(inj / hc) (as in hc8_norm), its sum of squares, R' * w_norm into shared memory
        const int t = warp, j = 4 * lane;
        if (p.apply) {
            const float wa = 2.0f / (1.0f + expf(-ij / (float) p.hc));
            v.x = fmaf(b.x, wa, v.x);
            v.y = fmaf(b.y, wa, v.y);
            v.z = fmaf(b.z, wa, v.z);
            v.w = fmaf(b.w, wa, v.w);
            *reinterpret_cast<float4*>(p.R_out[t] + k0 + j) = v;
        }
        float ss = 0.0f;
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) g_v4_ssq[sl * MT + t] = ss;
        *reinterpret_cast<float4*>(&xs[t][(j >> 4) * V4_PADG + (j & 15)]) =
            make_float4(v.x * wn.x, v.y * wn.y, v.z * wn.z, v.w * wn.w);
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < V4_DA; ++a) {
        if (4 * (warp + V4_DW * a) >= nrows) break;   // the same decision for the whole warp
        const int r = 4 * (warp + V4_DW * a) + rq;
        float wf[16];
        v4_cvt16(w[a], wf);
        float vt[NT];
        const float sfa = f16f(sh[a]);
#pragma unroll
        for (int t = 0; t < NT; ++t) vt[t] = sfa * v4_dot16(wf, &xs[t][V4_PADG * sub]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) vt[t] += __shfl_xor_sync(0xffffffffu, vt[t], o);   // the 8 threads of the row
            if (sub == t && r < nrows) g_sk_part[((size_t) sl * MT + t) * SK_ROWS + r] = vt[t];
        }
    }
}

// Qwen4 Volta down kernel (lr == 256, ns == 64): 256 threads (8 warps), 2 passes of 4 rows/warp, 52 rows/CTA along
// blockIdx.y (rb = 5 for nrows = 260 -> 64 * 5 = 320 CTAs = 4.00 CTAs/SM on V100).  Only blockIdx.y == 0 writes
// g_v4_ssq; p.R_out is written by hc8_red4b_kernel<8, true> after this grid finishes so in-place R_out == R is
// race-free across blockIdx.y.  Bitwise identical to hc8_down4b_kernel.
constexpr int V4_D256_ROWS = 52;
template <int NT>
__global__ void __launch_bounds__(256, 4) hc8_down4b_256_kernel(Hc8Gr p) {
    __shared__ __align__(16) float xs[NT][V4_PADW];
    const int sl = blockIdx.x, k0 = sl * V4_COLS, n = p.n, c = k0 / n, D = n * p.hc, nrows = p.lr + p.ninj;
    const int r0 = blockIdx.y * V4_D256_ROWS, count = min(V4_D256_ROWS, nrows - r0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sub = lane & 7, rq = lane >> 3;
    const bool stage = warp < NT;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b = v, wn = v;
    float ij = 0.0f;
    if (stage) {
        const int t = warp, j = 4 * lane;
        v = *reinterpret_cast<const float4*>(p.R[t] + k0 + j);
        wn = *reinterpret_cast<const float4*>(p.w_norm + k0 + j);
        if (p.apply) {
            b = *reinterpret_cast<const float4*>(p.bo[t] + (k0 - c * n) + j);
            ij = p.inj_prev[t][c];
        }
    }
    uint4 w[2];
    uint16_t sh[2];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        w[a] = make_uint4(0u, 0u, 0u, 0u);
        sh[a] = 0u;
        const int lb = 4 * (warp + 8 * a);
        if (lb < count) {   // warp-uniform guard: zero wasted HBM loads for inactive warps
            const int r = min(r0 + lb + rq, nrows - 1);
            const bool inj = r >= p.lr;
            const int8_t* q = inj ? p.qi + (size_t) (r - p.lr) * D : p.qd + (size_t) r * D;
            const uint16_t* s = inj ? p.si + (size_t) (r - p.lr) * p.si_row : p.sd + (size_t) r * p.sd_row;
            w[a] = __ldcs(&reinterpret_cast<const uint4*>(q + k0)[sub]);
            sh[a] = __ldcs((const unsigned short*) &s[k0 / G8 + (sub >> 1)]);
        }
    }
    if (stage) {
        const int t = warp, j = 4 * lane;
        if (p.apply) {
            const float wa = 2.0f / (1.0f + expf(-ij / (float) p.hc));
            v.x = fmaf(b.x, wa, v.x);
            v.y = fmaf(b.y, wa, v.y);
            v.z = fmaf(b.z, wa, v.z);
            v.w = fmaf(b.w, wa, v.w);
        }
        if (blockIdx.y == 0) {
            float ss = 0.0f;
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (lane == 0) g_v4_ssq[sl * MT + t] = ss;
        }
        *reinterpret_cast<float4*>(&xs[t][(j >> 4) * V4_PADG + (j & 15)]) =
            make_float4(v.x * wn.x, v.y * wn.y, v.z * wn.z, v.w * wn.w);
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int lb = 4 * (warp + 8 * a);
        if (lb >= count) break;
        const int r = r0 + lb + rq;
        float wf[16];
        v4_cvt16(w[a], wf);
        float vt[NT];
        const float sfa = f16f(sh[a]);
#pragma unroll
        for (int t = 0; t < NT; ++t) vt[t] = sfa * v4_dot16(wf, &xs[t][V4_PADG * sub]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) vt[t] += __shfl_xor_sync(0xffffffffu, vt[t], o);
            if (sub == t && r < r0 + count) g_sk_part[((size_t) sl * MT + t) * SK_ROWS + r] = vt[t];
        }
    }
}

// ---------------------------------------------------------------- BASALT_HC8_DP4A: int8 activations + __dp4a
// The down and up kernels above convert every weight byte to FP32 (v4_cvt16) and run 16 scalar FMAs.  Here each
// 16-column group of the activation (R * w_norm in down, lo in up) is quantized to signed int8 with its own absmax
// scale (amax / 127) and the signed int8 weight group is dotted with four __dp4a instructions.  ssq, rs, R_out and
// mixed stay FP32.  Approximate (8-bit activations per 16 values), not bit-exact.
__device__ __forceinline__ int hc8_pack_s8(float x0, float x1, float x2, float x3, float inv) {
    const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(x0 * inv);
    const uint32_t b1 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(x1 * inv);
    const uint32_t b2 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(x2 * inv);
    const uint32_t b3 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(x3 * inv);
    return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

template <int NT>
__global__ void __launch_bounds__(256, 4) hc8_down4b_256_dp4a_kernel(Hc8Gr p) {
    __shared__ __align__(16) int4 xq[NT][8];
    __shared__ float xd[NT][8];
    const int sl = blockIdx.x, k0 = sl * V4_COLS, n = p.n, c = k0 / n, D = n * p.hc, nrows = p.lr + p.ninj;
    const int r0 = blockIdx.y * V4_D256_ROWS, count = min(V4_D256_ROWS, nrows - r0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sub = lane & 7, rq = lane >> 3;
    const bool stage = warp < NT;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b = v, wn = v;
    float ij = 0.0f;
    if (stage) {
        const int t = warp, j = 4 * lane;
        v = *reinterpret_cast<const float4*>(p.R[t] + k0 + j);
        wn = *reinterpret_cast<const float4*>(p.w_norm + k0 + j);
        if (p.apply) {
            b = *reinterpret_cast<const float4*>(p.bo[t] + (k0 - c * n) + j);
            ij = p.inj_prev[t][c];
        }
    }
    uint4 w[2];
    uint16_t sh[2];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        w[a] = make_uint4(0u, 0u, 0u, 0u);
        sh[a] = 0u;
        const int lb = 4 * (warp + 8 * a);
        if (lb < count) {
            const int r = min(r0 + lb + rq, nrows - 1);
            const bool inj = r >= p.lr;
            const int8_t* q = inj ? p.qi + (size_t) (r - p.lr) * D : p.qd + (size_t) r * D;
            const uint16_t* s = inj ? p.si + (size_t) (r - p.lr) * p.si_row : p.sd + (size_t) r * p.sd_row;
            w[a] = __ldcs(&reinterpret_cast<const uint4*>(q + k0)[sub]);
            sh[a] = __ldcs((const unsigned short*) &s[k0 / G8 + (sub >> 1)]);
        }
    }
    if (stage) {
        const int t = warp, j = 4 * lane;
        if (p.apply) {
            const float wa = 2.0f / (1.0f + expf(-ij / (float) p.hc));
            v.x = fmaf(b.x, wa, v.x);
            v.y = fmaf(b.y, wa, v.y);
            v.z = fmaf(b.z, wa, v.z);
            v.w = fmaf(b.w, wa, v.w);
        }
        if (blockIdx.y == 0) {
            float ss = 0.0f;
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (lane == 0) g_v4_ssq[sl * MT + t] = ss;
        }
        const float y0 = v.x * wn.x, y1 = v.y * wn.y, y2 = v.z * wn.z, y3 = v.w * wn.w;
        float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int g = lane >> 2;
        ((int*) &xq[t][g])[lane & 3] = hc8_pack_s8(y0, y1, y2, y3, inv);
        if ((lane & 3) == 0) xd[t][g] = amax * (1.0f / 127.0f);
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int lb = 4 * (warp + 8 * a);
        if (lb >= count) break;
        const int r = r0 + lb + rq;
        float vt[NT];
        const float sfa = f16f(sh[a]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int4 xv = xq[t][sub];
            int acc = 0;
            acc = __dp4a((int) w[a].x, xv.x, acc);
            acc = __dp4a((int) w[a].y, xv.y, acc);
            acc = __dp4a((int) w[a].z, xv.z, acc);
            acc = __dp4a((int) w[a].w, xv.w, acc);
            vt[t] = (sfa * xd[t][sub]) * (float) acc;
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) vt[t] += __shfl_xor_sync(0xffffffffu, vt[t], o);
            if (sub == t && r < r0 + count) g_sk_part[((size_t) sl * MT + t) * SK_ROWS + r] = vt[t];
        }
    }
}

// block (32 rows, token t): warp w sums the slices [w * per, (w + 1) * per) of its row, loaded at once; warps c < hc
// compute the rs of stream c. The sums of squares are loaded first, and each slice's stream is tracked without a division.
// APPLY_ROUT: when true (used with hc8_down4b_256_kernel), also writes R_out = R + bo * 2 sigmoid(inj / hc) in-place-safe.
template <int SPW, bool APPLY_ROUT = false>
__global__ void __launch_bounds__(V4_RT) hc8_red4b_kernel(Hc8Gr p, int nslices) {
    __shared__ float rs_s[MAX_HC];
    __shared__ float pw[V4_RW][32];
    const int t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 32 + lane;
    const int nrows = p.lr + p.ninj, spc = p.n / V4_COLS, per = (nslices + V4_RW - 1) / V4_RW;
    const int s0 = warp * per, s1 = min(s0 + per, nslices);
    float sq = 0.0f;
    const bool rsw = warp < p.hc;
    if (rsw)
        for (int k = lane; k < spc; k += 32) sq += g_v4_ssq[(warp * spc + k) * MT + t];
    float part[SPW];
#pragma unroll
    for (int k = 0; k < SPW; ++k)
        part[k] = (s0 + k < s1 && r < nrows) ? g_sk_part[((size_t) (s0 + k) * MT + t) * SK_ROWS + r] : 0.0f;
    if (rsw) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) {
            rs_s[warp] = rsqrtf(sq / (float) p.n + p.eps);
            if (blockIdx.x == 0) p.rs[t][warp] = rs_s[warp];
        }
    }
    __syncthreads();
    int cs = s0 / spc, next = (cs + 1) * spc;          // the stream of slice s0 + k, tracked without a division
    float v = 0.0f;
#pragma unroll
    for (int k = 0; k < SPW; ++k) {
        if (s0 + k >= s1) break;
        if (s0 + k == next) { ++cs; next += spc; }
        v = fmaf(rs_s[cs], part[k], v);
    }
    pw[warp][lane] = v;
    __syncthreads();
    if (warp == 0 && r < nrows) {
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < V4_RW; ++k) tot += pw[k][lane];
        if (r < p.lr) {
            const float x = tot / (float) p.hc;
            p.lo[t][r] = x / (1.0f + expf(-x));
        } else {
            p.inj_out[t][r - p.lr] = tot;
        }
    }
    if constexpr (APPLY_ROUT) {
        if (p.apply) {
            const int n4 = p.n >> 2, d4 = n4 * p.hc;
            const int stride = gridDim.x * V4_RT;
            for (int i4 = blockIdx.x * V4_RT + threadIdx.x; i4 < d4; i4 += stride) {
                const int c = i4 / n4, off4 = i4 - c * n4;
                float4 rv = reinterpret_cast<const float4*>(p.R[t])[i4];
                const float4 bv = reinterpret_cast<const float4*>(p.bo[t])[off4];
                const float wa = 2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc));
                rv.x = fmaf(bv.x, wa, rv.x);
                rv.y = fmaf(bv.y, wa, rv.y);
                rv.z = fmaf(bv.z, wa, rv.z);
                rv.w = fmaf(bv.w, wa, rv.w);
                reinterpret_cast<float4*>(p.R_out[t])[i4] = rv;
            }
        }
    }
}

// 16 outputs d per block; thread (row c * 16 + i, quarter q): the row's uint4 number q + 4m (m = 0..U4N-1), scale group
// (q >> 1) + 2m; then mixed, thread t * 16 + i.  LR is the row length (lr): 320 (the old model) or 256 (Qwen4).
template <int NT, int LR>
__global__ void __launch_bounds__(V4_UT) hc8_up4b_kernel(Hc8Gr p) {
    constexpr int U4N = LR / 64;                    // uint4 per thread-quarter: 5 for lr 320, 4 for lr 256
    constexpr int LRP = LR + LR / 32 * 4;           // lo in shared memory: a 4-float offset every 32
    constexpr int NCH = LR / 4;                     // float4 chunks of a row
    __shared__ __align__(16) float slo[NT][LRP];
    __shared__ float gs[MAX_HC][NT][V4_UD];
    __shared__ float* s_mix[NT];
    const int d0 = blockIdx.x * V4_UD, n = p.n, tid = threadIdx.x;
    const int rr = tid >> 2, q = tid & 3, c = rr / V4_UD, i = rr % V4_UD;
    const bool on = c < p.hc && d0 + i < n;
    // what mixed reads (R', w_norm, rs; thread t * 16 + i: token t, output d0 + i), loaded BEFORE the weights
    const int mt = tid / V4_UD, mi = tid % V4_UD;
    const bool mon = tid < NT * V4_UD && d0 + mi < n;
    float xr[MAX_HC], xw[MAX_HC], xq[MAX_HC];
#pragma unroll
    for (int cc = 0; cc < MAX_HC; ++cc) { xr[cc] = 0.0f; xw[cc] = 0.0f; xq[cc] = 0.0f; }
    if (mon) {
        const float* src = p.apply ? p.R_out[mt] : p.R[mt];
        const float* rsp = p.rs[mt];
#pragma unroll
        for (int cc = 0; cc < MAX_HC; ++cc)
            if (cc < p.hc) {
                const size_t x = (size_t) cc * n + d0 + mi;
                xr[cc] = src[x];
                xw[cc] = p.w_norm[x];
                xq[cc] = rsp[cc];
            }
    }
    uint4 w[U4N];
    uint4 sa = make_uint4(0u, 0u, 0u, 0u), sb = sa;
#pragma unroll
    for (int m = 0; m < U4N; ++m) w[m] = make_uint4(0u, 0u, 0u, 0u);
    if (on) {
        const size_t row = (size_t) c * n + d0 + i;
        const uint4* q4 = reinterpret_cast<const uint4*>(p.qu + row * LR);
#pragma unroll
        for (int m = 0; m < U4N; ++m) w[m] = q4[q + 4 * m];
        const uint4* s4 = reinterpret_cast<const uint4*>(p.su + row * p.su_row);
        sa = s4[0];
        if constexpr (U4N > 4) sb = s4[1];   // lr 256 has 8 scales = one uint4, lr 320 has 10
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (tid == t) s_mix[t] = p.mixed[t];
    {
        float4 lv[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            lv[t] = tid < NCH ? reinterpret_cast<const float4*>(p.lo[t])[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < NCH) {
            const int a = 4 * tid;
#pragma unroll
            for (int t = 0; t < NT; ++t) *reinterpret_cast<float4*>(&slo[t][a + 4 * (a >> 5)]) = lv[t];
        }
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    uint32_t scw[U4N];
    scw[0] = sa.x; scw[1] = sa.y; scw[2] = sa.z; scw[3] = sa.w;
    if constexpr (U4N > 4) scw[4] = sb.x;   // word m: groups 2m and 2m + 1
#pragma unroll
    for (int m = 0; m < U4N; ++m) {
        float wf[16];
        v4_cvt16(w[m], wf);
        const float sc = f16f((uint16_t) (scw[m] >> (16 * (q >> 1))));
        const int a = 16 * (q + 4 * m), ap = a + 4 * (a >> 5);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(sc, v4_dot16(wf, &slo[t][ap]), acc[t]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {   // the four quarters: every thread ends with the same bits
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 1);
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 2);
    }
    if (q == 0 && on)
#pragma unroll
        for (int t = 0; t < NT; ++t) gs[c][t][i] = 1.0f / (1.0f + expf(-acc[t]));
    __syncthreads();
    if (mon) {
        float m = 0.0f;
#pragma unroll
        for (int cc = 0; cc < MAX_HC; ++cc) {
            if (cc < p.hc) {
                const float xn = xr[cc] * xw[cc] * xq[cc];
                m = fmaf(xn, gs[cc][mt][mi], m);
            }
        }
        s_mix[mt][d0 + mi] = m / (float) p.hc;
    }
}

// Qwen4 Volta up kernel (lr == 256): 8 outputs d per CTA, 8 threads/row (8 * 16B = 128B contiguous cache line per
// load, U4N = 2 uint4s + 1 uint32_t scale pair), cooperative lo staging across all 256 threads, <= 64 regs/thread
// (4 CTAs/SM), shfl_xor(1, 2, 4) reduction (100% batch-size invariant T=1 == T=2..8).
constexpr int V4_UD256 = 8;
template <int NT>
__global__ void __launch_bounds__(256, 4) hc8_up4b_256_kernel(Hc8Gr p) {
    constexpr int LR = 256;
    constexpr int LRP = LR + LR / 32 * 4;           // 288 floats: 4-float pad every 32
    constexpr int NCH = LR / 4;                     // 64 float4 chunks per token
    constexpr int NL = (NT * NCH + 255) / 256;      // 1 for NT<=4, 2 for NT=5..8
    __shared__ __align__(16) float slo[NT][LRP];
    __shared__ float gs[MAX_HC][NT][V4_UD256];
    const int d0 = blockIdx.x * V4_UD256, n = p.n, tid = threadIdx.x;
    const int rr = tid >> 3, q = tid & 7, c = rr >> 3, i = rr & 7;
    const bool on = c < p.hc && d0 + i < n;
    uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w1 = w0;
    uint32_t s_raw = 0u;
    if (on) {
        const size_t row = (size_t) c * n + d0 + i;
        const uint4* q4 = reinterpret_cast<const uint4*>(p.qu + row * LR);
        w0 = __ldcs(&q4[q]);
        w1 = __ldcs(&q4[q + 8]);
        const uint32_t* s2 = reinterpret_cast<const uint32_t*>(p.su + row * p.su_row);
        s_raw = __ldcs(&s2[q & 3]);
    }
    float4 lv[NL];
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int idx = tid + k * 256;
        if (idx < NT * NCH) lv[k] = reinterpret_cast<const float4*>(p.lo[idx >> 6])[idx & 63];
    }
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int idx = tid + k * 256;
        if (idx < NT * NCH) {
            const int t = idx >> 6, a = 4 * (idx & 63);
            *reinterpret_cast<float4*>(&slo[t][a + 4 * (a >> 5)]) = lv[k];
        }
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    {
        const uint32_t sc0_w = __shfl_sync(0xffffffffu, s_raw, q >> 2, 8);
        const uint32_t sc1_w = __shfl_sync(0xffffffffu, s_raw, 2 + (q >> 2), 8);
        const int sh = 16 * ((q >> 1) & 1);
        const float sc0 = f16f((uint16_t) (sc0_w >> sh));
        const float sc1 = f16f((uint16_t) (sc1_w >> sh));
        float wf[16];
        v4_cvt16(w0, wf);
        const int a0 = 16 * q, ap0 = a0 + 4 * (a0 >> 5);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(sc0, v4_dot16(wf, &slo[t][ap0]), acc[t]);
        v4_cvt16(w1, wf);
        const int a1 = 16 * (q + 8), ap1 = a1 + 4 * (a1 >> 5);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(sc1, v4_dot16(wf, &slo[t][ap1]), acc[t]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 1);
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 2);
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 4);
    }
    if (q == 0 && on)
#pragma unroll
        for (int t = 0; t < NT; ++t) gs[c][t][i] = 1.0f / (1.0f + expf(-acc[t]));
    __syncthreads();
    const int mt = tid >> 3, mi = tid & 7;
    if (mt < NT && d0 + mi < n) {
        const float* src = p.apply ? p.R_out[mt] : p.R[mt];
        const float* rsp = p.rs[mt];
        float m = 0.0f;
#pragma unroll
        for (int cc = 0; cc < MAX_HC; ++cc) {
            if (cc < p.hc) {
                const size_t x = (size_t) cc * n + d0 + mi;
                const float xn = src[x] * p.w_norm[x] * rsp[cc];
                m = fmaf(xn, gs[cc][mt][mi], m);
            }
        }
        p.mixed[mt][d0 + mi] = m / (float) p.hc;
    }
}

// BASALT_HC8_DP4A up kernel: lo quantized per 16-value group (int8 + scale), signed-int8 gate weights dotted with
// __dp4a; sigmoid, gs, mixed and the R_out epilogue unchanged (FP32).
template <int NT>
__global__ void __launch_bounds__(256, 4) hc8_up4b_256_dp4a_kernel(Hc8Gr p) {
    constexpr int LR = 256;
    constexpr int NCH = LR / 4;
    constexpr int NL = (NT * NCH + 255) / 256;
    __shared__ __align__(16) int4 xq_lo[NT][16];
    __shared__ float xd_lo[NT][16];
    __shared__ float gs[MAX_HC][NT][V4_UD256];
    const int d0 = blockIdx.x * V4_UD256, n = p.n, tid = threadIdx.x;
    const int rr = tid >> 3, q = tid & 7, c = rr >> 3, i = rr & 7;
    const bool on = c < p.hc && d0 + i < n;
    uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w1 = w0;
    uint32_t s_raw = 0u;
    if (on) {
        const size_t row = (size_t) c * n + d0 + i;
        const uint4* q4 = reinterpret_cast<const uint4*>(p.qu + row * LR);
        w0 = __ldcs(&q4[q]);
        w1 = __ldcs(&q4[q + 8]);
        const uint32_t* s2 = reinterpret_cast<const uint32_t*>(p.su + row * p.su_row);
        s_raw = __ldcs(&s2[q & 3]);
    }
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int idx = tid + k * 256;
        if (idx < NT * 64) {
            const int t = idx >> 6, pos = idx & 63, g = pos >> 2, l4 = pos & 3;
            const float4 lv = reinterpret_cast<const float4*>(p.lo[t])[pos];
            float amax = fmaxf(fmaxf(fabsf(lv.x), fabsf(lv.y)), fmaxf(fabsf(lv.z), fabsf(lv.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            ((int*) &xq_lo[t][g])[l4] = hc8_pack_s8(lv.x, lv.y, lv.z, lv.w, inv);
            if (l4 == 0) xd_lo[t][g] = amax * (1.0f / 127.0f);
        }
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    {
        const uint32_t sc0_w = __shfl_sync(0xffffffffu, s_raw, q >> 2, 8);
        const uint32_t sc1_w = __shfl_sync(0xffffffffu, s_raw, 2 + (q >> 2), 8);
        const int sh = 16 * ((q >> 1) & 1);
        const float sc0 = f16f((uint16_t) (sc0_w >> sh));
        const float sc1 = f16f((uint16_t) (sc1_w >> sh));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int4 lo0 = xq_lo[t][q];
            int a0 = 0;
            a0 = __dp4a((int) w0.x, lo0.x, a0);
            a0 = __dp4a((int) w0.y, lo0.y, a0);
            a0 = __dp4a((int) w0.z, lo0.z, a0);
            a0 = __dp4a((int) w0.w, lo0.w, a0);
            acc[t] = fmaf(sc0 * xd_lo[t][q], (float) a0, acc[t]);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int4 lo1 = xq_lo[t][q + 8];
            int a1 = 0;
            a1 = __dp4a((int) w1.x, lo1.x, a1);
            a1 = __dp4a((int) w1.y, lo1.y, a1);
            a1 = __dp4a((int) w1.z, lo1.z, a1);
            a1 = __dp4a((int) w1.w, lo1.w, a1);
            acc[t] = fmaf(sc1 * xd_lo[t][q + 8], (float) a1, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 1);
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 2);
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 4);
    }
    if (q == 0 && on)
#pragma unroll
        for (int t = 0; t < NT; ++t) gs[c][t][i] = 1.0f / (1.0f + expf(-acc[t]));
    __syncthreads();
    const int mt = tid >> 3, mi = tid & 7;
    if (mt < NT && d0 + mi < n) {
        const float* src = p.apply ? p.R_out[mt] : p.R[mt];
        const float* rsp = p.rs[mt];
        float m = 0.0f;
#pragma unroll
        for (int cc = 0; cc < MAX_HC; ++cc) {
            if (cc < p.hc) {
                const size_t x = (size_t) cc * n + d0 + mi;
                const float xn = src[x] * p.w_norm[x] * rsp[cc];
                m = fmaf(xn, gs[cc][mt][mi], m);
            }
        }
        p.mixed[mt][d0 + mi] = m / (float) p.hc;
    }
}

struct Hc8Q81 { half2 ds; int8_t qs[32]; };   // = Q81Block (native_mmvq.cu)

// The q8_1 quantize of native_quantize_q8_1_kernel in the hc8 TU's (no fast-math) arithmetic: its fast-math
// divisions are written as __fdividef, the rest is the q8_1_finite.hpp contract.
__device__ __forceinline__ int8_t hc8_q81_q(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(__fdividef(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}
__device__ __forceinline__ void hc8_q81_one(const float* __restrict__ x, Hc8Q81* __restrict__ y, int i) {
    const float xi = x[i];
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(__fdividef(amax, 127.0f));
    y[i >> 5].qs[i & 31] = hc8_q81_q(xi, d, amax);
    if ((i & 31) == 0) y[i >> 5].ds = q8_1_ds(d, sum);
}
__global__ void __launch_bounds__(256) hc8_q81_tail_kernel(const float* __restrict__ x, void* __restrict__ y, int n) {
    for (int i = (int) blockIdx.x * 256 + (int) threadIdx.x; i < n; i += (int) gridDim.x * 256)
        hc8_q81_one(x, (Hc8Q81*) y, i);
}

// HC8_COOP: the three 4b read kernels (down4b -> red4b -> up4b) in ONE cooperative grid of 320 CTAs (80 SMs x 4):
// phase 1 = the down4b_256_dp4a body on the 64 x 5 tiles (sl = blockIdx.x % 64, rby = blockIdx.x / 64);
// grid.sync(); phase 2 = the red4b<8,true> tasks (9 x T blocks, block-strided; gx replaces blockIdx.x, 9 = gridDim.x);
// grid.sync(); phase 3 = the up4b_256_dp4a body on blocks 0..n/8-1.  Same arithmetic, same global buffers:
// bit-identical to the 3-kernel sequence, no atomics, no spins.
template <int NT>
__global__ void __launch_bounds__(256, 4) hc8_coop_kernel(Hc8Gr p) {
    {
        __shared__ __align__(16) int4 c_xq[NT][8];
        __shared__ float c_xd[NT][8];
    __shared__ __align__(16) int4 xq[NT][8];
    __shared__ float xd[NT][8];
    const int sl = (int) (blockIdx.x % 64u), rby = (int) (blockIdx.x / 64u);
    const int k0 = sl * V4_COLS, n = p.n, c = k0 / n, D = n * p.hc, nrows = p.lr + p.ninj;
    const int r0 = rby * V4_D256_ROWS, count = min(V4_D256_ROWS, nrows - r0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sub = lane & 7, rq = lane >> 3;
    const bool stage = warp < NT;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b = v, wn = v;
    float ij = 0.0f;
    if (stage) {
        const int t = warp, j = 4 * lane;
        v = *reinterpret_cast<const float4*>(p.R[t] + k0 + j);
        wn = *reinterpret_cast<const float4*>(p.w_norm + k0 + j);
        if (p.apply) {
            b = *reinterpret_cast<const float4*>(p.bo[t] + (k0 - c * n) + j);
            ij = p.inj_prev[t][c];
        }
    }
    uint4 w[2];
    uint16_t sh[2];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        w[a] = make_uint4(0u, 0u, 0u, 0u);
        sh[a] = 0u;
        const int lb = 4 * (warp + 8 * a);
        if (lb < count) {
            const int r = min(r0 + lb + rq, nrows - 1);
            const bool inj = r >= p.lr;
            const int8_t* q = inj ? p.qi + (size_t) (r - p.lr) * D : p.qd + (size_t) r * D;
            const uint16_t* s = inj ? p.si + (size_t) (r - p.lr) * p.si_row : p.sd + (size_t) r * p.sd_row;
            w[a] = __ldcs(&reinterpret_cast<const uint4*>(q + k0)[sub]);
            sh[a] = __ldcs((const unsigned short*) &s[k0 / G8 + (sub >> 1)]);
        }
    }
    if (stage) {
        const int t = warp, j = 4 * lane;
        if (p.apply) {
            const float wa = 2.0f / (1.0f + expf(-ij / (float) p.hc));
            v.x = fmaf(b.x, wa, v.x);
            v.y = fmaf(b.y, wa, v.y);
            v.z = fmaf(b.z, wa, v.z);
            v.w = fmaf(b.w, wa, v.w);
        }
        if (rby == 0) {
            float ss = 0.0f;
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (lane == 0) g_v4_ssq[sl * MT + t] = ss;
        }
        const float y0 = v.x * wn.x, y1 = v.y * wn.y, y2 = v.z * wn.z, y3 = v.w * wn.w;
        float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int g = lane >> 2;
        ((int*) &xq[t][g])[lane & 3] = hc8_pack_s8(y0, y1, y2, y3, inv);
        if ((lane & 3) == 0) xd[t][g] = amax * (1.0f / 127.0f);
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int lb = 4 * (warp + 8 * a);
        if (lb >= count) break;
        const int r = r0 + lb + rq;
        float vt[NT];
        const float sfa = f16f(sh[a]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int4 xv = xq[t][sub];
            int acc = 0;
            acc = __dp4a((int) w[a].x, xv.x, acc);
            acc = __dp4a((int) w[a].y, xv.y, acc);
            acc = __dp4a((int) w[a].z, xv.z, acc);
            acc = __dp4a((int) w[a].w, xv.w, acc);
            vt[t] = (sfa * xd[t][sub]) * (float) acc;
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) vt[t] += __shfl_xor_sync(0xffffffffu, vt[t], o);
            if (sub == t && r < r0 + count) g_sk_part[((size_t) sl * MT + t) * SK_ROWS + r] = vt[t];
        }
    }
    }
    cooperative_groups::this_grid().sync();
    {
        __shared__ float c_rs_s[MAX_HC];
        __shared__ float c_pw[V4_RW][32];
        const int nrblk = (p.lr + p.ninj + 31) / 32;
        const int ntasks = nrblk * p.T;
        for (int it = (int) blockIdx.x; it < ntasks; it += (int) gridDim.x) {
            const int t = it / nrblk, gx = it - t * nrblk;
            const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = gx * 32 + lane;
            const int nrows = p.lr + p.ninj, spc = p.n / V4_COLS, per = (64 + V4_RW - 1) / V4_RW;
            const int s0 = warp * per, s1 = min(s0 + per, 64);
            float sq = 0.0f;
            const bool rsw = warp < p.hc;
            if (rsw)
                for (int k = lane; k < spc; k += 32) sq += g_v4_ssq[(warp * spc + k) * MT + t];
            float part[8];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                part[k] = (s0 + k < s1 && r < nrows) ? g_sk_part[((size_t) (s0 + k) * MT + t) * SK_ROWS + r] : 0.0f;
            if (rsw) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                if (lane == 0) {
                    c_rs_s[warp] = rsqrtf(sq / (float) p.n + p.eps);
                    if (gx == 0) p.rs[t][warp] = c_rs_s[warp];
                }
            }
            __syncthreads();
            int cs = s0 / spc, next = (cs + 1) * spc;
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (s0 + k >= s1) break;
                if (s0 + k == next) { ++cs; next += spc; }
                v = fmaf(c_rs_s[cs], part[k], v);
            }
            c_pw[warp][lane] = v;
            __syncthreads();
            if (warp == 0 && r < nrows) {
                float tot = 0.0f;
#pragma unroll
                for (int k = 0; k < V4_RW; ++k) tot += c_pw[k][lane];
                if (r < p.lr) {
                    const float x = tot / (float) p.hc;
                    p.lo[t][r] = x / (1.0f + expf(-x));
                } else {
                    p.inj_out[t][r - p.lr] = tot;
                }
            }
        }
        // p.apply (R_out) is elementwise: run it on the CTAs that carry no red4b task (they would otherwise just
        // wait at grid.sync #2), striding over all T * d4 float4 items.  R was complete at grid.sync #1.
        if (p.apply && (int) blockIdx.x >= ntasks) {
            const int n4 = p.n >> 2, d4 = n4 * p.hc;
            const long long tot = (long long) p.T * d4;
            const int ib = (int) blockIdx.x - ntasks, nb = (int) gridDim.x - ntasks;
            for (long long j = (long long) ib * V4_RT + threadIdx.x; j < tot; j += (long long) nb * V4_RT) {
                const int t = (int) (j / d4);
                const int i4 = (int) (j - (long long) t * d4);
                const int c = i4 / n4, off4 = i4 - c * n4;
                float4 rv = reinterpret_cast<const float4*>(p.R[t])[i4];
                const float4 bv = reinterpret_cast<const float4*>(p.bo[t])[off4];
                const float wa = 2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc));
                rv.x = fmaf(bv.x, wa, rv.x);
                rv.y = fmaf(bv.y, wa, rv.y);
                rv.z = fmaf(bv.z, wa, rv.z);
                rv.w = fmaf(bv.w, wa, rv.w);
                reinterpret_cast<float4*>(p.R_out[t])[i4] = rv;
            }
        }
    }
    cooperative_groups::this_grid().sync();
    if ((int) blockIdx.x * V4_UD256 < p.n) {
    constexpr int LR = 256;
    constexpr int NCH = LR / 4;
    constexpr int NL = (NT * NCH + 255) / 256;
    __shared__ __align__(16) int4 c_xq_lo[NT][16];
    __shared__ float c_xd_lo[NT][16];
    __shared__ float c_gs[MAX_HC][NT][V4_UD256];
    const int d0 = blockIdx.x * V4_UD256, n = p.n, tid = threadIdx.x;
    const int rr = tid >> 3, q = tid & 7, c = rr >> 3, i = rr & 7;
    const bool on = c < p.hc && d0 + i < n;
    uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w1 = w0;
    uint32_t s_raw = 0u;
    if (on) {
        const size_t row = (size_t) c * n + d0 + i;
        const uint4* q4 = reinterpret_cast<const uint4*>(p.qu + row * LR);
        w0 = __ldcs(&q4[q]);
        w1 = __ldcs(&q4[q + 8]);
        const uint32_t* s2 = reinterpret_cast<const uint32_t*>(p.su + row * p.su_row);
        s_raw = __ldcs(&s2[q & 3]);
    }
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int idx = tid + k * 256;
        if (idx < NT * 64) {
            const int t = idx >> 6, pos = idx & 63, g = pos >> 2, l4 = pos & 3;
            const float4 lv = reinterpret_cast<const float4*>(p.lo[t])[pos];
            float amax = fmaxf(fmaxf(fabsf(lv.x), fabsf(lv.y)), fmaxf(fabsf(lv.z), fabsf(lv.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            ((int*) &c_xq_lo[t][g])[l4] = hc8_pack_s8(lv.x, lv.y, lv.z, lv.w, inv);
            if (l4 == 0) c_xd_lo[t][g] = amax * (1.0f / 127.0f);
        }
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    {
        const uint32_t sc0_w = __shfl_sync(0xffffffffu, s_raw, q >> 2, 8);
        const uint32_t sc1_w = __shfl_sync(0xffffffffu, s_raw, 2 + (q >> 2), 8);
        const int sh = 16 * ((q >> 1) & 1);
        const float sc0 = f16f((uint16_t) (sc0_w >> sh));
        const float sc1 = f16f((uint16_t) (sc1_w >> sh));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int4 lo0 = c_xq_lo[t][q];
            int a0 = 0;
            a0 = __dp4a((int) w0.x, lo0.x, a0);
            a0 = __dp4a((int) w0.y, lo0.y, a0);
            a0 = __dp4a((int) w0.z, lo0.z, a0);
            a0 = __dp4a((int) w0.w, lo0.w, a0);
            acc[t] = fmaf(sc0 * c_xd_lo[t][q], (float) a0, acc[t]);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int4 lo1 = c_xq_lo[t][q + 8];
            int a1 = 0;
            a1 = __dp4a((int) w1.x, lo1.x, a1);
            a1 = __dp4a((int) w1.y, lo1.y, a1);
            a1 = __dp4a((int) w1.z, lo1.z, a1);
            a1 = __dp4a((int) w1.w, lo1.w, a1);
            acc[t] = fmaf(sc1 * c_xd_lo[t][q + 8], (float) a1, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 1);
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 2);
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 4);
    }
    if (q == 0 && on)
#pragma unroll
        for (int t = 0; t < NT; ++t) c_gs[c][t][i] = 1.0f / (1.0f + expf(-acc[t]));
    __syncthreads();
    const int mt = tid >> 3, mi = tid & 7;
    if (mt < NT && d0 + mi < n) {
        const float* src = p.apply ? p.R_out[mt] : p.R[mt];
        const float* rsp = p.rs[mt];
        float m = 0.0f;
#pragma unroll
        for (int cc = 0; cc < MAX_HC; ++cc) {
            if (cc < p.hc) {
                const size_t x = (size_t) cc * n + d0 + mi;
                const float xn = src[x] * p.w_norm[x] * rsp[cc];
                m = fmaf(xn, c_gs[cc][mt][mi], m);
            }
        }
        p.mixed[mt][d0 + mi] = m / (float) p.hc;
    }
    }
    if (p.xq_dst != nullptr) {
        // tail: quantize mixed -> q8_1 (n/32 blocks of 36 B per token), same arithmetic as native_quantize_q8_1
        cooperative_groups::this_grid().sync();
        const int ntot = p.T * p.n;
        for (int i = (int) blockIdx.x * 256 + (int) threadIdx.x; i < ntot; i += (int) gridDim.x * 256) {
            const int t = i / p.n, j = i - t * p.n;
            hc8_q81_one(p.mixed[t], (Hc8Q81*) p.xq_dst + (size_t) t * (p.n / 32), j);
        }
    }
}

bool hc8_coop_on() {
    static const int v = [] {
        const char* e = std::getenv("BASALT_HC8_COOP");
        return (e != nullptr && e[0] == '1') ? 1 : 0;   // default off (bit-exact 3-kernel sequence); =1 enables coop dp4a
    }();
    return v == 1;
}

template <int NT>
static bool hc8_coop_launch(const Hc8Gr& p, cudaStream_t st) {
    int dev = 0, sms = 0, per = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, hc8_coop_kernel<NT>, 256, 0);
    if (per <= 0 || sms * per < 320) return false;
    Hc8Gr pp = p;
    void* args[] = {(void*) &pp};
    const cudaError_t e = cudaLaunchCooperativeKernel((void*) hc8_coop_kernel<NT>, dim3(320), dim3(256), args, 0, st);
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc8_coop: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool hc8_dp4a_mode() {
    static const int v = [] {
        const char* e = std::getenv("BASALT_HC8_DP4A");
        return (e != nullptr && *e) ? std::atoi(e) : 0;
    }();
    return v;   // default 0 off (bit-exact); 1 both (approx); 2 down only; 3 up only
}
bool hc8_v2_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("BASALT_HC8_V2");
        v = (e && *e && std::atoi(e) == 0) ? 0 : 1;
    }
    return v == 1;
}

template <int NT> void d4_launch(const Hc8Gr& p, int ns, bool v2, bool dp4a, cudaStream_t st) {
    if (v2) {
        const int nrows = p.lr + p.ninj;
        const int rb = (nrows + V4_D256_ROWS - 1) / V4_D256_ROWS;
        if (dp4a) hc8_down4b_256_dp4a_kernel<NT><<<dim3((unsigned) ns, (unsigned) rb), 256, 0, st>>>(p);
        else hc8_down4b_256_kernel<NT><<<dim3((unsigned) ns, (unsigned) rb), 256, 0, st>>>(p);
    } else {
        hc8_down4b_kernel<NT><<<(unsigned) ns, V4_DT, 0, st>>>(p);
    }
}
template <int NT> void u4_launch(const Hc8Gr& p, bool v2, bool dp4a, cudaStream_t st) {
    if (p.lr == 256) {
        if (v2) {
            if (dp4a) hc8_up4b_256_dp4a_kernel<NT><<<(unsigned) ((p.n + V4_UD256 - 1) / V4_UD256), 256, 0, st>>>(p);
            else hc8_up4b_256_kernel<NT><<<(unsigned) ((p.n + V4_UD256 - 1) / V4_UD256), 256, 0, st>>>(p);
        } else hc8_up4b_kernel<NT, 256><<<(unsigned) ((p.n + V4_UD - 1) / V4_UD), V4_UT, 0, st>>>(p);
    } else {
        hc8_up4b_kernel<NT, 320><<<(unsigned) ((p.n + V4_UD - 1) / V4_UD), V4_UT, 0, st>>>(p);
    }
}
bool read4b(const Hc8Gr& p, cudaStream_t st) {
    const int ns = p.n * p.hc / V4_COLS;
    if (hc8_coop_on() && ns == 64 && p.hc == 4 && p.n == 2048 && p.lr == 256 && p.T >= 1 && p.T <= 8) {
        bool ok = false;
        switch (p.T) {
            case 1: ok = hc8_coop_launch<1>(p, st); break;
            case 2: ok = hc8_coop_launch<2>(p, st); break;
            case 3: ok = hc8_coop_launch<3>(p, st); break;
            case 4: ok = hc8_coop_launch<4>(p, st); break;
            case 5: ok = hc8_coop_launch<5>(p, st); break;
            case 6: ok = hc8_coop_launch<6>(p, st); break;
            case 7: ok = hc8_coop_launch<7>(p, st); break;
            default: ok = hc8_coop_launch<8>(p, st); break;
        }
        if (ok) return true;
    }
    const bool v2 = hc8_v2_on();
    const bool d256 = v2 && p.lr == 256 && ns == 64;
    const int dmode = d256 ? hc8_dp4a_mode() : 0;
    const bool dp4a_d = dmode == 1 || dmode == 2;
    const bool dp4a_u = dmode == 1 || dmode == 3;
    switch (p.T) {
        case 1: d4_launch<1>(p, ns, d256, dp4a_d, st); break;
        case 2: d4_launch<2>(p, ns, d256, dp4a_d, st); break;
        case 3: d4_launch<3>(p, ns, d256, dp4a_d, st); break;
        case 4: d4_launch<4>(p, ns, d256, dp4a_d, st); break;
        case 5: d4_launch<5>(p, ns, d256, dp4a_d, st); break;
        case 6: d4_launch<6>(p, ns, d256, dp4a_d, st); break;
        case 7: d4_launch<7>(p, ns, d256, dp4a_d, st); break;
        default: d4_launch<8>(p, ns, d256, dp4a_d, st); break;
    }
    const dim3 gr((unsigned) ((p.lr + p.ninj + 31) / 32), (unsigned) p.T);
    if (d256) hc8_red4b_kernel<8, true><<<gr, V4_RT, 0, st>>>(p, ns);
    else if (ns <= 64) hc8_red4b_kernel<8, false><<<gr, V4_RT, 0, st>>>(p, ns);
    else hc8_red4b_kernel<V4_SPW, false><<<gr, V4_RT, 0, st>>>(p, ns);
    switch (p.T) {
        case 1: u4_launch<1>(p, v2, dp4a_u, st); break;
        case 2: u4_launch<2>(p, v2, dp4a_u, st); break;
        case 3: u4_launch<3>(p, v2, dp4a_u, st); break;
        case 4: u4_launch<4>(p, v2, dp4a_u, st); break;
        case 5: u4_launch<5>(p, v2, dp4a_u, st); break;
        case 6: u4_launch<6>(p, v2, dp4a_u, st); break;
        case 7: u4_launch<7>(p, v2, dp4a_u, st); break;
        default: u4_launch<8>(p, v2, dp4a_u, st); break;
    }
    return false;
}

// the three-kernel read: BASALT_HC8_4B=1 / =0, otherwise where the sliced read runs (hc8_sk_on: compute capability < 8)
bool hc8_4b_on() {
    static int forced = -2;
    if (forced == -2) {
        const char* e = std::getenv("BASALT_HC8_4B");
        forced = (e && *e) ? (std::atoi(e) != 0 ? 1 : 0) : -1;
    }
    if (forced >= 0) return forced == 1;
    return hc8_sk_on();
}
bool v4_a16(const void* x) { return (reinterpret_cast<uintptr_t>(x) & 15u) == 0; }
// the geometry and alignments the three kernels read (float4, uint4, uint2); otherwise the sliced read runs
bool hc8_4b_ok(const Hc8Gr& p) {
    if (!hc8_4b_on()) return false;
    const long long D = (long long) p.n * p.hc;
    if (p.T < 1 || p.T > MT || p.hc < 1 || p.hc > MAX_HC || p.n % V4_COLS != 0 || D / V4_COLS > SK_MAX_S ||
        (p.lr != 256 && p.lr != V4_LR) || p.lr + p.ninj > V4_DROWS || p.lr + p.ninj > SK_ROWS || p.n % V4_UD != 0 ||
        p.n / V4_COLS < 1)
        return false;
    const int su_min = p.lr == 256 ? 8 : 16;   // lr 256: 8 fp16 scales (one uint4); lr 320: 10 scales in two
    if (!v4_a16(p.qd) || !v4_a16(p.sd) || !v4_a16(p.qu) || !v4_a16(p.su) || !v4_a16(p.w_norm) || p.sd_row % 8 != 0 ||
        p.su_row % 8 != 0 || p.su_row < su_min)
        return false;
    if (p.ninj > 0 && (!v4_a16(p.qi) || !v4_a16(p.si) || p.si_row % 8 != 0)) return false;
    for (int t = 0; t < p.T; ++t)
        if (!v4_a16(p.R[t]) || !v4_a16(p.lo[t]) || (p.apply && (!v4_a16(p.R_out[t]) || !v4_a16(p.bo[t])))) return false;
    return true;
}

}  // namespace

bool hc8_gr_read_multi(const FusedGrArgs* a, int n_tok, int64_t n_embd, int64_t hc, void* stream, void* xq_dst) {
    if (!hc8_enabled() || n_tok < 1 || a == nullptr) return false;
    Hc8View vd, vu, vi;
    if (!hc8_view(a[0].w_down, vd)) return false;
    const bool inj = a[0].w_inject != nullptr;
    const int64_t D = n_embd * hc;
    const bool have = hc8_view(a[0].w_up, vu) && (!inj || hc8_view(a[0].w_inject, vi));
    if (!have) {
        if (vd.owned || vu.owned) {
            basalt::log::error("basalt", "hc8_gr_read: a read's matrices are not all 8-bit copies");
            std::exit(1);
        }
        return false;
    }
    if (n_tok > MT || hc < 1 || hc > MAX_HC || vd.cols != D || vu.rows != D || vu.cols != vd.rows || vd.rows > MAX_LR ||
        (inj && (vi.rows != hc || vi.cols != D)) || n_embd % G8 != 0) {
        basalt::log::error("basalt", "hc8_gr_read: unsupported geometry (%d tokens, n_embd %lld, hc %lld, lr %d)", n_tok,
                     (long long) n_embd, (long long) hc, vd.rows);
        std::exit(1);
    }
    Hc8Gr p{};
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || (inj && !x.inject_out) || x.apply != a[0].apply ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm) {
            basalt::log::error("basalt", "hc8_gr_read: invalid arguments for token %d", t);
            std::exit(1);
        }
        p.R[t] = x.R; p.R_out[t] = x.R_out; p.bo[t] = x.bo_prev; p.inj_prev[t] = x.inj_prev;
        p.lo[t] = x.lo; p.rs[t] = x.rs; p.inj_out[t] = x.inject_out; p.mixed[t] = x.mixed;
    }
    p.w_norm = a[0].w_norm;
    p.qd = vd.q; p.sd = vd.s; p.sd_row = vd.srow;
    p.qu = vu.q; p.su = vu.s; p.su_row = vu.srow;
    if (inj) { p.qi = vi.q; p.si = vi.s; p.si_row = vi.srow; }
    p.T = n_tok; p.n = (int) n_embd; p.hc = (int) hc; p.lr = vd.rows; p.ninj = inj ? (int) hc : 0;
    p.apply = a[0].apply; p.eps = a[0].eps; p.xq_dst = xq_dst;
    cudaStream_t st = (cudaStream_t) stream;
    if (hc8_4b_ok(p)) {   // on V100, the read in three kernels (the norm inside the slice)
        const bool coop = read4b(p, st);
        if (xq_dst != nullptr && !coop) {   // coop unavailable: quantize each token's mixed after the read
            for (int t = 0; t < n_tok; ++t)
                hc8_q81_tail_kernel<<<(unsigned) ((p.n + 255) / 256), 256, 0, st>>>(a[t].mixed, (char*) xq_dst + (size_t) t * (p.n / 32) * sizeof(Hc8Q81), p.n);
        }
        const cudaError_t e4 = cudaGetLastError();
        if (e4 != cudaSuccess) {
            basalt::log::error("basalt", "hc8_gr_read (three-kernel path): %s", cudaGetErrorString(e4));
            std::exit(1);
        }
        return true;
    }
    hc8_norm_kernel<<<dim3((unsigned) hc, (unsigned) n_tok), 256, 0, st>>>(p);
    // on V100, the down read in column slices, then the sum of the slices
    bool up_v = false;   // the up kernel for V100 (above)
    if (hc8_sk_on() && D % SK_COLS == 0 && n_embd % SK_COLS == 0 && D / SK_COLS <= SK_MAX_S &&
        p.lr + p.ninj <= SK_ROWS && p.lr + p.ninj <= 4 * SK_WARPS * SK_AHEAD) {
        const int ns = (int) (D / SK_COLS);
        sk_down(p, ns, st);
        hc8_sk_reduce_kernel<<<dim3((unsigned) ((p.lr + p.ninj + 127) / 128), (unsigned) n_tok), 128, 0, st>>>(p, ns);
        up_v = p.lr == UV_LR && n_embd % UV_D == 0;
    } else {
        hc8_down_kernel<<<(unsigned) ((p.lr + p.ninj + DOWN_ROWS - 1) / DOWN_ROWS), DOWN_THREADS, 0, st>>>(p);
    }
    if (up_v) uv_up(p, st);
    else hc8_up_kernel<<<(unsigned) ((n_embd + UP_THREADS / 32 - 1) / (UP_THREADS / 32)), UP_THREADS, 0, st>>>(p);
    if (xq_dst != nullptr)
        for (int t = 0; t < n_tok; ++t)
            hc8_q81_tail_kernel<<<(unsigned) ((p.n + 255) / 256), 256, 0, st>>>(a[t].mixed, (char*) xq_dst + (size_t) t * (p.n / 32) * sizeof(Hc8Q81), p.n);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc8_gr_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::kernels
