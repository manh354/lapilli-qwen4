// src/models/qwen4exp/kernels/router_top10.cu - the MoE router.
//
// Softmax / top-k / renormalize per the model definition; emits (expert_id, weight) x 10
// per token.  This is the softmax/top-k/renormalize half; the BF16 GEMV that produces the logits is a
// separate kernel and is NOT here.
//
// The semantics are transcribed from the Python reference, which is itself transcribed from llama-graph.cpp:
//
//     p   = softmax(logits)                       over ALL experts, not over the selected subset
//     ids = stable argsort(-p)[:k]                ties break by INDEX, ascending
//     w   = gather(p, ids)
//     s   = max(sum(w), 2**-14)                   ggml_clamp(..., 2**-14, INF)
//     return ids, w / s
//
// The two-step structure matters and is not cosmetic: computing softmax over the selected subset instead is
// mathematically identical (softmax is shift-invariant) but it moves the renormalisation, and the CLAMP is
// part of the renormalisation.  Reproducing the gather form is what makes the clamp land in the same place.
//
// WHY IT IS NOT ONE THREAD PER TOKEN.  The router is tiny in OPERATION COUNT (about 5,000 operations per token)
// but operation count says nothing about TIME when all of them sit on ONE THREAD while the matvec it feeds
// has thousands.  A single-thread version costs milliseconds per layer, a large share of the whole forward pass,
// in a kernel that reads 2.6 MB - and it is invisible in a parity test that runs the kernel once.
//
// WHAT IS PARALLELISED AND WHAT IS DELIBERATELY NOT:
//
//   * the MAX is a tree reduction of `fmaxf`, which is exact and order-independent - bit-identical to the
//     serial scan it replaces;
//   * the 512 EXPONENTIALS are computed ONCE each, in parallel.  A serial version recomputes them in every one
//     of the k passes, and that is where the time goes;
//   * the DOUBLE SUM is still accumulated on ONE thread in ASCENDING order.  512 double adds is about a
//     microsecond and it keeps the accumulation order - and therefore the last bits - identical to the
//     reference-faithful serial version.  Parallelising it would be a free speedup and a silent change to the
//     values, and the exp was the cost, not this;
//   * the SELECTION is by RANK rather than by k repeated maxima:
//
//         rank(e) = #{ f : p[f] > p[e] }  +  #{ f < e : p[f] == p[e] }
//
//     which IS "stable descending argsort, ties by ascending index" - the same order a repeated-maximum loop
//     produces - computed in ONE parallel pass over the experts instead of k serial ones.  It is O(n^2)
//     comparisons and that is the right trade here: n = 512 and every comparison is independent.
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int RT_MAX_THREADS = 512;

/// One BLOCK per token, so the reductions have somewhere to happen.  `n_tokens` is 1 in decode; the grid keeps
/// the batch case working without a second code path.
__global__ void router_top10_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                                    int* __restrict__ ids, float* __restrict__ weights) {
    // **`s_taken` IS FIRST SO THE OTHER TWO KEEP THEIR ALIGNMENT WITHOUT AN OFFSET PARAMETER**, and `s_p`'s
    // existing `s_ex + n_expert` stays correct because it is relative to `s_ex`.  One byte per expert.
    extern __shared__ unsigned char s_raw[];
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    unsigned char* s_taken = s_raw;
    double* s_ex = (double*) (s_raw + taken_bytes);
    __shared__ float s_red[RT_MAX_THREADS / 32];
    __shared__ int s_rid[RT_MAX_THREADS / 32];
    __shared__ double s_sum;

    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const float* l = logits + (size_t) t * n_expert;

    // ---- softmax over ALL experts, for stability: the max.  A tree of `fmaxf` is EXACT and order-independent,
    // so this is bit-identical to the serial scan.
    float mx = -INFINITY;
    for (int e = tid; e < n_expert; e += nt) mx = fmaxf(mx, l[e]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        const int nw = (nt + 31) >> 5;
        float v = (tid < nw) ? s_red[tid] : -INFINITY;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (tid == 0) s_red[0] = v;
    }
    __syncthreads();
    mx = s_red[0];

    // ---- THE 512 EXPONENTIALS, ONCE EACH AND IN PARALLEL.  `exp` in double is software-emulated on this die
    // and was 5,632 serial calls before; it is 512 parallel ones now.
    for (int e = tid; e < n_expert; e += nt) s_ex[e] = exp((double) l[e] - (double) mx);
    __syncthreads();

    // ---- the sum, ascending, on one thread: see the note above on why this is NOT parallelised.
    if (tid == 0) {
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
        s_sum = sum;
    }
    __syncthreads();
    const float inv = (float) (1.0 / s_sum);

    // ---- the selection, by rank.  `p[e] = (float)(s_ex[e] * inv)` reproduces the old expression exactly:
    // `(float)(exp((double) l[e] - (double) mx) * inv)` with `inv` a FLOAT.
    // ---- p[] ONCE.  The rank loop below compares every expert against every other, so computing
    // `(float) (s_ex[f] * inv)` INSIDE it did **512 x 512 = 262,144** double multiplies and float converts per
    // token per layer instead of 512 - and a consumer die runs FP64 at a small fraction of FP32, which is why
    // this was worth more than the branch.  The shared load stays either way; the ARITHMETIC is what goes.
    //
    // THIS IS BIT-IDENTICAL, not merely equivalent: `p[e]` is the same expression it was, computed once instead
    // of 513 times, and the comparisons then see exactly the same floats.
    float* s_p = (float*) (s_ex + n_expert);
    for (int e = tid; e < n_expert; e += nt) s_p[e] = (float) (s_ex[e] * inv);
    __syncthreads();

    // ================================ THE SELECTION, IN k PASSES ================================
    //
    // **A RANK-BY-COUNTING LOOP COMPARES EVERY EXPERT AGAINST EVERY OTHER**: 512 x 512 = 262,144 shared
    // loads and compares per token per layer, to choose ten things out of 512 - the largest single cost in
    // `moe_route`.  Hoisting the FP64 arithmetic out of that loop helps, but **the O(n^2) STRUCTURE is what
    // costs.**
    //
    // `k` passes of a block-wide argmax is 10 x 512 = 5,120 compares - **51x less work** - and it produces the
    // SAME ORDER.  That is the whole correctness argument: scanning `e` ascending with a strict `>` keeps the
    // LOWEST index on a tie, which is exactly the rule the rank loop spelled out as
    // `else if (f < e && pf == pe) ++rank`.  A stable descending top-k, ties by index.
    for (int e = tid; e < n_expert; e += nt) s_taken[e] = 0;
    __syncthreads();

    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;               // a sentinel that loses to every real index
        for (int e = tid; e < n_expert; e += nt) {
            if (s_taken[e]) continue;
            const float pe = s_p[e];
            if (pe > bv) { bv = pe; bi = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { s_red[tid >> 5] = bv; s_rid[tid >> 5] = bi; }
        __syncthreads();
        if (tid < 32) {
            const int nw = (nt + 31) >> 5;
            float v = (tid < nw) ? s_red[tid] : -INFINITY;
            int ix = (tid < nw) ? s_rid[tid] : n_expert;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, v, off);
                const int oi = __shfl_down_sync(0xffffffffu, ix, off);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (tid == 0 && ix < n_expert) {
                ids[(size_t) t * k + i] = ix;
                weights[(size_t) t * k + i] = v;
                s_taken[ix] = 1;
            }
        }
        __syncthreads();
    }
    __syncthreads();

    // ---- renormalise, with ggml's lower clamp.  Order preserved.
    if (tid == 0) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) s += (double) weights[(size_t) t * k + i];
        const double sc = fmax(s, 6.103515625e-05);       // 2**-14
        for (int i = 0; i < k; ++i)
            weights[(size_t) t * k + i] = (float) ((double) weights[(size_t) t * k + i] / sc);
    }
}

// One warp per token, registers only: 256 experts (8 values a lane) with k == 8.  The same arithmetic as
// router_top10_kernel: FP64 exponentials and sums in ascending expert order, ties by the lower expert index, and the
// clamped renormalisation in FP64; every reduction is a warp shuffle instead of the block barriers.
__device__ __forceinline__ void router_256_body(const float* __restrict__ l, int k, int* __restrict__ out_ids,
                                                float* __restrict__ out_w, double* s_ex, int* s_ids, float* s_w) {
    const int lane = threadIdx.x & 31;
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = l[lane + 32 * i];
    float mx = x[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, x[i]);
#pragma unroll
    for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 32));
#pragma unroll
    for (int i = 0; i < 8; ++i) s_ex[lane + 32 * i] = exp((double) x[i] - (double) mx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0)
        for (int e = 0; e < 256; ++e) sum += s_ex[e];
    sum = __shfl_sync(0xffffffffu, sum, 0);
    const float inv = (float) (1.0 / sum);
    float p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = (float) (s_ex[lane + 32 * i] * inv);
    unsigned taken = 0u;   // bit i: this lane's expert lane + 32 i is already selected
    for (int rank = 0; rank < k; ++rank) {
        float best = -INFINITY;
        int expert = 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = (taken >> i & 1u) ? -INFINITY : p[i];
            if (v > best || (v == best && lane + 32 * i < expert)) { best = v; expert = lane + 32 * i; }
        }
#pragma unroll
        for (int off = 16; off; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, expert, off, 32);
            if (ov > best || (ov == best && oe < expert)) { best = ov; expert = oe; }
        }
        if ((expert & 31) == lane) {
            taken |= 1u << (expert >> 5);
            s_ids[rank] = expert;
            s_w[rank] = best;
        }
    }
    __syncwarp();
    if (lane == 0) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) s += (double) s_w[i];
        const double sc = fmax(s, 6.103515625e-05);
        for (int i = 0; i < k; ++i) {
            out_ids[i] = s_ids[i];
            out_w[i] = (float) ((double) s_w[i] / sc);
        }
    }
}

// Fast top-8: exp is monotonic, so rank by the float logits; only the 8 winners need exp(double), eight in
// parallel (one per lane).  The softmax denominator cancels in the top-8 renormalisation: w_i = e_i / sum_top8(e_j).
// The 2^-14 clamp cannot trigger (top-8 sum >= 8/256).  Same order as router_256_body; the weights differ by at most
// ~1 ULP (the old path truncated p_i to float and renormalised those).
__device__ __forceinline__ void router_256_body_fast(const float* __restrict__ l, int* __restrict__ out_ids,
                                                     float* __restrict__ out_w) {
    const int lane = threadIdx.x & 31;
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = l[lane + 32 * i];
    unsigned taken = 0u;
    float mx = -INFINITY, sel_x = -INFINITY;
    int sel_e = 256;
    for (int rank = 0; rank < 8; ++rank) {
        float best = -INFINITY;
        int expert = 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = (taken >> i & 1u) ? -INFINITY : x[i];
            if (v > best || (v == best && lane + 32 * i < expert)) { best = v; expert = lane + 32 * i; }
        }
#pragma unroll
        for (int off = 16; off; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, expert, off, 32);
            if (ov > best || (ov == best && oe < expert)) { best = ov; expert = oe; }
        }
        if (rank == 0) mx = best;
        if ((expert & 31) == lane) taken |= 1u << (expert >> 5);
        if (lane == rank) { sel_x = best; sel_e = expert; }
    }
    const double ev = lane < 8 ? exp((double) sel_x - (double) mx) : 0.0;   // 8 exps in parallel, not 256
    double s = 0.0;
#pragma unroll
    for (int r = 0; r < 8; ++r) s += __shfl_sync(0xffffffffu, ev, r, 32);   // ascending rank order
    s = fmax(s, 6.103515625e-05);
    if (lane < 8) {
        out_ids[lane] = sel_e;
        out_w[lane] = (float) (ev / s);
    }
}

static bool router_fast_on() {
    static const int v = [] {
        const char* e = std::getenv("BASALT_ROUTER_FAST");
        return (e != nullptr && e[0] == '1') ? 1 : 0;   // opt-in: ~1 ULP weight change moved acceptance (prompt 63.4->60.4%)
    }();
    return v == 1;
}

template<bool FAST>
__global__ void __launch_bounds__(32) router_256_kernel(const float* __restrict__ logits, int k, int* __restrict__ ids,
                                                         float* __restrict__ weights) {
    __shared__ double s_ex[FAST ? 1 : 256];
    __shared__ int s_ids[10];
    __shared__ float s_w[10];
    if constexpr (FAST)
        router_256_body_fast(logits + (size_t) blockIdx.x * 256, ids + (size_t) blockIdx.x * 8,
                             weights + (size_t) blockIdx.x * 8);
    else
        router_256_body(logits + (size_t) blockIdx.x * 256, k, ids + (size_t) blockIdx.x * k,
                        weights + (size_t) blockIdx.x * k, s_ex, s_ids, s_w);
}

__device__ __forceinline__ float rt_mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

// Qwen4's verify-window router in ONE launch: 256 CTAs (one an expert row, 256 threads) produce the logits with the
// exact arithmetic of bf16_f32_mmvf_multi_it_kernel<256, NT, 4> (n_in = 2048), and the last CTA to finish sends one
// warp per token through router_256_body.  Logits, ids and weights are bit-identical to the separate GEMV + router pair.
__device__ unsigned int g_bf16_router_done = 0;

template<int NT, bool FAST>
__global__ void __launch_bounds__(256) bf16_router_256_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                             float* __restrict__ logits, int* __restrict__ ids,
                                                             float* __restrict__ weights, int n_tok, int k) {
    constexpr int BLOCK = 256, IT = 4, NIN = 2048;
    const int t = threadIdx.x;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(w + (size_t) blockIdx.x * NIN);
    uint32_t wv[IT];
#pragma unroll
    for (int i = 0; i < IT; ++i) wv[i] = weights2[t + i * BLOCK];
    __shared__ float partials[NT][32];
    float acc[NT];
#pragma unroll
    for (int kk = 0; kk < NT; ++kk) acc[kk] = 0.0f;
#pragma unroll
    for (int i = 0; i < IT; ++i) {
        const int pair = t + i * BLOCK;
        const float w0 = f32_from_bf16((uint16_t) wv[i]), w1 = f32_from_bf16((uint16_t) (wv[i] >> 16));
#pragma unroll
        for (int kk = 0; kk < NT; ++kk) {
            if (kk < n_tok) {
                const float2 input = reinterpret_cast<const float2*>(x + (size_t) kk * NIN)[pair];
                acc[kk] = __fmaf_rn(w0, input.x, acc[kk]);
                acc[kk] = __fmaf_rn(w1, input.y, acc[kk]);
            }
        }
    }
#pragma unroll
    for (int kk = 0; kk < NT; ++kk) acc[kk] = rt_mmvf_warp_sum(acc[kk]);
    if ((t & 31) == 0)
#pragma unroll
        for (int kk = 0; kk < NT; ++kk) partials[kk][t / 32] = acc[kk];
    __syncthreads();
    if (t < 32)
#pragma unroll
        for (int kk = 0; kk < NT; ++kk) acc[kk] = rt_mmvf_warp_sum(t < (BLOCK / 32) ? partials[kk][t] : 0.0f);
    __shared__ int s_last;
    if (t == 0) {
#pragma unroll
        for (int kk = 0; kk < NT; ++kk)
            if (kk < n_tok) logits[(size_t) kk * 256 + blockIdx.x] = acc[kk];
        __threadfence();
        if (atomicAdd(&g_bf16_router_done, 1u) == 255u) {
            atomicExch(&g_bf16_router_done, 0u);
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();
    if (!s_last) return;
    const int warp = t >> 5;
    if (warp >= n_tok || warp >= NT) return;
    __shared__ double s_ex[NT][FAST ? 1 : 256];
    __shared__ int s_ids[NT][10];
    __shared__ float s_w[NT][10];
    if constexpr (FAST)
        router_256_body_fast(logits + (size_t) warp * 256, ids + (size_t) warp * 8, weights + (size_t) warp * 8);
    else
        router_256_body(logits + (size_t) warp * 256, k, ids + (size_t) warp * k, weights + (size_t) warp * k,
                        s_ex[warp], s_ids[warp], s_w[warp]);
}
}  // namespace

// Cooperative exact router: all 256 threads do ONE exp(double) per logit (the old body had one warp doing 8
// sequential exps per lane), the sum is a double tree (same value to ~1e-16; the float inv and all the p / top-k /
// renorm arithmetic below is the old router_256_body's code unchanged), then the old top-8 loop one warp per token.
template<int NT>
__global__ void __launch_bounds__(256) bf16_router_256_coop_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                                   float* __restrict__ logits, int* __restrict__ ids,
                                                                   float* __restrict__ weights, int n_tok, int k) {
    constexpr int BLOCK = 256, IT = 4, NIN = 2048;
    const int t = threadIdx.x;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(w + (size_t) blockIdx.x * NIN);
    uint32_t wv[IT];
#pragma unroll
    for (int i = 0; i < IT; ++i) wv[i] = weights2[t + i * BLOCK];
    __shared__ float partials[NT][32];
    float acc[NT];
#pragma unroll
    for (int kk = 0; kk < NT; ++kk) acc[kk] = 0.0f;
#pragma unroll
    for (int i = 0; i < IT; ++i) {
        const int pair = t + i * BLOCK;
        const float w0 = f32_from_bf16((uint16_t) wv[i]), w1 = f32_from_bf16((uint16_t) (wv[i] >> 16));
#pragma unroll
        for (int kk = 0; kk < NT; ++kk) {
            if (kk < n_tok) {
                const float2 input = reinterpret_cast<const float2*>(x + (size_t) kk * NIN)[pair];
                acc[kk] = __fmaf_rn(w0, input.x, acc[kk]);
                acc[kk] = __fmaf_rn(w1, input.y, acc[kk]);
            }
        }
    }
#pragma unroll
    for (int kk = 0; kk < NT; ++kk) acc[kk] = rt_mmvf_warp_sum(acc[kk]);
    if ((t & 31) == 0)
#pragma unroll
        for (int kk = 0; kk < NT; ++kk) partials[kk][t / 32] = acc[kk];
    __syncthreads();
    if (t < 32)
#pragma unroll
        for (int kk = 0; kk < NT; ++kk) acc[kk] = rt_mmvf_warp_sum(t < (BLOCK / 32) ? partials[kk][t] : 0.0f);
    __shared__ int s_last;
    if (t == 0) {
#pragma unroll
        for (int kk = 0; kk < NT; ++kk)
            if (kk < n_tok) logits[(size_t) kk * 256 + blockIdx.x] = acc[kk];
        __threadfence();
        if (atomicAdd(&g_bf16_router_done, 1u) == 255u) {
            atomicExch(&g_bf16_router_done, 0u);
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();
    if (!s_last) return;

    __shared__ float sp[NT][256];
    __shared__ double s_ex[256];
    __shared__ float s_mx[8];
    __shared__ double s_sw[8];
    __shared__ int s_ids[NT][10];
    __shared__ float s_w[NT][10];
    for (int tt = 0; tt < n_tok; ++tt) {
        const float xv = logits[(size_t) tt * 256 + t];
        float mv = xv;
#pragma unroll
        for (int off = 16; off; off >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off, 32));
        if ((t & 31) == 0) s_mx[t >> 5] = mv;
        __syncthreads();
        if (t == 0) {
            float m = s_mx[0];
            for (int w = 1; w < 8; ++w) m = fmaxf(m, s_mx[w]);
            s_mx[0] = m;
        }
        __syncthreads();
        const double e = exp((double) xv - (double) s_mx[0]);
        s_ex[t] = e;
        double vl = e;
#pragma unroll
        for (int off = 16; off; off >>= 1) vl += __shfl_xor_sync(0xffffffffu, vl, off, 32);
        if ((t & 31) == 0) s_sw[t >> 5] = vl;
        __syncthreads();
        if (t == 0) {
            double sum = s_sw[0];
            for (int w = 1; w < 8; ++w) sum += s_sw[w];
            s_sw[0] = sum;
        }
        __syncthreads();
        const float inv = (float) (1.0 / s_sw[0]);
        sp[tt][t] = (float) (e * inv);
        __syncthreads();
    }
    const int warp = t >> 5, lane = t & 31;
    if (warp >= n_tok || warp >= NT) return;
    float p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = sp[warp][lane + 32 * i];
    unsigned taken = 0u;
    for (int rank = 0; rank < k; ++rank) {
        float best = -INFINITY;
        int expert = 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = (taken >> i & 1u) ? -INFINITY : p[i];
            if (v > best || (v == best && lane + 32 * i < expert)) { best = v; expert = lane + 32 * i; }
        }
#pragma unroll
        for (int off = 16; off; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, expert, off, 32);
            if (ov > best || (ov == best && oe < expert)) { best = ov; expert = oe; }
        }
        if ((expert & 31) == lane) {
            taken |= 1u << (expert >> 5);
            s_ids[warp][rank] = expert;
            s_w[warp][rank] = best;
        }
    }
    __syncwarp();
    if (lane == 0) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) s += (double) s_w[warp][i];
        const double sc = fmax(s, 6.103515625e-05);
        for (int i = 0; i < k; ++i) {
            ids[(size_t) warp * k + i] = s_ids[warp][i];
            weights[(size_t) warp * k + i] = (float) ((double) s_w[warp][i] / sc);
        }
    }
}

static bool router_coop_on() {
    static const int v = [] {
        const char* e = std::getenv("BASALT_ROUTER_COOP");
        return (e != nullptr && e[0] == '0') ? 0 : 1;
    }();
    return v == 1;
}

void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                  void* stream) {
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    if (k > 64) {
        basalt::log::error("basalt", "router_top10: k %d exceeds the kernel's 64", k);
        std::exit(1);
    }
    if (n_expert > RT_MAX_THREADS * 64) {
        basalt::log::error("basalt", "router_top10: n_expert %d is past the kernel's %d", n_expert,
                     RT_MAX_THREADS * 64);
        std::exit(1);
    }
    if (n_expert == 256 && k == 8) {   // Qwen4's router: one warp a token, registers only
        if (router_fast_on())
            router_256_kernel<true><<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(logits, k, ids, weights);
        else
            router_256_kernel<false><<<(unsigned) n_tokens, 32, 0, (cudaStream_t) stream>>>(logits, k, ids, weights);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            basalt::log::error("basalt", "router_top10 launch: %s", cudaGetErrorString(e));
            std::exit(1);
        }
        if (stream == nullptr) {
            const cudaError_t s = cudaDeviceSynchronize();
            if (s != cudaSuccess) {
                basalt::log::error("basalt", "router_top10: %s", cudaGetErrorString(s));
                std::exit(1);
            }
        }
        return;
    }
    int threads = n_expert < RT_MAX_THREADS ? n_expert : RT_MAX_THREADS;
    threads = (threads + 31) & ~31;                  // at least one full warp, for the reductions
    // the selection's taken-mask, then n_expert doubles for the exponentials, then n_expert floats for the
    // probabilities.  The mask is first so the two aligned arrays need no offset parameter.
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    const size_t smem =
        taken_bytes + (size_t) n_expert * sizeof(double) + (size_t) n_expert * sizeof(float);
    router_top10_kernel<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
        logits, n_tokens, n_expert, k, ids, weights);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "router_top10 launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) {
        const cudaError_t s = cudaDeviceSynchronize();
        if (s != cudaSuccess) {
            basalt::log::error("basalt", "router_top10: %s", cudaGetErrorString(s));
            std::exit(1);
        }
    }
}

bool bf16_router_256(const float* x, const uint16_t* w, int n_tokens, int k, float* logits, int* ids, float* weights,
                     void* stream) {
    if (const char* e = std::getenv("BASALT_ROUTER_FUSED")) {
        if (e[0] == '0') return false;
    }
    if (n_tokens < 2 || n_tokens > 8 || k != 8 || x == nullptr || w == nullptr || logits == nullptr || ids == nullptr ||
        weights == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    if (router_coop_on()) {   // cooperative exact: one exp(double) per thread + double tree sum (same weights as old)
        if (n_tokens <= 4)
            bf16_router_256_coop_kernel<4><<<dim3(256), dim3(256), 0, st>>>(x, w, logits, ids, weights, n_tokens, k);
        else
            bf16_router_256_coop_kernel<8><<<dim3(256), dim3(256), 0, st>>>(x, w, logits, ids, weights, n_tokens, k);
    } else if (n_tokens <= 4) {
        if (router_fast_on())
            bf16_router_256_kernel<4, true><<<dim3(256), dim3(256), 0, st>>>(x, w, logits, ids, weights, n_tokens, k);
        else
            bf16_router_256_kernel<4, false><<<dim3(256), dim3(256), 0, st>>>(x, w, logits, ids, weights, n_tokens, k);
    } else {
        if (router_fast_on())
            bf16_router_256_kernel<8, true><<<dim3(256), dim3(256), 0, st>>>(x, w, logits, ids, weights, n_tokens, k);
        else
            bf16_router_256_kernel<8, false><<<dim3(256), dim3(256), 0, st>>>(x, w, logits, ids, weights, n_tokens, k);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "bf16_router_256 launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) {
        const cudaError_t s = cudaDeviceSynchronize();
        if (s != cudaSuccess) {
            basalt::log::error("basalt", "bf16_router_256: %s", cudaGetErrorString(s));
            std::exit(1);
        }
    }
    return true;
}

}  // namespace basalt::kernels
