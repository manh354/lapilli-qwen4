#pragma once

#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cuda_runtime.h>
#include <limits>
#include <string>

namespace basalt::prefill::detail {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
constexpr int64_t N = basalt::kernels::cpu::H, HC = 4, D = N * HC, LR = 256, K = basalt::kernels::cpu::K, NE = basalt::kernels::cpu::NE, FF = basalt::kernels::cpu::FF;
constexpr int64_t HV = 32, ZV = 4096, C = 8192;   // Qwen4 GDN: 32 value heads x 128; conv channels 2*16*128 + 32*128
// staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) basalt::kernels::cpu::expert_layout().max_blob; }
// host->device expert staging ring of a chunk below stream_all_min(): two groups of MMQ_GROUP experts, so a slot is
// copied into again only once the group that read it has run
constexpr int STAGE = 32;
// Such a chunk also holds, per layer parity, slots for the next layer's experts copied ahead of its routing, after the
// STAGE slots: about as many as the link moves while a layer's attention half runs, which grows with the chunk.
constexpr int kAheadSlots = 64;
inline int ahead_slots(size_t T) { return (int) std::min<size_t>(kAheadSlots, T / 32); }
// From the chunk size stream_all_min() on, every non-resident expert of every layer streams in a fixed order through a
// ring_slots()-slot ring (nearly every expert is routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
constexpr int RING_MAX = 384;           // the arrays; the ring itself is ring_slots()
// The chunk size from which every expert streams: below it only the routed experts are staged.  Staging every
// non-resident expert costs the same whatever the chunk, so it pays only once most of them are routed anyway.
extern int64_t g_stream_all_min;
inline int64_t stream_all_min() { return g_stream_all_min; }
// The streamed ring's slots (one whole expert blob each, the same for every pack).  g_ring_depth caps the depth the
// next layout is laid out with (a prompt read beside decoding slots lends fewer cache slots with a shallower ring).
constexpr int kPrefillRing = 256;
// From kDeepRingTokens tokens on, a layer's attention half outlasts the copies a kPrefillRing-slot ring holds: the copy
// engine stops until the layer's experts start, and their walk then waits for the layer's last copies.  Such a chunk
// streams through a deeper ring (its slots come out of the same loan).
constexpr int kPrefillRingDeep = 384;
constexpr int64_t kDeepRingTokens = 16384;
extern int g_ring_depth;
bool fused_ring();
// (Lapilli) the current card at the first call (the primary) is a Volta one, sm_70 to sm_74
inline bool volta_primary() {
    static const bool volta = [] {
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        const int c = 10 * major + minor;
        return c >= 70 && c < 75;
    }();
    return volta;
}
// BASALT_COPY_AHEAD=0 turns off the next layer's routing guess and the copies ahead of it (ahead.cpp), =1 forces them;
// unset, off on a Volta card (volta_primary), where the attention's kernels run 2 to 3 times slower beside those copies
// (measured on 2x V100), on elsewhere
inline bool copy_ahead_on() {
    static const int env = [] {
        const char* e = std::getenv("BASALT_COPY_AHEAD");
        return e == nullptr ? -1 : (e[0] == '0' ? 0 : 1);
    }();
    if (env >= 0) return env == 1;
    return !volta_primary();
}
// (Lapilli) BASALT_PINNED_SKIP=0 turns off the skip of a prompt chunk's unused pinned expert copies (#489: the copy
// issuer waits on the host for each reused ring slot, then reads the layer's routing counts), =1 forces it; unset, off
// on a Volta card (volta_primary), on elsewhere. Flash-Next's prompt read on 2x V100, five runs alternated: at
// 16K the skip reads 1 386 / 1 389 tokens/s, without it 1 449 / 1 449 (v0.5 1 449); from 3K to 8K it gains 0.3 to 0.6 %
inline bool pinned_skip_on() {
    static const int env = [] {
        const char* e = std::getenv("BASALT_PINNED_SKIP");
        return e == nullptr ? -1 : (e[0] == '0' ? 0 : 1);
    }();
    if (env >= 0) return env == 1;
    return !volta_primary();
}
// A routed chunk of at least this many tokens sends the peer's activations right after up_mix (it waits for the peer), a
// smaller one behind the routing's copy (it waits for the main card's own experts); BASALT_PEER_EARLY_UPMIX_MIN, default 2560
inline int64_t early_act_upmix_min() {
    static const int64_t v = [] {
        const char* e = std::getenv("BASALT_PEER_EARLY_UPMIX_MIN");
        return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 2560;
    }();
    return v;
}
// (Lapilli) BASALT_PREFILL_RING overrides the streamed ring depth (clamped to [STAGE + 1, kPrefillRingDeep]).
// Unset: 64 on Volta (saves 736 MiB / ~402 cache slots at T=16384 with zero copy-engine stall), upstream defaults elsewhere.
inline int prefill_ring_cap(bool deep) {
    static const int env = [] {
        const char* e = std::getenv("BASALT_PREFILL_RING");
        return (e != nullptr && *e != '\0') ? std::atoi(e) : -1;
    }();
    if (env > 0) return std::max(STAGE + 1, std::min(env, kPrefillRingDeep));
    if (volta_primary()) return 64;
    return deep ? kPrefillRingDeep : kPrefillRing;
}
// (Lapilli) BASALT_VOLTA_FP16_MOE=0 disables Volta expert-local FP16 TC MoE (forces MMQ dp4a), =<min_T> (>0)
// sets minimum chunk token count T. Unset: enabled on Volta (sm_70..74) for T >= 1536, disabled elsewhere.
inline int64_t volta_fp16_moe_min_tokens() {
    static const int64_t v = []() -> int64_t {
        const char* e = std::getenv("BASALT_VOLTA_FP16_MOE");
        if (e != nullptr && *e != '\0') {
            const int64_t n = std::atoll(e);
            return n <= 0 ? std::numeric_limits<int64_t>::max() : n;
        }
        return volta_primary() ? (int64_t) 1536 : std::numeric_limits<int64_t>::max();
    }();
    return v;
}
bool volta_fp16_moe_enabled();
inline bool volta_fp16_moe_for(int64_t T) { return volta_fp16_moe_enabled() && T >= volta_fp16_moe_min_tokens(); }
// (a prompt peer's streamed share and the fused kernels' batches follow the ring's size: those keep 256)
inline int ring_slots(size_t T) {
    if ((int64_t) T < stream_all_min())
        return std::min(g_ring_depth, copy_ahead_on() ? STAGE + 2 * ahead_slots(T) : STAGE);
    const bool deep = (int64_t) T >= kDeepRingTokens && !fused_ring();
    return std::min(g_ring_depth, prefill_ring_cap(deep));
}
constexpr int DQ = 2;              // dequantized-expert ring (FP16 gate/up + down)
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

void up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const float* R, const float* rs,
            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream);
const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err);
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0);
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ld = 0);
extern double g_pinned_share;
}  // namespace basalt::prefill::detail
