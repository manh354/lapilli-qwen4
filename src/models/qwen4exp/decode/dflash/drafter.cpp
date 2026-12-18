// src/models/qwen4exp/decode/dflash/drafter.cpp - the DFlash 2 block drafter for qwen4exp on the V100 path.
#include "basalt/models/qwen4exp/decode/dflash.hpp"
#include "basalt/models/qwen4exp/decode/dflash_kernels.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace basalt::core {

namespace {
constexpr int64_t kH = 2048, kFF = 6144, kNLayer = 5, kNH = 16, kNKV = 2, kHD = 128, kRank = 256;
constexpr int64_t kBlock = 8, kCap = 2304, kGroup = 16, kGroups = kH / kGroup, kWin = 2048, kTop = 16;
constexpr float kEps = 1e-6f, kTheta = 1e7f;
constexpr int32_t kMaskId = 248077;
constexpr int kTapLayers[5] = {19, 23, 27, 31, 35};

#define DF_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { err = std::string("dflash: ") + #x + ": " + cudaGetErrorString(e_); return false; } } while (0)

struct TensorInfo { uint64_t off = 0, bytes = 0; std::vector<int64_t> shape; };

inline bool wants_f32(const std::string& n) {
    auto ends = [&](const char* s) { size_t l = std::strlen(s); return n.size() >= l && n.compare(n.size() - l, l, s) == 0; };
    return ends("norm.weight") || ends(".base");
}

bool parse_header(const std::string& hdr, std::map<std::string, TensorInfo>& out, std::string& err) {
    size_t i = 0, n = hdr.size();
    auto fail = [&](const char* m) { err = m; return false; };
    while (i < n) {
        while (i < n && (hdr[i] == ',' || hdr[i] == ' ' || hdr[i] == '\n' || hdr[i] == '{' || hdr[i] == '}')) i++;
        if (i >= n) break;
        if (hdr[i] != '"') return fail("dflash header: expected key");
        size_t ks = ++i; while (i < n && hdr[i] != '"') i++;
        std::string key = hdr.substr(ks, i - ks); i++;
        if (i < n && hdr[i] == ':') i++;
        if (key == "__metadata__") { int depth = 0; bool instr = false; for (; i < n; ++i) { char c = hdr[i]; if (instr) { if (c == '"' && hdr[i-1] != '\\') instr = false; continue; } if (c == '"') { instr = true; continue; } if (c == '{' || c == '[') depth++; else if (c == '}' || c == ']') { depth--; if (depth == 0) { i++; break; } } } continue; }
        if (i >= n || hdr[i] != '{') return fail("dflash header: expected { for tensor");
        i++;
        TensorInfo ti; bool have_off = false, have_dt = false;
        while (i < n && hdr[i] != '}') {
            while (i < n && (hdr[i] == ',' || hdr[i] == ' ')) i++;
            if (hdr[i] == '}') break;
            if (hdr[i] != '"') return fail("dflash header: expected field key");
            size_t fs = ++i; while (i < n && hdr[i] != '"') i++;
            std::string f = hdr.substr(fs, i - fs); i++;
            if (i < n && hdr[i] == ':') i++;
            if (f == "dtype") {
                if (i >= n || hdr[i] != '"') return fail("dflash header: dtype string");
                size_t vs = ++i; while (i < n && hdr[i] != '"') i++;
                std::string dt = hdr.substr(vs, i - vs); i++;
                if (dt != "F16") return fail("dflash header: unsupported dtype (want F16)");
                have_dt = true;
            } else if (f == "shape") {
                if (i >= n || hdr[i] != '[') return fail("dflash header: shape [");
                i++;
                while (i < n && hdr[i] != ']') {
                    while (i < n && (hdr[i] == ',' || hdr[i] == ' ')) i++;
                    if (hdr[i] == ']') break;
                    int64_t v = 0; while (i < n && hdr[i] >= '0' && hdr[i] <= '9') { v = v * 10 + (hdr[i] - '0'); i++; }
                    ti.shape.push_back(v);
                }
                i++;
            } else if (f == "data_offsets") {
                if (i >= n || hdr[i] != '[') return fail("dflash header: data_offsets [");
                i++;
                while (i < n && hdr[i] == ' ') i++;
                uint64_t a = 0; while (i < n && hdr[i] >= '0' && hdr[i] <= '9') { a = a * 10 + (hdr[i] - '0'); i++; }
                while (i < n && (hdr[i] == ',' || hdr[i] == ' ')) i++;
                uint64_t b = 0; while (i < n && hdr[i] >= '0' && hdr[i] <= '9') { b = b * 10 + (hdr[i] - '0'); i++; }
                while (i < n && hdr[i] != ']') i++;
                i++;
                ti.off = a; ti.bytes = b - a; have_off = true;
            } else {
                if (i < n && hdr[i] == '"') { i++; while (i < n && hdr[i] != '"') i++; i++; }
                else { while (i < n && hdr[i] != ',' && hdr[i] != '}') i++; }
            }
        }
        if (i < n && hdr[i] == '}') i++;
        if (!have_off || !have_dt) return fail("dflash header: tensor missing fields");
        uint64_t prod = 1; for (int64_t d : ti.shape) prod *= (uint64_t) d;
        if (prod * 2 != ti.bytes) { err = "dflash header: " + key + " shape/bytes mismatch"; return false; }
        out[key] = ti;
    }
    return true;
}
}  // namespace

struct DflashDrafter::Impl {
    const NativeHead* head = nullptr;
    int64_t n_vocab = 0;
    cudaStream_t st = nullptr;       // the drafter's own stream (the engine's q8/mmvq calls need a non-null stream)
    bool ready = false;
    // projection matrices as Q8_0 (ggml block_q8_0 rows) in one device arena, and q8_1 activation scratch for them
    struct Wq { uint8_t* d = nullptr; int n_out = 0, n_in = 0; };
    std::map<std::string, Wq> wq;
    uint8_t* wq_arena = nullptr;
    void* wq_xq = nullptr;
    std::map<std::string, float*> f32;
    // selector codebooks: int8 [vocab][rank] rows with one float scale per row (value = q * scale)
    int8_t* pred_q8 = nullptr;
    int8_t* succ_q8 = nullptr;
    float* pred_scale = nullptr;
    float* succ_scale = nullptr;

    float* v_taps = nullptr;            // [5][8][H]
    uint16_t* p_ring = nullptr;         // [5][cap][H] bf16
    uint16_t* kc = nullptr, *vc = nullptr;  // [5][cap][2][128] fp16
    float *dacc = nullptr, *uctx = nullptr, *xctx = nullptr, *kctx = nullptr, *vctx = nullptr;
    int32_t* d_pos = nullptr;           // [2048*3]
    // block scratch
    float *x = nullptr, *u = nullptr, *dyn = nullptr, *bh = nullptr, *q = nullptr, *k = nullptr, *v = nullptr,
          *qo = nullptr, *ao = nullptr, *o = nullptr, *c = nullptr, *fin = nullptr, *gate = nullptr, *up = nullptr,
          *hh = nullptr, *down = nullptr, *xn = nullptr, *hsel = nullptr, *tmp = nullptr, *attn_scr = nullptr;
    float* logits = nullptr;
    float* lp_out = nullptr, *lp_scr = nullptr;
    void* xq = nullptr;
    int32_t *d_tok8 = nullptr, *d_anchor = nullptr, *d_ids = nullptr;
    float* d_conf = nullptr;

    const float* f(const std::string& n) const { return f32.at(n); }

    bool gemm(const std::string& name, const float* X, float* Y, int rows, int out, int in, std::string& err) {
        // Y[rows][out] = X[rows][in] . W[out][in]^T  (Q8_0 weights . q8_1 activations, F32 accumulate)
        const auto it = wq.find(name);
        if (it == wq.end()) { err = "dflash: missing weight " + name; return false; }
        const Wq& W = it->second;
        if (W.n_out != out || W.n_in != in) { err = "dflash: weight shape mismatch " + name; return false; }
        for (int r0 = 0; r0 < rows; r0 += (int) kBlock) {
            const int rc = std::min<int>((int) kBlock, rows - r0);
            kernels::native_quantize_q8_1(X + (size_t) r0 * (size_t) in, wq_xq, in, rc, st);
            kernels::native_q8_0_mmvq(W.d, wq_xq, Y + (size_t) r0 * (size_t) out, in, out, rc, st);
        }
        return true;
    }

    bool build_context(int64_t pos0, int rows, std::string& err) {
        // dacc [rows][H] holds the sum of the five fc projections; uctx gets rms(hidden_norm)
        kernels::rms_norm_rows(dacc, f("dflash.hidden_norm.weight"), uctx, rows, kH, kEps, st);
        std::vector<int32_t> p3((size_t) rows * 3);
        for (int t = 0; t < rows; ++t) { p3[(size_t) t * 3] = p3[(size_t) t * 3 + 1] = p3[(size_t) t * 3 + 2] = (int32_t) (pos0 + t); }
        cudaMemcpyAsync(d_pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        kernels::RopeSpec rope; rope.rot = kHD; rope.theta = kTheta;
        for (int l = 0; l < kNLayer; ++l) {
            const std::string p = "dflash.blk." + std::to_string(l) + ".";
            if (!gemm(p + "attn_k.weight", uctx, kctx, rows, 256, kH, err)) return false;
            if (!gemm(p + "attn_v.weight", uctx, vctx, rows, 256, kH, err)) return false;
            kernels::attn_qk_prepare(nullptr, kctx, vctx, nullptr, f(p + "attn_k_norm.weight"), kEps, rope, d_pos, rows, 0,
                                     kNKV, nullptr, kc + (size_t) l * kCap * kNKV * kHD, vc + (size_t) l * kCap * kNKV * kHD,
                                     pos0, st, (int) kHD, false, kCap);
        }
        return true;
    }

    static int attn_mode() {   // 0: base non-causal sliding (dense convention); 1: causal; 2: non-causal full context
        static const int m = [] {
            const char* e = std::getenv("DFLASH_ATTN");
            if (e == nullptr) return 0;
            if (std::strcmp(e, "causal") == 0) return 1;
            if (std::strcmp(e, "full") == 0) return 2;
            return 0;
        }();
        return m;
    }
    int draft_block(int64_t pos, int32_t anchor, int32_t* drafts, float* conf, int max_drafts, std::string& err) {
        const NativeEmbed* ne = native_embed();
        if (ne == nullptr) { err = "dflash: no native embedding table"; return false; }
        int32_t tok_h[kBlock]; tok_h[0] = anchor;
        for (int i = 1; i < (int) kBlock; ++i) tok_h[i] = kMaskId;
        cudaMemcpyAsync(d_tok8, tok_h, sizeof(tok_h), cudaMemcpyHostToDevice, st);
        ne->gather_dev(d_tok8, kBlock, x, st);   // x [8][H] F32 (raw token embeddings)
        std::vector<int32_t> pb((size_t) kBlock * 3);
        for (int t = 0; t < (int) kBlock; ++t) pb[(size_t) t * 3] = pb[(size_t) t * 3 + 1] = pb[(size_t) t * 3 + 2] = (int32_t) (pos + t);
        cudaMemcpyAsync(d_pos, pb.data(), pb.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        kernels::RopeSpec rope; rope.rot = kHD; rope.theta = kTheta;
        for (int l = 0; l < kNLayer; ++l) {
            const std::string p = "dflash.blk." + std::to_string(l) + ".";
            kernels::rms_norm_rows(x, f(p + "attn_norm.weight"), u, kBlock, kH, kEps, st);
            if (!gemm(p + "attn_conv.weight", u, dyn, kBlock, 512, kH, err)) return false;
            kernels::dyn_conv2(u, dyn, 512, f(p + "attn_conv.base"), bh, kBlock, kH, kGroup, st);
            if (!gemm(p + "attn_q.weight", bh, q, kBlock, kH, kH, err)) return false;
            if (!gemm(p + "attn_k.weight", bh, k, kBlock, 256, kH, err)) return false;
            if (!gemm(p + "attn_v.weight", bh, v, kBlock, 256, kH, err)) return false;
            kernels::attn_qk_prepare(q, k, v, f(p + "attn_q_norm.weight"), f(p + "attn_k_norm.weight"), kEps, rope, d_pos,
                                     kBlock, (int) kNH, (int) kNKV, qo, kc + (size_t) l * kCap * kNKV * kHD,
                                     vc + (size_t) l * kCap * kNKV * kHD, pos, st, (int) kHD, false, kCap);
            // attention over the block rows: DFLASH_ATTN=base (non-causal, dense drafter's convention: row t sees
            // [t, pos+8)), =causal (row t sees [pos+t-2047, pos+t+1)) or =full (all rows see [0, pos+8))
            const int64_t window = std::min<int64_t>(kWin, pos - 0 + 1);
            if (attn_mode() == 1) {
                kernels::gqa_window_attn_causal(qo, kc + (size_t) l * kCap * kNKV * kHD, vc + (size_t) l * kCap * kNKV * kHD,
                                                (int) kNH, (int) kNKV, (int) kHD, pos, (int) kBlock, pos + kBlock, kWin, kCap,
                                                attn_scr, kCap, ao, st);
            } else if (attn_mode() == 2) {
                kernels::gqa_window_attn(qo, kc + (size_t) l * kCap * kNKV * kHD, vc + (size_t) l * kCap * kNKV * kHD,
                                         (int) kNH, (int) kNKV, (int) kHD, pos, (int) kBlock, pos + kBlock, pos + kBlock, kCap,
                                         attn_scr, kCap, ao, st);
            } else {
                kernels::gqa_window_attn(qo, kc + (size_t) l * kCap * kNKV * kHD, vc + (size_t) l * kCap * kNKV * kHD,
                                         (int) kNH, (int) kNKV, (int) kHD, pos, (int) kBlock, pos + kBlock, window, kCap,
                                         attn_scr, kCap, ao, st);
            }
            if (!gemm(p + "attn_output.weight", ao, o, kBlock, kH, kH, err)) return false;
            kernels::dyn_conv2(o, dyn + 2 * kGroups, 512, f(p + "attn_conv.base") + 2 * kH, c, kBlock, kH, kGroup, st);
            kernels::add_scaled(x, c, nullptr, kBlock * kH, st);
            kernels::rms_norm_rows(x, f(p + "post_attention_norm.weight"), u, kBlock, kH, kEps, st);
            if (!gemm(p + "ffn_conv.weight", u, dyn, kBlock, 512, kH, err)) return false;
            kernels::dyn_conv2(u, dyn, 512, f(p + "ffn_conv.base"), fin, kBlock, kH, kGroup, st);
            if (!gemm(p + "ffn_gate.weight", fin, gate, kBlock, kFF, kH, err)) return false;
            if (!gemm(p + "ffn_up.weight", fin, up, kBlock, kFF, kH, err)) return false;
            kernels::swiglu_scaled(gate, up, nullptr, nullptr, hh, kBlock, kFF, kFF, st);
            if (!gemm(p + "ffn_down.weight", hh, down, kBlock, kH, kFF, err)) return false;
            kernels::dyn_conv2(down, dyn + 2 * kGroups, 512, f(p + "ffn_conv.base") + 2 * kH, c, kBlock, kH, kGroup, st);
            kernels::add_scaled(x, c, nullptr, kBlock * kH, st);
        }
        kernels::rms_norm_rows(x, f("dflash.norm.weight"), xn, kBlock, kH, kEps, st);
        if (!gemm("dflash.selector.hidden.weight", xn, hsel, kBlock, kRank, kH, err)) return false;
        // the target's head over block rows 1..7 (mask slots) -> logits [7][n_vocab]
        const int nrows = (int) (kBlock - 1);
        kernels::native_quantize_q8_1(xn + kH, xq, (int) kH, nrows, st);
        try {
            if (head->planes()) kernels::q80p_mmvq(head->weights(), xq, logits, (int) kH, (int) n_vocab, nrows, st);
            else kernels::native_mmvq(head->type(), head->weights(), xq, logits, (int) kH, (int) n_vocab, nrows, st);
        } catch (const std::exception& e) { err = std::string("dflash: head: ") + e.what(); return false; }
        const size_t lp_scratch = kernels::row_logprobs_scratch_floats(nrows, (int) n_vocab);
        if (lp_scr == nullptr) DF_CK(cudaMalloc(&lp_scr, lp_scratch * sizeof(float)));
        kernels::row_logprobs(logits, nrows, (int) n_vocab, d_tok8 + 1, (int) kTop, lp_out, lp_scr, st);
        cudaMemcpyAsync(d_anchor, &anchor, sizeof(anchor), cudaMemcpyHostToDevice, st);
        kernels::CandidateDraw draw;
        kernels::candidate_path_q8(lp_out, kernels::kLogprobStride, (int) kTop, hsel + kRank, pred_q8, pred_scale, succ_q8,
                                   succ_scale, (int) kRank, d_anchor, nrows, d_ids, d_conf, draw, st);
        DF_CK(cudaStreamSynchronize(st));
        int32_t ids_h[kBlock - 1]; float conf_h[kBlock - 1];
        cudaMemcpy(ids_h, d_ids, sizeof(ids_h), cudaMemcpyDeviceToHost);
        cudaMemcpy(conf_h, d_conf, sizeof(conf_h), cudaMemcpyDeviceToHost);
        const int out_n = std::min(nrows, max_drafts);
        for (int i = 0; i < out_n; ++i) { drafts[i] = ids_h[i]; if (conf != nullptr) conf[i] = conf_h[i]; }
        return out_n;
    }
};

DflashDrafter::DflashDrafter() : impl_(new Impl()) {}
DflashDrafter::~DflashDrafter() { clear(); delete impl_; impl_ = nullptr; }

DflashDrafter& DflashDrafter::instance() { static DflashDrafter d; return d; }
bool DflashDrafter::loaded() const { return impl_ != nullptr && impl_->ready; }

void DflashDrafter::clear() {
    if (impl_ == nullptr) return;
    Impl& m = *impl_;
    if (m.st) { cudaStreamDestroy(m.st); m.st = nullptr; }
    for (auto& kv : m.f32) if (kv.second) cudaFree(kv.second);
    m.f32.clear();
    if (m.wq_arena) cudaFree(m.wq_arena);
    m.wq_arena = nullptr;
    m.wq.clear();
    void* bufs[] = {m.wq_xq, m.pred_q8, m.succ_q8, m.pred_scale, m.succ_scale, m.v_taps, m.p_ring, m.kc, m.vc, m.dacc, m.uctx,
                    m.xctx, m.kctx, m.vctx, m.d_pos, m.x, m.u, m.dyn, m.bh, m.q, m.k, m.v, m.qo, m.ao, m.o, m.c, m.fin, m.gate,
                    m.up, m.hh, m.down, m.xn, m.hsel, m.tmp, m.attn_scr, m.logits, m.lp_out, m.lp_scr, m.xq, m.d_tok8, m.d_anchor,
                    m.d_ids, m.d_conf};
    for (void* b : bufs) if (b) cudaFree(b);
    m.wq_xq = nullptr; m.pred_q8 = m.succ_q8 = nullptr; m.pred_scale = m.succ_scale = nullptr;
    m.v_taps = nullptr; m.p_ring = nullptr; m.kc = m.vc = nullptr;
    m.dacc = m.uctx = m.xctx = m.kctx = m.vctx = nullptr; m.d_pos = nullptr;
    m.x = m.u = m.dyn = m.bh = m.q = m.k = m.v = m.qo = m.ao = m.o = m.c = m.fin = m.gate = m.up = m.hh = m.down = m.xn =
        m.hsel = m.tmp = m.attn_scr = nullptr;
    m.logits = m.lp_out = m.lp_scr = nullptr; m.xq = nullptr; m.d_tok8 = m.d_anchor = m.d_ids = nullptr; m.d_conf = nullptr;
    m.head = nullptr;
    m.ready = false;
}

float* DflashDrafter::verify_taps() const { return impl_ && impl_->v_taps ? impl_->v_taps : nullptr; }
uint16_t* DflashDrafter::prompt_ring() const { return impl_ && impl_->p_ring ? impl_->p_ring : nullptr; }
int64_t DflashDrafter::prompt_cap() const { return kCap; }
void DflashDrafter::reset() {}

bool DflashDrafter::load(const FileRange& sec, const NativeHead* head, int64_t n_embd, int64_t n_vocab, std::string& err) {
    Impl& m = *impl_;
    err.clear();
    if (loaded()) return true;
    if (n_embd != kH || n_vocab <= 0) { err = "dflash: unsupported geometry"; return false; }
    if (head == nullptr || !head->loaded()) { err = "dflash: the native head (output.weight) is required"; return false; }
    if (sec.empty() || !sec.exists()) { err = "dflash: the dflash section is missing"; return false; }
    const uint64_t size = sec.size();
    std::ifstream f(sec.path, std::ios::binary);
    if (!f) { err = "dflash: cannot open " + sec.path; return false; }
    f.seekg((std::streamoff) sec.offset);
    uint64_t hlen = 0; f.read((char*) &hlen, 8);
    if (!f || hlen == 0 || hlen > (64u << 20) || 8 + hlen > size) { err = "dflash: bad section header"; return false; }
    std::string hdr(hlen, 0); f.read(&hdr[0], (std::streamsize) hlen);
    std::map<std::string, TensorInfo> ts;
    if (!parse_header(hdr, ts, err)) return false;
    if (ts.size() != 85) { err = "dflash: expected 85 tensors, got " + std::to_string(ts.size()); return false; }
    // placed layout: 256-aligned blob offsets
    uint64_t at = 0;
    std::map<std::string, uint64_t> placed;
    for (auto& kv : ts) { uint64_t a = (at + 255) & ~(uint64_t) 255; placed[kv.first] = a; at = a + kv.second.bytes; }
    std::vector<uint8_t> host(at);
    const uint64_t data_start = sec.offset + 8 + hlen;
    for (auto& kv : ts) {
        f.clear(); f.seekg((std::streamoff) (data_start + kv.second.off));
        f.read((char*) (host.data() + placed[kv.first]), (std::streamsize) kv.second.bytes);
        if (!f) { err = "dflash: short read of " + kv.first; return false; }
    }
    // Split the tensors by use: norms and the conv bases stay F32; projection matrices become Q8_0 rows
    // (ggml block_q8_0: fp16 d + 32 int8, 34 bytes per 32 values); the selector codebooks become int8 rows with one
    // float scale per row.  The F16 staging copy is then dropped: nothing keeps F16 weights on the device.
    std::vector<std::pair<std::string, std::vector<float>>> f32host;
    std::vector<int8_t> pred_h, succ_h;
    std::vector<float> pred_s_h, succ_s_h;
    std::vector<uint8_t> q8host;
    struct QMacro { std::string name; uint64_t off; int n_out, n_in; };
    std::vector<QMacro> qmacros;
    for (auto& kv : ts) {
        const std::string& name = kv.first;
        const TensorInfo& ti = kv.second;
        const uint8_t* src = host.data() + placed[name];
        if (wants_f32(name)) {
            std::vector<float> v(ti.bytes / 2);
            const __half* hs = (const __half*) src;
            for (size_t i = 0; i < v.size(); ++i) v[i] = __half2float(hs[i]);
            f32host.emplace_back(name, std::move(v));
        } else if (name == "dflash.selector.pred" || name == "dflash.selector.succ") {
            const int64_t rows = ti.shape[0], cols = ti.shape[1];
            std::vector<int8_t> q((size_t) rows * (size_t) cols);
            std::vector<float> sc((size_t) rows);
            const __half* hs = (const __half*) src;
            for (int64_t r = 0; r < rows; ++r) {
                const __half* row = hs + r * cols;
                float amax = 0.f;
                for (int64_t i = 0; i < cols; ++i) { const float a = std::fabs(__half2float(row[i])); if (a > amax) amax = a; }
                if (amax > 0.f) {
                    const float scale = amax / 127.0f;
                    const float inv = 1.0f / scale;
                    sc[(size_t) r] = scale;
                    for (int64_t i = 0; i < cols; ++i) {
                        const int qv = (int) std::lrintf(__half2float(row[i]) * inv);
                        q[(size_t) r * (size_t) cols + (size_t) i] = (int8_t) (qv < -127 ? -127 : qv > 127 ? 127 : qv);
                    }
                } else {
                    sc[(size_t) r] = 0.f;
                }
            }
            if (name == "dflash.selector.pred") { pred_h = std::move(q); pred_s_h = std::move(sc); }
            else { succ_h = std::move(q); succ_s_h = std::move(sc); }
        } else if (name.size() >= 7 && name.compare(name.size() - 7, 7, ".weight") == 0 && ti.shape.size() == 2) {
            const int64_t n_out = ti.shape[0], n_in = ti.shape[1];
            if (n_in % 32 != 0) { err = "dflash: weight row not a multiple of 32: " + name; return false; }
            const uint64_t off = ((uint64_t) q8host.size() + 255) & ~(uint64_t) 255;
            q8host.resize(off + (uint64_t) n_out * (uint64_t) (n_in / 32) * 34);
            const __half* hs = (const __half*) src;
            uint8_t* dst = q8host.data() + off;
            for (int64_t r = 0; r < n_out; ++r) {
                for (int64_t b = 0; b < n_in; b += 32) {
                    const __half* blk = hs + r * n_in + b;
                    float amax = 0.f;
                    for (int i = 0; i < 32; ++i) { const float a = std::fabs(__half2float(blk[i])); if (a > amax) amax = a; }
                    const __half dh = __float2half_rn(amax / 127.0f);
                    const float dq = __half2float(dh);
                    const float inv = dq > 0.f ? 1.0f / dq : 0.0f;
                    std::memcpy(dst, &dh, 2);
                    int8_t* qs = (int8_t*) (dst + 2);
                    for (int i = 0; i < 32; ++i) {
                        const int qv = (int) std::lrintf(__half2float(blk[i]) * inv);
                        qs[i] = (int8_t) (qv < -127 ? -127 : qv > 127 ? 127 : qv);
                    }
                    dst += 34;
                }
            }
            qmacros.push_back({name, off, (int) n_out, (int) n_in});
        } else {
            err = "dflash: unexpected tensor " + name;
            return false;
        }
    }
    m.n_vocab = n_vocab;
    m.head = head;
    if (cudaStreamCreateWithFlags(&m.st, cudaStreamNonBlocking) != cudaSuccess) { err = "dflash: stream creation failed"; return false; }
    if (q8host.empty()) { err = "dflash: no projection weights found"; return false; }
    if (cudaMalloc((void**) &m.wq_arena, q8host.size()) != cudaSuccess ||
        cudaMemcpy(m.wq_arena, q8host.data(), q8host.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash: quantized weight upload failed"; return false;
    }
    for (auto& qm : qmacros) m.wq[qm.name] = Impl::Wq{m.wq_arena + qm.off, qm.n_out, qm.n_in};
    for (auto& kv : f32host) {
        float* d = nullptr;
        if (cudaMalloc((void**) &d, kv.second.size() * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(d, kv.second.data(), kv.second.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash: f32 tensor upload failed"; return false;
        }
        m.f32[kv.first] = d;
    }
    if (pred_h.empty() || succ_h.empty()) { err = "dflash: selector codebooks missing"; return false; }
    DF_CK(cudaMalloc((void**) &m.pred_q8, pred_h.size()));
    DF_CK(cudaMalloc((void**) &m.succ_q8, succ_h.size()));
    DF_CK(cudaMemcpy(m.pred_q8, pred_h.data(), pred_h.size(), cudaMemcpyHostToDevice));
    DF_CK(cudaMemcpy(m.succ_q8, succ_h.data(), succ_h.size(), cudaMemcpyHostToDevice));
    DF_CK(cudaMalloc((void**) &m.pred_scale, pred_s_h.size() * sizeof(float)));
    DF_CK(cudaMalloc((void**) &m.succ_scale, succ_s_h.size() * sizeof(float)));
    DF_CK(cudaMemcpy(m.pred_scale, pred_s_h.data(), pred_s_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    DF_CK(cudaMemcpy(m.succ_scale, succ_s_h.data(), succ_s_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    DF_CK(cudaMalloc(&m.wq_xq, kernels::native_q8_1_bytes((int) kFF, (int) kBlock)));
    // buffers
    DF_CK(cudaMalloc(&m.v_taps, (size_t) 5 * kMaxT * kH * sizeof(float)));
    DF_CK(cudaMemset(m.v_taps, 0, (size_t) 5 * kMaxT * kH * sizeof(float)));
    DF_CK(cudaMalloc(&m.p_ring, (size_t) 5 * kCap * kH * 2));
    DF_CK(cudaMemset(m.p_ring, 0, (size_t) 5 * kCap * kH * 2));
    DF_CK(cudaMalloc(&m.kc, (size_t) kNLayer * kCap * kNKV * kHD * 2));
    DF_CK(cudaMalloc(&m.vc, (size_t) kNLayer * kCap * kNKV * kHD * 2));
    const int64_t mxt = 2048;
    m.dacc = nullptr; m.uctx = nullptr; m.xctx = nullptr; m.kctx = nullptr; m.vctx = nullptr;
    auto falloc = [&](float** pp, size_t n) -> bool { if (cudaMalloc((void**) pp, n * sizeof(float)) != cudaSuccess) { err = "dflash: scratch allocation failed"; return false; } return true; };
    if (!falloc(&m.dacc, mxt * kH) || !falloc(&m.uctx, mxt * kH) || !falloc(&m.xctx, mxt * kH) ||
        !falloc(&m.kctx, mxt * 256) || !falloc(&m.vctx, mxt * 256)) return false;
    DF_CK(cudaMalloc(&m.d_pos, (size_t) mxt * 3 * sizeof(int32_t)));
    // block scratch
    auto blk = [&](float** pp, size_t n) -> bool { return falloc(pp, n); };
    if (!blk(&m.x, kBlock * kH) || !blk(&m.u, kBlock * kH) || !blk(&m.dyn, kBlock * 512) || !blk(&m.bh, kBlock * kH) ||
        !blk(&m.q, kBlock * kH) || !blk(&m.k, kBlock * 256) || !blk(&m.v, kBlock * 256) || !blk(&m.qo, kBlock * kH) ||
        !blk(&m.ao, kBlock * kH) || !blk(&m.o, kBlock * kH) || !blk(&m.c, kBlock * kH) || !blk(&m.fin, kBlock * kH) ||
        !blk(&m.gate, kBlock * kFF) || !blk(&m.up, kBlock * kFF) || !blk(&m.hh, kBlock * kFF) || !blk(&m.down, kBlock * kH) ||
        !blk(&m.xn, kBlock * kH) || !blk(&m.hsel, kBlock * kRank) || !blk(&m.tmp, kBlock * kH) ||
        !blk(&m.logits, (size_t) 7 * n_vocab) || !blk(&m.lp_out, 7 * kernels::kLogprobStride)) return false;
    const size_t scf = kernels::gqa_decode_scratch_floats(kCap, (int) kBlock, (int) kNH, (int) kHD);
    if (!falloc(&m.attn_scr, scf)) return false;
    DF_CK(cudaMalloc(&m.xq, kernels::native_q8_1_bytes((int) kH, (int) kBlock)));
    DF_CK(cudaMalloc(&m.d_tok8, kBlock * sizeof(int32_t)));
    DF_CK(cudaMalloc(&m.d_anchor, sizeof(int32_t)));
    DF_CK(cudaMalloc(&m.d_ids, kBlock * sizeof(int32_t)));
    DF_CK(cudaMalloc(&m.d_conf, kBlock * sizeof(float)));
    DF_CK(cudaStreamSynchronize(m.st));
    m.ready = true;
    basalt::log::info("dflash",
                      "DFlash 2 block drafter loaded: 85 tensors, Q8_0 weights %.1f MiB + int8 codebooks %.1f MiB "
                      "(%u projection matrices; no F16 copy kept)",
                      (double) q8host.size() / 1048576.0,
                      (double) (pred_h.size() + succ_h.size() + (pred_s_h.size() + succ_s_h.size()) * sizeof(float)) / 1048576.0,
                      (unsigned) qmacros.size());
    return true;
}

bool DflashDrafter::prompt_context(int64_t n_prompt, std::string& err) {
    Impl& m = *impl_;
    if (!loaded()) { err = "dflash: not loaded"; return false; }
    err.clear();
    const int64_t n = std::min<int64_t>(std::min<int64_t>(n_prompt, kWin), kCap);
    if (n <= 0) return true;
    const int64_t pos0 = n_prompt - n;
    for (int j = 0; j < 5; ++j) {
        kernels::dflash_gather_bf16_f32(m.p_ring + (size_t) j * kCap * kH, kCap, pos0, n, (int64_t) kH, m.xctx, m.st);
        // n rows can exceed the block scratch (tmp is kBlock rows): uctx is mxt rows and free until build_context
        if (!m.gemm("dflash.fc." + std::to_string(j) + ".weight", m.xctx, m.uctx, (int) n, (int) kH, (int) kH, err)) return false;
        if (j == 0) { DF_CK(cudaMemcpyAsync(m.dacc, m.uctx, (size_t) n * kH * sizeof(float), cudaMemcpyDeviceToDevice, m.st)); }
        else kernels::add_scaled(m.dacc, m.uctx, nullptr, n * kH, m.st);
    }
    if (!m.build_context(pos0, (int) n, err)) return false;
    DF_CK(cudaStreamSynchronize(m.st));
    basalt::log::info("dflash", "prompt context built: %lld positions from %lld to %lld", (long long) n, (long long) pos0,
                      (long long) (pos0 + n - 1));
    return true;
}

int DflashDrafter::after_window(int64_t pos0, int kept, int32_t anchor, int32_t* drafts, float* conf, int max_drafts, std::string& err) {
    Impl& m = *impl_;
    if (!loaded()) { err = "dflash: not loaded"; return -1; }
    err.clear();
    if (kept < 1 || kept > kMaxT) { err = "dflash: kept rows out of range"; return -1; }
    // dacc = sum over the five target layers of fc_j . h_j   (h_j rows 0..kept-1 of the verify tap buffer)
    for (int j = 0; j < 5; ++j) {
        if (!m.gemm("dflash.fc." + std::to_string(j) + ".weight", m.v_taps + (size_t) j * kMaxT * kH, m.tmp, kept, (int) kH,
                    (int) kH, err)) return -1;
        if (j == 0) { DF_CK(cudaMemcpyAsync(m.dacc, m.tmp, (size_t) kept * kH * sizeof(float), cudaMemcpyDeviceToDevice, m.st)); }
        else kernels::add_scaled(m.dacc, m.tmp, nullptr, kept * kH, m.st);
    }
    if (!m.build_context(pos0, kept, err)) return -1;
    const int n = m.draft_block(pos0 + kept, anchor, drafts, conf, max_drafts, err);
    return n;
}

}  // namespace basalt::core
