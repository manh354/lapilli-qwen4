// src/models/qwen4exp/decode/dfly2/drafter.cpp - the DFly2-QSA block drafter for qwen4exp on the V100 path.
#include "basalt/models/qwen4exp/decode/dfly2.hpp"
#include "basalt/models/qwen4exp/decode/dfly2_kernels.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace basalt::core {

namespace {
constexpr int64_t kH = 2048, kFF = 6144, kNLayer = 5, kNH = 16, kNKV = 2, kHD = 256, kBlock = 8;
constexpr float kEps = 1e-6f, kTheta = 1e7f;
constexpr int32_t kMaskId = 248077;
constexpr int64_t kCtxCap = 2051 + 8;
constexpr const char* kPfx = "dfly2.";

struct TensorInfo { uint64_t off = 0, bytes = 0; std::vector<int64_t> shape; };

bool parse_header(const std::string& hdr, std::map<std::string, TensorInfo>& out, std::string& err) {
    size_t i = 0, n = hdr.size();
    auto fail = [&](const char* m) { err = m; return false; };
    while (i < n) {
        while (i < n && (hdr[i] == ',' || hdr[i] == ' ' || hdr[i] == '\n' || hdr[i] == '{' || hdr[i] == '}')) i++;
        if (i >= n) break;
        if (hdr[i] != '"') return fail("dfly2 header: expected key");
        size_t ks = ++i; while (i < n && hdr[i] != '"') i++;
        std::string key = hdr.substr(ks, i - ks); i++;
        if (i < n && hdr[i] == ':') i++;
        while (i < n && (hdr[i] == ' ' || hdr[i] == '\t' || hdr[i] == '\n')) i++;
        if (key == "__metadata__") { int depth = 0; bool instr = false; for (; i < n; ++i) { char c = hdr[i]; if (instr) { if (c == '"' && hdr[i-1] != '\\') instr = false; continue; } if (c == '"') { instr = true; continue; } if (c == '{' || c == '[') depth++; else if (c == '}' || c == ']') { depth--; if (depth == 0) { i++; break; } } } continue; }
        if (i >= n || hdr[i] != '{') return fail("dfly2 header: expected { for tensor");
        i++;
        TensorInfo ti; bool have_off = false, have_dt = false;
        while (i < n && hdr[i] != '}') {
            while (i < n && (hdr[i] == ',' || hdr[i] == ' ')) i++;
            if (hdr[i] == '}') break;
            if (hdr[i] != '"') return fail("dfly2 header: expected field key");
            size_t fs = ++i; while (i < n && hdr[i] != '"') i++;
            std::string f = hdr.substr(fs, i - fs); i++;
            if (i < n && hdr[i] == ':') i++;
            while (i < n && (hdr[i] == ' ' || hdr[i] == '\t' || hdr[i] == '\n')) i++;
            if (f == "dtype") {
                if (i >= n || hdr[i] != '"') return fail("dfly2 header: dtype string");
                size_t vs = ++i; while (i < n && hdr[i] != '"') i++;
                std::string dt = hdr.substr(vs, i - vs); i++;
                if (dt != "F16") return fail("dfly2 header: unsupported dtype (want F16)");
                have_dt = true;
            } else if (f == "shape") {
                if (i >= n || hdr[i] != '[') return fail("dfly2 header: shape [");
                i++;
                while (i < n && hdr[i] != ']') {
                    while (i < n && (hdr[i] == ',' || hdr[i] == ' ')) i++;
                    if (hdr[i] == ']') break;
                    int64_t v = 0; while (i < n && hdr[i] >= '0' && hdr[i] <= '9') { v = v * 10 + (hdr[i] - '0'); i++; }
                    ti.shape.push_back(v);
                }
                i++;
            } else if (f == "data_offsets") {
                if (i >= n || hdr[i] != '[') return fail("dfly2 header: data_offsets [");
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
                else if (i < n && hdr[i] == '[') { int depth = 1; i++; while (i < n && depth) { if (hdr[i] == '[') depth++; else if (hdr[i] == ']') depth--; i++; } }
            }
        }
        if (i < n && hdr[i] == '}') i++;
        if (!have_off || !have_dt) return fail("dfly2 header: tensor missing fields");
        uint64_t prod = 1; for (int64_t d : ti.shape) prod *= (uint64_t) d;
        if (prod * 2 != ti.bytes) { err = "dfly2 header: " + key + " shape/bytes mismatch"; return false; }
        out[key] = ti;
    }
    return true;
}

// is this 1-D weight a (zero-centred) norm, so its gamma is 1 + w?
bool is_norm(const std::string& n, const TensorInfo& ti) {
    if (ti.shape.size() != 1) return false;
    if (n == "dfly2.mtp_fusion.gate" || n == "dfly2.confidence_head.proj.bias") return false;
    return true;
}
}  // namespace

struct Dfly2Drafter::Impl {
    const NativeHead* head = nullptr;
    int64_t n_vocab = 0;
    float conf_bias = 0.0f;
    cudaStream_t st = nullptr;
    bool ready = false;
    std::map<std::string, void*> w16;   // F16 matrices (device), one arena
    std::map<std::string, float*> wf;   // float vectors (device)
    std::vector<float*> ownf;
    void* w16arena = nullptr;

    // scratch (all device)
    float *x = nullptr, *u = nullptr, *qg = nullptr, *qout = nullptr, *ao = nullptr, *o = nullptr;
    float *gg = nullptr, *uu = nullptr, *act = nullptr, *dn = nullptr, *xn = nullptr, *hpart = nullptr;
    float *inp = nullptr, *cqv = nullptr, *cqo = nullptr, *ac = nullptr, *eh = nullptr, *tmp = nullptr;
    float *ebuf = nullptr, *fh = nullptr, *logits = nullptr, *confp = nullptr, *last_hidden = nullptr;
    uint16_t *ctxK[5] = {}, *ctxV[5] = {};
    int32_t *d_tok = nullptr, *d_pos = nullptr;
    void* xq = nullptr;

    const float* f(const std::string& n) const { auto it = wf.find(n); return it == wf.end() ? nullptr : it->second; }
    void* w(const std::string& n) const { auto it = w16.find(n); return it == w16.end() ? nullptr : it->second; }
};

Dfly2Drafter::Dfly2Drafter() : impl_(new Impl()) {}
Dfly2Drafter::~Dfly2Drafter() { clear(); delete impl_; impl_ = nullptr; }
Dfly2Drafter& Dfly2Drafter::instance() { static Dfly2Drafter d; return d; }
bool Dfly2Drafter::loaded() const { return impl_ && impl_->ready; }

void Dfly2Drafter::clear() {
    Impl& m = *impl_;
    for (float* p : m.ownf) if (p) cudaFree(p);
    m.ownf.clear(); m.wf.clear();
    if (m.w16arena) cudaFree(m.w16arena); m.w16arena = nullptr; m.w16.clear();
    auto fr = [](void* p) { if (p) cudaFree(p); };
    fr(m.x); fr(m.u); fr(m.qg); fr(m.qout); fr(m.ao); fr(m.o); fr(m.gg); fr(m.uu); fr(m.act); fr(m.dn);
    fr(m.xn); fr(m.hpart); fr(m.inp); fr(m.cqv); fr(m.cqo); fr(m.ac); fr(m.eh); fr(m.tmp); fr(m.ebuf);
    fr(m.fh); fr(m.logits); fr(m.confp); fr(m.last_hidden); fr(m.d_tok); fr(m.d_pos); fr(m.xq);
    for (int k = 0; k < 5; ++k) { fr(m.ctxK[k]); fr(m.ctxV[k]); m.ctxK[k] = m.ctxV[k] = nullptr; }
    if (m.st) cudaStreamDestroy(m.st); m.st = nullptr;
    m.ready = false;
}

bool Dfly2Drafter::load(const FileRange& sec, const NativeHead* head, int64_t n_embd, int64_t n_vocab, std::string& err) {
    Impl& m = *impl_;
    err.clear();
    if (loaded()) return true;
    if (n_embd != kH || n_vocab <= 0) { err = "dfly2: unsupported geometry"; return false; }
    if (head == nullptr || !head->loaded()) { err = "dfly2: the native head (output.weight) is required"; return false; }
    if (sec.empty() || !sec.exists()) { err = "dfly2: the dfly2 section is missing"; return false; }
    const uint64_t size = sec.size();
    std::ifstream f(sec.path, std::ios::binary);
    if (!f) { err = "dfly2: cannot open " + sec.path; return false; }
    f.seekg((std::streamoff) sec.offset);
    uint64_t hlen = 0; f.read((char*) &hlen, 8);
    if (!f || hlen == 0 || hlen > (64u << 20) || 8 + hlen > size) { err = "dfly2: bad section header"; return false; }
    std::string hdr(hlen, 0); f.read(&hdr[0], (std::streamsize) hlen);
    std::map<std::string, TensorInfo> ts;
    if (!parse_header(hdr, ts, err)) return false;
    if (ts.size() != 73) { err = "dfly2: expected 73 tensors, got " + std::to_string(ts.size()); return false; }

    // place all F16 payloads 256-aligned in one host blob
    uint64_t at = 0; std::map<std::string, uint64_t> placed;
    for (auto& kv : ts) { uint64_t a = (at + 255) & ~(uint64_t) 255; placed[kv.first] = a; at = a + kv.second.bytes; }
    std::vector<uint8_t> host(at);
    const uint64_t data_start = sec.offset + 8 + hlen;
    for (auto& kv : ts) {
        f.clear(); f.seekg((std::streamoff) (data_start + kv.second.off));
        f.read((char*) (host.data() + placed[kv.first]), (std::streamsize) kv.second.bytes);
        if (!f) { err = "dfly2: short read of " + kv.first; return false; }
    }
    if (cudaStreamCreateWithFlags(&m.st, cudaStreamNonBlocking) != cudaSuccess) { err = "dfly2: stream"; return false; }
    if (cudaMalloc(&m.w16arena, at) != cudaSuccess || cudaMemcpy(m.w16arena, host.data(), at, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dfly2: weight upload failed"; return false;
    }
    std::map<std::string, std::vector<float>> fhost;
    for (auto& kv : ts) {
        const std::string& name = kv.first; const TensorInfo& ti = kv.second;
        const uint8_t* src = host.data() + placed[name];
        const __half* hs = (const __half*) src;
        const uint64_t n = ti.bytes / 2;
        if (is_norm(name, ti)) {
            std::vector<float> v((size_t) n);
            for (uint64_t i = 0; i < n; ++i) v[(size_t) i] = 1.0f + __half2float(hs[i]);
            fhost[name] = std::move(v);
        } else if (name == "dfly2.mtp_fusion.gate" || name == "dfly2.confidence_head.proj.bias" || name == "dfly2.confidence_head.proj.weight") {
            std::vector<float> v((size_t) n);
            for (uint64_t i = 0; i < n; ++i) v[(size_t) i] = __half2float(hs[i]);
            fhost[name] = std::move(v);
        } else {
            m.w16[name] = (uint8_t*) m.w16arena + placed[name];
        }
    }
    { auto itb = fhost.find("dfly2.confidence_head.proj.bias"); if (itb != fhost.end()) m.conf_bias = itb->second[0]; }
    for (auto& kv : fhost) {
        float* d = nullptr;
        if (cudaMalloc(&d, kv.second.size() * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(d, kv.second.data(), kv.second.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dfly2: float tensor upload"; return false;
        }
        m.wf[kv.first] = d; m.ownf.push_back(d);
    }
    // scratch
    auto falloc = [&](float** p, size_t n) { return cudaMalloc((void**) p, n * sizeof(float)) == cudaSuccess; };
    bool ok = falloc(&m.x, kBlock * kH) && falloc(&m.u, kBlock * kH) && falloc(&m.qg, kBlock * 8192) &&
              falloc(&m.qout, kBlock * (kNH * kHD)) && falloc(&m.ao, kBlock * (kNH * kHD)) && falloc(&m.o, kBlock * kH) &&
              falloc(&m.gg, kBlock * kFF) && falloc(&m.uu, kBlock * kFF) && falloc(&m.act, kBlock * kFF) &&
              falloc(&m.dn, kBlock * kH) && falloc(&m.xn, kBlock * kH) && falloc(&m.hpart, kBlock * kH) &&
              falloc(&m.inp, 2 * kH) && falloc(&m.cqv, kNH * kHD) && falloc(&m.cqo, kNH * kHD) &&
              falloc(&m.ac, kNH * kHD) && falloc(&m.eh, kH) && falloc(&m.tmp, 2 * kH) && falloc(&m.ebuf, kH) &&
              falloc(&m.fh, 7 * kH) && falloc(&m.logits, 7 * (size_t) n_vocab) && falloc(&m.confp, 8) &&
              falloc(&m.last_hidden, kH);
    if (ok) ok = cudaMalloc((void**) &m.d_tok, kBlock * sizeof(int32_t)) == cudaSuccess &&
                 cudaMalloc((void**) &m.d_pos, kBlock * 3 * sizeof(int32_t)) == cudaSuccess;
    if (ok) ok = cudaMalloc(&m.xq, basalt::kernels::native_q8_1_bytes((int) kH, 7)) == cudaSuccess;
    for (int k = 0; k < 5 && ok; ++k)
        ok = cudaMalloc((void**) &m.ctxK[k], kCtxCap * kNKV * kHD * 2) == cudaSuccess &&
             cudaMalloc((void**) &m.ctxV[k], kCtxCap * kNKV * kHD * 2) == cudaSuccess;
    if (!ok) { err = "dfly2: scratch allocation failed"; return false; }
    cudaMemset(m.last_hidden, 0, kH * sizeof(float));
    m.n_vocab = n_vocab; m.head = head;
    m.ready = true;
    basalt::log::info("dfly2", "DFly2-QSA block drafter loaded: 73 tensors, F16 %.1f MiB, 5 layers, QSA layers 23/27/31/35/39",
                      (double) at / (1024.0 * 1024.0));
    return true;
}

int Dfly2Drafter::after_window(int64_t pos0, int kept, int32_t anchor, int32_t* drafts, float* conf, int max_drafts,
                               std::string& err, const float* hidden, int64_t n_rows, const int32_t* sel, int64_t sel_cap,
                               const QsaState* const* qsa5, const basalt::kernels::QsaShapes& shape) {
    Impl& m = *impl_;
    auto fail = [&](const char* e) { err = std::string("dfly2: ") + e; return -1; };
    if (!m.ready) return fail("not loaded");
    if (kept < 1 || kept > n_rows) return fail("bad kept count");
    const int64_t apos = pos0 + kept;
    const int64_t width = basalt::kernels::qsa_selection_width(apos, shape);
    if (width <= 0 || width > 2051) return fail("bad selection width");
    if (shape.n_head_kv != kNKV || shape.head_dim != kHD) return fail("unsupported QSA geometry");
    const int T = (int) kBlock;
    basalt::log::info("dfly2", "after_window enter: pos0=%lld kept=%d apos=%lld width=%lld n_rows=%lld sel_cap=%lld", (long long) pos0, kept, (long long) apos, (long long) width, (long long) n_rows, (long long) sel_cap);
    for (int k = 0; k < 5; ++k) {
        const QsaState& st = *qsa5[k];
        if (!st.kv_int8) return fail("the DFly2-QSA drafter needs --kv int8 (the target QSA cache is not int8)");
        if (st.kv_rot || st.kv_hybrid || st.kv_q4) return fail("unsupported QSA cache rotation");
        if (st.page_table == nullptr) return fail("no QSA page table");
        kernels::dfly2_gather_kv(sel + ((size_t) k * (size_t) n_rows + (size_t) (kept - 1)) * (size_t) sel_cap,
                                 (int) width, st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table,
                                 (int) shape.page_size, (int) shape.n_head_kv, (int) shape.head_dim,
                                 m.ctxK[k], m.ctxV[k], m.st);
    }
    std::vector<int32_t> p3((size_t) kBlock * 3);
    basalt::log::info("dfly2", "gather done");
    for (int t = 0; t < kBlock; ++t) p3[(size_t) t * 3] = p3[(size_t) t * 3 + 1] = p3[(size_t) t * 3 + 2] = (int32_t) (apos + t);
    cudaMemcpyAsync(m.d_pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, m.st);
    int32_t tok8[kBlock]; tok8[0] = anchor; for (int t = 1; t < kBlock; ++t) tok8[t] = kMaskId;
    cudaMemcpyAsync(m.d_tok, tok8, sizeof(tok8), cudaMemcpyHostToDevice, m.st);
    const NativeEmbed* ne = native_embed();
    if (ne == nullptr) return fail("no native embedding table");
    ne->gather_dev(m.d_tok, kBlock, m.x, m.st);
    kernels::RopeSpec rope; rope.rot = 64; rope.theta = kTheta;

    // ---- slot 0 anchor fusion: x[0] = h_{a-1} + gate * eh_proj(cat(enorm(e_a), hnorm(h_{a-1})))
    const float* hprev = hidden + (size_t) (kept - 1) * (size_t) kH;
    kernels::rms_norm_rows(m.x, m.f("dfly2.mtp_fusion.enorm.weight"), m.tmp, 1, kH, kEps, m.st);
    kernels::rms_norm_rows(hprev, m.f("dfly2.mtp_fusion.hnorm.weight"), m.tmp + kH, 1, kH, kEps, m.st);
    kernels::dfly2_gemm_f16(m.tmp, m.w("dfly2.mtp_fusion.eh_proj.weight"), m.eh, 1, kH, 2 * kH, m.st);
    cudaMemcpyAsync(m.x, hprev, kH * sizeof(float), cudaMemcpyDeviceToDevice, m.st);
    kernels::dfly2_add_mul(m.x, m.eh, m.f("dfly2.mtp_fusion.gate"), kH, m.st);
    basalt::log::info("dfly2", "slot0 fusion done");

    // ---- the five draft layers
    for (int l = 0; l < (int) kNLayer; ++l) {
        const std::string p = "dfly2.layers." + std::to_string(l) + ".";
        kernels::rms_norm_rows(m.x, m.f(p + "input_layernorm.weight"), m.u, kBlock, kH, kEps, m.st);
        kernels::dfly2_gemm_f16(m.u, m.w(p + "self_attn.q_proj.weight"), m.qg, kBlock, 8192, kH, m.st);
        kernels::dfly2_gemm_f16(m.u, m.w(p + "self_attn.k_proj.weight"), m.o, kBlock, 512, kH, m.st);   // tmp: k (m.o holds k for now)
        // k goes to m.dn (scratch of 8*2048) to avoid aliasing
        kernels::dfly2_gemm_f16(m.u, m.w(p + "self_attn.v_proj.weight"), m.dn, kBlock, 512, kH, m.st);
        kernels::attn_qk_prepare(m.qg, m.o, m.dn, m.f(p + "self_attn.q_norm.weight"), m.f(p + "self_attn.k_norm.weight"),
                                 kEps, rope, m.d_pos, kBlock, (int) kNH, (int) kNKV, m.qout,
                                 m.ctxK[l], m.ctxV[l], width, m.st, 256, true, 0);
        kernels::dfly2_attn(m.qout, m.ctxK[l], m.ctxV[l], kBlock, (int) width, (int) kNH, (int) kNKV, (int) kHD, 0, m.ao, m.st);
        kernels::native_qsa_gate_apply(m.ao, m.qg, m.ao, kBlock * (int) kNH, (int) kHD, m.st);
        kernels::dfly2_gemm_f16(m.ao, m.w(p + "self_attn.o_proj.weight"), m.o, kBlock, kH, 4096, m.st);
        kernels::add_scaled(m.x, m.o, nullptr, kBlock * kH, m.st);
        kernels::rms_norm_rows(m.x, m.f(p + "post_attention_layernorm.weight"), m.u, kBlock, kH, kEps, m.st);
        kernels::dfly2_gemm_f16(m.u, m.w(p + "mlp.gate_proj.weight"), m.gg, kBlock, kFF, kH, m.st);
        kernels::dfly2_gemm_f16(m.u, m.w(p + "mlp.up_proj.weight"), m.uu, kBlock, kFF, kH, m.st);
        kernels::swiglu_scaled(m.gg, m.uu, nullptr, nullptr, m.act, kBlock, kFF, kFF, m.st);
        kernels::dfly2_gemm_f16(m.act, m.w(p + "mlp.down_proj.weight"), m.dn, kBlock, kH, kFF, m.st);
        kernels::add_scaled(m.x, m.dn, nullptr, kBlock * kH, m.st);
    }
        basalt::log::info("dfly2", "layers done");
    kernels::rms_norm_rows(m.x, m.f("dfly2.norm.weight"), m.xn, kBlock, kH, kEps, m.st);

    // ---- hidden correction: slot 0..7 local K/V (hidden_norm part) in the L39 context buffer's tail
    kernels::rms_norm_rows(m.xn, m.f("dfly2.hidden_correction.hidden_norm.weight"), m.hpart, kBlock, kH, kEps, m.st);
    basalt::log::info("dfly2", "final norm done");
    kernels::dfly2_gemm_f16(m.hpart, m.w("dfly2.hidden_correction.attention.k_in.weight"), m.o, kBlock, 512, kH, m.st);
    kernels::dfly2_gemm_f16(m.hpart, m.w("dfly2.hidden_correction.attention.v_in.weight"), m.dn, kBlock, 512, kH, m.st);
    kernels::attn_qk_prepare(nullptr, m.o, m.dn, nullptr, m.f("dfly2.hidden_correction.attention.k_norm.weight"), kEps,
                             rope, m.d_pos, kBlock, 0, (int) kNKV, nullptr, m.ctxK[4], m.ctxV[4], width, m.st, 256, false, 0);

    const int abl = std::getenv("DFLY2_ABL") ? std::atoi(std::getenv("DFLY2_ABL")) : 0;
    const int nrows = kBlock - 1;
    const int want = std::min(nrows, max_drafts > 0 ? max_drafts : 0);
    int32_t prev = anchor;
    std::vector<float> rowbuf;
    for (int j = 1; j <= want; ++j) {
        basalt::log::info("dfly2", "corr j=%d prev=%d", j, (int) prev);
        if (abl & 1) {
            cudaMemcpyAsync(m.fh + (size_t) (j - 1) * kH, m.xn + (size_t) j * kH, kH * sizeof(float), cudaMemcpyDeviceToDevice, m.st);
        } else {
            cudaMemcpyAsync(m.d_tok, &prev, sizeof(prev), cudaMemcpyHostToDevice, m.st);
            ne->gather_dev(m.d_tok, 1, m.ebuf, m.st);
            kernels::rms_norm_rows(m.xn + (size_t) j * kH, m.f("dfly2.hidden_correction.hidden_norm.weight"), m.inp, 1, kH, kEps, m.st);
            kernels::rms_norm_rows(m.ebuf, m.f("dfly2.hidden_correction.embed_norm.weight"), m.inp + kH, 1, kH, kEps, m.st);
            kernels::dfly2_gemm_f16(m.inp, m.w("dfly2.hidden_correction.attention.q_in.weight"), m.cqv, 1, 4096, 4096, m.st);
            kernels::attn_qk_prepare(m.cqv, nullptr, nullptr, m.f("dfly2.hidden_correction.attention.q_norm.weight"), nullptr,
                                     kEps, rope, m.d_pos + 3 * j, 1, (int) kNH, 0, m.cqo, nullptr, nullptr, 0, m.st, 256, false, 0);
            kernels::dfly2_attn(m.cqo, m.ctxK[4], m.ctxV[4], 1, (int) width + j, (int) kNH, (int) kNKV, (int) kHD, 0, m.ac, m.st);
            kernels::dfly2_gemm_f16(m.ac, m.w("dfly2.hidden_correction.attention.o_proj.weight"), m.o, 1, kH, 4096, m.st);
            kernels::add_scaled(m.xn + (size_t) j * kH, m.o, nullptr, kH, m.st);
            kernels::dfly2_gemm_f16(m.inp, m.w("dfly2.hidden_correction.gate_proj.weight"), m.gg, 1, kH, 4096, m.st);
            kernels::dfly2_gemm_f16(m.inp, m.w("dfly2.hidden_correction.up_proj.weight"), m.uu, 1, kH, 4096, m.st);
            kernels::swiglu_scaled(m.gg, m.uu, nullptr, nullptr, m.act, 1, kH, kH, m.st);
            kernels::dfly2_gemm_f16(m.act, m.w("dfly2.hidden_correction.down_proj.weight"), m.dn, 1, kH, kH, m.st);
            kernels::add_scaled(m.xn + (size_t) j * kH, m.dn, nullptr, kH, m.st);
            cudaMemcpyAsync(m.fh + (size_t) (j - 1) * kH, m.xn + (size_t) j * kH, kH * sizeof(float), cudaMemcpyDeviceToDevice, m.st);
        }
        // the target head for this slot: the drafter's own previous prediction feeds the next correction step
        kernels::native_quantize_q8_1(m.fh + (size_t) (j - 1) * kH, m.xq, (int) kH, 1, m.st);
        try {
            if (m.head->planes()) kernels::q80p_mmvq(m.head->weights(), m.xq, m.logits, (int) kH, (int) m.n_vocab, 1, m.st);
            else kernels::native_mmvq(m.head->type(), m.head->weights(), m.xq, m.logits, (int) kH, (int) m.n_vocab, 1, m.st);
        } catch (const std::exception& e) { err = std::string("dfly2: head: ") + e.what(); return -1; }
        if (cudaStreamSynchronize(m.st) != cudaSuccess) return fail("cudaStreamSynchronize");
        rowbuf.resize((size_t) m.n_vocab);
        if (cudaMemcpy(rowbuf.data(), m.logits, rowbuf.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("logits readback");
        int32_t best = 0; float bv = rowbuf[0];
        for (int32_t v = 1; v < (int32_t) m.n_vocab; ++v) if (rowbuf[v] > bv) { bv = rowbuf[v]; best = v; }
        drafts[j - 1] = best;
        basalt::log::info("dfly2", "draft %d = %d", j - 1, best);
        prev = best;
    }
    if (conf != nullptr && want > 0) {
        const float cb = m.conf_bias;
        kernels::dfly2_dot_f32(m.fh, m.f("dfly2.confidence_head.proj.weight"), cb, want, (int) kH, m.confp, m.st);
        basalt::log::info("dfly2", "conf dot launched (cb=%f)", (double) cb);
        if (cudaStreamSynchronize(m.st) != cudaSuccess) return fail("cudaStreamSynchronize");
        float cl[8];        basalt::log::info("dfly2", "conf sync ok");

        cudaMemcpy(cl, m.confp, (size_t) want * sizeof(float), cudaMemcpyDeviceToHost);
        basalt::log::info("dfly2", "conf memcpy ok");
        for (int r = 0; r < want; ++r) conf[r] = 1.0f / (1.0f + std::exp(-cl[r]));
    }
    cudaMemcpyAsync(m.last_hidden, hidden + (size_t) (kept - 1) * (size_t) kH, kH * sizeof(float), cudaMemcpyDeviceToDevice, m.st);
    basalt::log::info("dfly2", "persist last_hidden");
    basalt::log::info("dfly2", "after_window returning %d", want);
    return want;
}

}  // namespace basalt::core
