#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <algorithm>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::Group::compute_fp16(size_t j, const uint8_t* blob_dev, int slot) {
    const int32_t e = order[j];
    const int q = (int) (j % DQ);
    const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
    if (ne <= 0) {
        if (slot >= 0) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
        return true;
    }
    int64_t n_ff = 640;
    if (lay.native) {
        // a native pack's layer, dequantized by llama.cpp's own formulas
        const auto& f = lay.fmt[(size_t) l];
        n_ff = f.n_ff;
        // NVFP4: the tail's FP32 scales {s_gate, s_up, s_down} go into the fp16 weights
        const float* tail = f.tail ? (const float*) (blob_dev + f.bytes - f.tail) : nullptr;
        basalt::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                           m.dq_gu[q], m.cs, tail, f.up_type);
        basalt::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs,
                                        tail ? tail + 2 : nullptr);
    } else {
        blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
    }
    if (slot >= 0) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
    if (m.Xs != nullptr) {
        m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * (2 * n_ff), ne, 2 * n_ff, N);
        swiglu_interleaved(m.GU + o0 * (2 * n_ff), m.Hh + o0 * n_ff, ne, m.cs, n_ff);
        m.gemm.f16(m.Hh + o0 * n_ff, m.dq_d[q], m.Dm + o0 * N, ne, N, n_ff);
    } else {
        // Volta expert-local FP16 TC MoE: gather this expert's rows into Xq, run GU in GU and H in Hq.
        uint16_t* x_loc = (uint16_t*) m.Xq;
        float* gu_loc = m.GU;
        uint16_t* h_loc = (uint16_t*) m.Hq;
        for (int64_t r = 0; r < ne; r += m.T) {
            const int64_t nr = std::min<int64_t>(m.T, ne - r);
            gather_rows16(m.mixed_h, m.src_dev + (o0 + r), x_loc, nr, N, m.cs);
            m.gemm.f16(x_loc, m.dq_gu[q], gu_loc, nr, 2 * n_ff, N);
            swiglu_interleaved(gu_loc, h_loc, nr, m.cs, n_ff);
            m.gemm.f16(h_loc, m.dq_d[q], m.Dm + (o0 + r) * N, nr, N, n_ff);
        }
    }
    return true;
}

}  // namespace basalt::prefill
