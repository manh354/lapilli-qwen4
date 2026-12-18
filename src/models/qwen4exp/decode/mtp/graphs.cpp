#include "common.hpp"
#include <cstdio>
#include <cstdlib>
#include <cmath>

namespace basalt::core {

using namespace mtp_detail;

namespace {
bool finish_capture(cudaStream_t cs, bool ok, cudaGraphExec_t& exec, const char* what, std::string& err) {
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess || cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("mtp: ") + what + " capture: " + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    // an explicit upload: the first launch's implicit one blocked behind a device-side spin (src/core/verify/)
    cudaGraphUpload(exec, cs);
    cudaStreamSynchronize(cs);
    return true;
}
}  // namespace

bool MtpDrafter::capture_prefill(int T, std::string& err) {
    if (prefill_exec_[T]) return true;
    using namespace basalt::kernels;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    copy_i32_from_mapped(tok_, m_tok_, T, cs_);
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * 4, cs_);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) T * g_->n_head, cs_);
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T)
    return finish_capture(cs_, ok, prefill_exec_[T], "prefill", err);
}

bool MtpDrafter::capture_prefill_dev(int T, std::string& err) {
    if (prefill_dev_exec_[T]) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T); tok_/step_/pos_ filled before launch
    return finish_capture(cs_, ok, prefill_dev_exec_[T], "prefill (device inputs)", err);
}

// The round: the catch-up's K/V for the window's T cells, then the full layer for row a only (its cell's K/V is written
// again, identically, unless the row is taken from the catch-up), staged by the host in step row
// 2*max_t - 1; draft 0 and its probability to the mapped outputs.  The draft chain is one graph per step
// (`capture_step`) so the host can stop it when a draft is unlikely, or conditional nodes (`capture_cond`).
bool MtpDrafter::record_round(int T, bool all_rows, std::string& err) {
    using namespace basalt::kernels;
    const int64_t HCN = g_->hc * g_->n_embd, NH = g_->n_head;
    auto dump = [&](const char* tag) {
        if (std::getenv("MTP_TRACE") == nullptr || std::getenv("MTP_NOGRAPH") == nullptr) return;
        cudaGetLastError();
        const cudaError_t d_sync = cudaStreamSynchronize(cs_);
        auto f4 = [](const float* q, float* o) { if (q) cudaMemcpy(o, q, 16, cudaMemcpyDeviceToHost); else { for (int k = 0; k < 4; ++k) o[k] = -999.0f; } };
        float r[4], h[4], e[4], m[4], y[4], sp[4], ij[4];
        f4(R_, r); f4(h2_, h); f4(e2_, e); f4(mixed_, m); f4(y_, y); f4(sample_, sp); f4(inj_, ij);
        float eb[4]={0,0,0,0}, en[4]={0,0,0,0}; f4(emb_, eb); f4(en_, en); int32_t tk0 = -7; if (tok_ != nullptr) cudaMemcpy(&tk0, tok_, 4, cudaMemcpyDeviceToHost);
        std::fprintf(stderr, "MTP_TRACE dump2[%s] T=%d tok0=%d emb=%g,%g en=%g,%g\n", tag, T, (int) tk0, eb[0], eb[1], en[0], en[1]);
        const cudaError_t d_cp = cudaGetLastError();
        if (d_sync != cudaSuccess || d_cp != cudaSuccess) std::fprintf(stderr, "MTP_TRACE dumpERR[%s] T=%d sync=%s cp=%s\n", tag, T, cudaGetErrorString(d_sync), cudaGetErrorString(d_cp));
        std::fprintf(stderr, "MTP_TRACE dump[%s] T=%d R=%g,%g h2=%g,%g e2=%g,%g mixed=%g,%g y=%g,%g inj=%g,%g sample=%g,%g\n", tag, T, r[0], r[1], h[0], h[1], e[0], e[1], m[0], m[1], y[0], y[1], ij[0], ij[1], sp[0], sp[1]);
    };
    const int64_t rows = all_rows ? 2 * (int64_t) max_t_ : 2 * (int64_t) T;
    const int ra = 2 * max_t_ - 1;
    {   // the catch-up reads rows below 2T only: the draft row's records are staged with the rest
        MtpStageSeg sg[6] = {{tok_, m_tok_, T}, {step_, m_step_, (int) (rows * 4)}, {pos_, m_pos_, (int) (rows * NH)},
                             {row_, m_row_, all_rows ? 4 : 2}, {}, {}};
        int ns = 4;
        if (!all_rows) {
            sg[ns++] = {step_ + ra * 4, m_step_ + ra * 4, 4};
            sg[ns++] = {pos_ + ra * NH, m_pos_ + ra * NH, (int) NH};
        }
        mtp_stage(sg, ns, Rin_, window_R_, (int64_t) T * HCN, cs_);
    }
    if (gstamp_ != nullptr) gpu_stamp(gstamp_, 0, cs_);
    par_ = true;
    kv_defer_ = true;
    bool ok = record_forward(T, -1, cs_, err);
    kv_defer_ = false;
    dump("catchup");
    if (ok) {
        chain_j_ = 0;
        pre_next_ = par_;
        ok = record_forward(1, ra, cs_, err, true);
    }
    end_branches();
    dump("full");
    if (ok) ok = step_end(0);
    dump("end0");
    if (ok && gstamp_ != nullptr) gpu_stamp(gstamp_, 1, cs_);
    return ok;
}

// Chain step j (1..max_t-2): one row at the cell staged in step row `max_t + j - 1`, from the previous step's
// residual and token (left in tok_[0] by the previous step); draft j and its probability to the mapped outputs.
bool MtpDrafter::record_step(int j, bool copy_records, std::string& err) {
    using namespace basalt::kernels;
    const int64_t NH = g_->n_head;
    const int row = max_t_ + j - 1;
    if (copy_records) {
        copy_i32_from_mapped(step_ + row * 4, m_step_ + row * 4, 4, cs_);
        copy_i32_from_mapped(pos_ + row * NH, m_pos_ + row * NH, NH, cs_);
    }
    chain_j_ = j;
    par_ = true;
    have_pre_ = pre_next_ = par_;   // every full row hands the next its hidden input
    bool ok = record_forward(1, row, cs_, err);
    end_branches();
    if (ok) ok = step_end(j);
    if (ok && gstamp_ != nullptr) gpu_stamp(gstamp_, 1, cs_);
    return ok;
}

bool MtpDrafter::capture_round(int T, std::string& err) {
    cudaGraphExec_t& exec = round_exec_[tier_][T];
    if (exec) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const bool ok = record_round(T, false, err);
    return finish_capture(cs_, ok, exec, "round", err);
}

bool MtpDrafter::capture_step(int j, std::string& err) {
    cudaGraphExec_t& exec = step_exec_[tier_][j];
    if (exec) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const bool ok = record_step(j, true, err);
    return finish_capture(cs_, ok, exec, "step", err);
}


}
