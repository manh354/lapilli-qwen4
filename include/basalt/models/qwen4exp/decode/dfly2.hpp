// include/basalt/models/qwen4exp/decode/dfly2.hpp - the DFly2-QSA block drafter for qwen4exp (aktor-lab weights).
#pragma once
#include <cstdint>
#include <string>
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

namespace basalt::core {
struct FileRange;
class NativeHead;
struct QsaState;

/// DFly2-QSA block drafter: 5 draft layers whose attention reads the target's frozen QSA KV (layers 23/27/31/35/39)
/// at the anchor row's selected cells (<=2051) plus the 8 local block slots; a sequential hidden-correction loop
/// (target L39 KV + causal intra-block) refines slots 1..7; the target head gives the drafts.
class Dfly2Drafter {
public:
    static Dfly2Drafter& instance();
    bool loaded() const;
    void clear();
    bool load(const FileRange& section, const NativeHead* head, int64_t n_embd, int64_t n_vocab, std::string& err);
    /// After a verify window at positions [pos0, pos0 + n_rows): anchor token at pos0 + kept - 1.
    /// hidden: head_mixed_ [n_rows][n_embd] f32; sel: [5][n_rows][sel_cap] selection snapshot; qsa5: the five QsaState.
    int after_window(int64_t pos0, int kept, int32_t anchor, int32_t* drafts, float* conf, int max_drafts,
                     std::string& err, const float* hidden, int64_t n_rows, const int32_t* sel, int64_t sel_cap,
                     const QsaState* const* qsa5, const basalt::kernels::QsaShapes& shape);
    ~Dfly2Drafter();
    Dfly2Drafter(const Dfly2Drafter&) = delete;
    Dfly2Drafter& operator=(const Dfly2Drafter&) = delete;
private:
    Dfly2Drafter();
    struct Impl;
    Impl* impl_ = nullptr;
};
}  // namespace basalt::core
