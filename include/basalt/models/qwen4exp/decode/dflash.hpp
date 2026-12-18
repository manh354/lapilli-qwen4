// include/basalt/models/qwen4exp/decode/dflash.hpp - the DFlash 2 block drafter for qwen4exp (prototype).
#pragma once

#include <cstdint>
#include <string>

namespace basalt::core {

struct FileRange;
class NativeHead;

/// The pack's DFlash 2 block drafter (the `dflash` section: the official 81-tensor drafter as 85 dflash.* tensors,
/// F16 safetensors). Five layers over a block of 8 rows (anchor + mask tokens), two-tap dynamic convolutions, a
/// sliding context of 2048 positions built from the target's hidden states after layers 19, 23, 27, 31 and 35, the
/// target's head over the block rows and the selector (top-16 candidates re-scored with pred/succ codebooks).
class DflashDrafter {
public:
    static DflashDrafter& instance();
    bool load(const FileRange& section, const NativeHead* head, int64_t n_embd, int64_t n_vocab, std::string& err);
    bool loaded() const;
    void clear();
    /// [5][8][n_embd] floats: verify-window hidden states after target layers 19,23,27,31,35; row t of a window at
    /// (k * 8 + t) * n_embd. Installed on the Verifier with set_dflash_taps().
    float* verify_taps() const;
    static constexpr int kMaxT = 8;
    /// Prompt taps: BF16 rows from the prefill path in a ring [5][cap][n_embd] indexed by position % cap.
    uint16_t* prompt_ring() const;
    int64_t prompt_cap() const;
    /// Build the context K/V from the prompt ring for prompt positions [0, n_prompt).
    bool prompt_context(int64_t n_prompt, std::string& err);
    /// After a verify window at positions [pos0, pos0 + T): extend the context K/V with the kept rows 0..kept-1
    /// from the verify taps and draft a block anchored at `anchor` at position pos0 + kept. Returns the number of
    /// drafts written (up to 7), or -1 on error.
    int after_window(int64_t pos0, int kept, int32_t anchor, int32_t* drafts, float* conf, int max_drafts,
                     std::string& err);
    void reset();
    ~DflashDrafter();
    DflashDrafter(const DflashDrafter&) = delete;
    DflashDrafter& operator=(const DflashDrafter&) = delete;

private:
    DflashDrafter();
    struct Impl;
    Impl* impl_ = nullptr;
};

/// The prefill path's prompt taps: a BF16 ring [5][cap][n_embd] indexed by position % cap (nullptr: off).
void dflash_set_prefill_ring(uint16_t* ring, int64_t cap, int64_t n_embd);
uint16_t* dflash_prefill_ring();
int64_t dflash_prefill_cap();
int64_t dflash_prefill_nemb();

}  // namespace basalt::core
