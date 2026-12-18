#pragma once

#include <string>

namespace basalt::models::qwen4exp::cli {

// Batch windows (several slots' rows in one window) run on INT8 or K8V5 K/V (resident or streamed), or on resident FP16
// with the FP16 segment K/V append. The other formats (rotated 4-bit, K8V4) have no segment attention kernels: their
// slots take turns on the verifier's solo windows.
inline bool kv_has_batch_kernels(const std::string& kv, int kv_resident) {
    return kv == "int8" || kv == "k8v5" || (kv == "fp16" && kv_resident == 0);
}


/// Why `--batch <slots>` cannot run with this KV format (empty: allowed). Batch windows need batched attention
/// kernels; the rotate-quantized and K8V4 formats do not have them, so their slots run one at a time.
inline std::string kv_batch_refusal(const std::string& kv, int slots) {
    (void) slots;
    if (kv == "int8" || kv == "k8v5") return {};
    return "--batch windows need batched attention kernels (--kv int8 or k8v5); --kv " + kv + " runs its slots one at a time";
}

}  // namespace basalt::models::qwen4exp::cli
