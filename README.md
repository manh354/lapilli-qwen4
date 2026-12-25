# Qwen4-35B-A3B on ONE Tesla V100 16GB — Lapilli-Qwen4 (sm_70)

**A 35B-parameter MoE model with a 400,000-token context, MTP speculative decoding, image input and ~179 tok/s decode
on a single 16 GB Tesla V100 (sm_70).**

This is the V100 (Volta) fork of Basalt carrying **our Qwen4-35B-A3B optimization work** (branch `qwen4-opt`), verified on
the **Qwen4-35B-A3B Uncensored GSQ-RCO IQ3_XXS** pack. Every number below is one card - **one V100-SXM2-16GB, no second GPU,
no 32 GB card**. The original Lapilli V100 port and its notes are kept at the bottom ([docs/README-upstream.md](docs/README-upstream.md)).

## Improvement on this branch (one V100 16GB, prompt decode, 500 new tokens, spec 8)

Recorded progression along the branch (prompt_ids decode, tok/s; the full CSV is `volta_prompt_ts_by_commit.csv` in the
working notes; the last row is our re-run of the final build):

| point | prompt decode tok/s | x anchor |
| --- | ---: | ---: |
| `e1851a6` Nov 19 - first V100 port anchor (as recorded) | 105.0 | 1.00x |
| `bd718e1` Dec 18 - Qwen4exp GSQ-RCO IQ3_XXS support (TANMTP3 state) | 140.7 | 1.34x |
| `0f01d7e` - IQ3_S/XXS down sub8, Q6_K proxy, draft-vocab | 158.8 | 1.51x |
| `9a3a930` - `gu1_fast` (1-row/warp Fmt2 gate/up) | 170.4 | 1.62x |
| `154de29` - native_down16_iq | 173.5 | 1.65x |
| `24843be` / `157672e` - hc8 int8-activation dp4a default on | 186.9-187.6 | 1.78-1.79x |
| `82f0635` - q6k_head BP=8 double buffer | 187.8 | 1.79x |
| `4be0cfd` - q6k_vhead 2048-wide dp4a 2-bit verify head | 194.9 | 1.86x |
| `2a92e5b` - hc8_coop fusion / q8_1 tail (end of Dec 19 pass) | 197.0-197.6 | 1.88x |
| `1277466` - (`20eea4b` prefill group gather + `1277466` IQ4_XS loads) | **196.8 avg** (197.2/195.3/197.9) | 1.87x |
| `ac3d60c` - bit-exact default restored (hc8 dp4a/coop now opt-in off) | **179.1-179.2** (179.21 / 179.08) | 1.71x |

- **+71 % decode** in the bit-exact default over the 105 tok/s anchor, **+27 %** over the first IQ3_XXS-capable state (140.7 -> 179.2).
- The rows above `ac3d60c` include the approximate hc8 int8-activation dp4a path (default then); see the exactness notes below.
- **Prefill also moved**: 282-token prompt 594.8 -> **520-556 ms** (-6 to -12 %), 97-token struct 341.7 -> 316-332 ms, by `20eea4b` alone (bit-exact).
- **Same single card throughout**: V100-SXM2-16GB; at the 400k-context serve config the card has 15,559 MiB used / 586 MiB free.

Honest notes on the table: these are single-point measurements from the recorded per-commit progression; run-to-run spread is
about +-1-3 t/s at these speeds. The Nov 19 anchor (105.0) predates the IQ3_XXS support (same prompt_ids/spec-8 run on the
then-current Qwen4 pack/config), so the like-for-like same-pack gain is 140.7 -> 179.2 (**+27 %**). The rows up to `1277466`
include the approximate hc8 int8-activation dp4a path (default then); since `ac3d60c` that path - and hc8_coop, which uses
the same dp4a math - is **opt-in, default off**: the default hc8 path is the bit-exact fp32 kernels (outputs match the
pre-dp4a bit-exact baseline, 500/500 identical, 41 old logs match) at 179.2 t/s. `BASALT_HC8_DP4A=1` / `BASALT_HC8_COOP=1`
re-enable the approximate path for about +10 % (197-199 t/s). All default kernels are now bit-exact; `BASALT_ROUTER_FAST=1`
is opt-in off by default.

## Benchmark: Qwen4-35B-A3B Uncensored GSQ-RCO IQ3_XXS (this work, one V100 16GB)

Model: `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_XXS-TANMTP3.basalt` (39.41 GB text; 40.32 GB with the BF16 vision projector
appended). GGUFs from [tanarchy/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF](https://huggingface.co/tanarchy/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF)
(GSQ-RCO v1.2 IQ3_XXS, with the pack's MTP drafter); BF16 `mmproj` from
[OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF).
Qwen4-35B-A3B is a 41-layer MoE (256 experts, hidden 2048); all experts resident on one card with `--mmap-experts --resident-experts`.

**Test conditions (be exact): one Tesla V100-SXM2-16GB card (sm_70)**, CUDA 12.9; CLI decode of **500 new tokens** on the repo's three
token sets (default sampling settings), with
`--max-context 8192 --gpu 0 --kv int8 --mmap-experts --resident-experts --vram-reserve-mib 700 --ram-reserve-mib 4096 --spec 8 --prefill 4096`.
Run-to-run spread is about +-1-3 t/s at these speeds (repeats shown where measured). These are measurements from our runs,
not vendor claims; other configs (spec 0, other packs/GPUs) are not claimed here.

| decode, spec 8, kv int8, 500 new tokens | tok/s | ms for 500 tokens | prefill |
| --- | ---: | ---: | ---: |
| **prompt** (`prompt_ids.txt`, 282-token prompt) | **179.21 / 179.08 (avg 179.1)** | 2790 / 2792 | 282 tok in 555 ms |
| **struct** (`struct.ids`, 97-token prompt) | **343.3** | 1456.6 | 97 tok in 314.8 ms |
| **conv** (`conv.ids`, 37-token prompt) | **200.0** | 2500.0 | 37 tok in 268.6 ms |

Reference point in the same session - the build just before our last three commits (`2a92e5b`, which still had the
approximate dp4a/hc8_coop default): prompt 197.6 / struct 368.7 / conv 213.4 t/s; prefill 282 tokens in 594.8 ms, 97 tokens in 341.7 ms.

What our last three commits changed (`20eea4b`, `1277466`, `ac3d60c`):

- `20eea4b` `group_gather` for 100% VRAM-resident experts: prefill **-6%** (282-token prompt 594.8 -> 520-556 ms; 97-token struct 341.7 -> 316-332 ms); decode unchanged; outputs 500/500 identical.
- `1277466` IQ4_XS n2048 warp: raw `uint2 __ldcs` weight loads + v=1 prefetch + register codebook lookup: outputs 500/500 identical; decode gain is within run-to-run noise (kept for being bit-exact and at worst neutral).
- `ac3d60c` default hc8 path is the bit-exact fp32 kernels again (the hc8 int8-activation dp4a path and hc8_coop are now opt-in, default off): decode 197.6 -> 179.2 t/s (the dp4a path was ~+10 %); outputs back to the bit-exact baseline (500/500 identical, 41 old pre-dp4a logs match).
- The decode throughput above the qwen4-sm70 baseline comes from the 30 commits `faa79b0`..`2a92e5b`; see the improvement table above and the notes on exactness.

### Serving at 400k context (same card)

`--kv int8 --max-context 400000 --kv-resident 32768 --spec 8 --vision dynamic --mmap-experts --resident-experts
--vram-reserve-mib 700 --ram-reserve-mib 4096 --prefill 4096`:

- At load: **15,559 MiB VRAM used / 586 MiB free** (16 GB card), 1.0 GiB INT8 KV pool (`kv 1.0GiB cuda0 solo=400000`), ~12 GB host RAM used; all experts resident.
- Observed server log lines for real requests with ~112k-token prompts: 178-228 tok/s decode, 0.8-1.5 s TTFT (not a controlled benchmark, quoted as observed).
- **Image input works** with the appended BF16 vision projector: `--vision dynamic` logs `images=on`; a 32x32 red PNG answered "Red", a 48x48 blue PNG answered "blue" (44 prompt tokens, ttft 0.4 s). Video is off on this box (no FFmpeg libraries).
- We serve with `BASALT_NO_DFLASH=1` so the pack's own MTP drafter is used with `--spec 8`.

## What `qwen4-opt` adds (32 code commits after `qwen4-sm70`, `bcc4424`, plus docs)

- **GDN / QSA MoE decode**: `native_gu1_kernel` + fused swiglu->q8_1 (`24ce4d9`), `native_down16_iq_kernel` (`154de29`), `gu1_fast` (`9a3a930`), `gu1s` (`cbec21c`), hc8 `down4b_256`/`up4b_256` INT8 dp4a path (`24843be`, default on `157672e`, default off again `ac3d60c` - opt-in), `hc8_coop_kernel` cooperative-grid fusion (`6971590`, opt-in since `ac3d60c`), idle-CTA `p.apply` (`06ff1e8`), q8_1 tail fused into hc8_coop (`2a92e5b`).
- **MMVQ**: `native_mmvq_warp_kernel` 1-warp/row (`660fdeb`), `native_mmvq_warp2_kernel` double-buffered Q5_K/Q4_K (`b4ce399`), Q5K/Q4K traits hoist (`8a34953`), `__ldcs` weight loads (`e84a472`), IQ4_XS n2048 raw loads + prefetch (`1277466`).
- **Verify head / sampler**: q6k `q6k_head` BP=8 double-buffer (`82f0635`), 2048-wide dp4a 2-bit `q6k_vhead` verify head (`4be0cfd`), `q6k_vscore_dp4a` polish (`9e17b8e`), split greedy argmax (`faa79b0`).
- **Router**: cooperative exact router (`cc056d0`); opt-in `BASALT_ROUTER_FAST=1` (`d602870`, off by default, ~1 ULP).
- **Prefill copy**: group gather for resident experts (`20eea4b`).
- Env toggles: `BASALT_HC8_DP4A=1` / `BASALT_HC8_COOP=1` (opt-in approximate dp4a path, ~+10 %), `BASALT_GU1_SW=0`, `BASALT_MMVQ_W2=0`, `BASALT_ROUTER_FAST=1`.
- Per-step numbers are in the commit messages; details and the pack/vision recipe: [docs/qwen4-35b-a3b-iq3-xxs-v100.md](docs/qwen4-35b-a3b-iq3-xxs-v100.md).

## Build (V100, sm_70)

```bash
cmake -S . -B build70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=OFF
ninja -C build70 basalt basalt-bench
```

## Serve (V100-SXM2-16GB, 400k context, spec 8, vision on)

```bash
BASALT_NO_DFLASH=1 ./bin/basalt serve /path/Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_XXS-TANMTP3.basalt \
  --alias 'Qwen4-35B-A3B Uncensored GSQ-RCO IQ3_XXS (tanarchy v1.2)' --gpu 0 \
  --kv int8 --max-context 400000 --kv-resident 32768 --prefill 4096 \
  --mmap-experts --resident-experts --vram-reserve-mib 700 --ram-reserve-mib 4096 \
  --spec 8 --vision dynamic --port 18080 --host 0.0.0.0
```

## Lineage: what is upstream

The V100 port of Basalt (`qwen4-sm70` bring-up, the chat page and its docs) comes from
[ildargiv/lapilli-v100](https://github.com/ildargiv/lapilli-v100); those notes and the original project README are
kept in [docs/README-upstream.md](docs/README-upstream.md) and [docs/qwen4-v100-sm70.md](docs/qwen4-v100-sm70.md).
The upstream README's numbers are for other models/packs/hardware and are not repeated as ours here.

## License

MIT for Basalt; see LICENSE and docs/README-upstream.md for credits.
