# Qwen4-35B-A3B Uncensored GSQ-RCO IQ3_XXS on Tesla V100 (sm_70)

Branch `qwen4-opt` is the `qwen4-sm70` Qwen4-35B-A3B bring-up plus 32 further V100 speed commits, verified on the
**Uncensored GSQ-RCO IQ3_XXS** pack with its MTP drafter and an in-pack vision projector.

## Pack

- `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_XXS-TANMTP3.basalt` - built from
  [tanarchy/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF](https://huggingface.co/tanarchy/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF)
  (`...-IQ3_XXS-*.gguf`, GSQ-RCO v1.2), with the MTP drafter stored as `mtp/dense`, `mtp/dense.index`,
  `mtp/experts`, `mtp/experts.layout`, `mtp/draft_vocab`. 39,410,104,608 bytes, text only.
- Vision: `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf` from
  [OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF)
  (902,822,528 bytes, SHA-256 `b655d0bee61dd8c7832840d775fc184bf264d606412f1bf19967b5fd2416fead`) appended in place as the
  `vision/mmproj` section (no reconversion; `tools/model_file.py append_section`, `meta.vision = {"mmproj":"vision/mmproj","mmproj_bytes":902822528,"extra":[]}`)
  -> 40,323,844,416 bytes. The engine reads the BF16 tower in place; use the BF16 `mmproj` file, not the F16 one.

## Build

```bash
cmake -S . -B build70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=OFF
ninja -C build70 basalt basalt-bench
```

## Serve (V100-SXM2-16GB, 400k context, MTP spec 8, vision on)

```bash
BASALT_NO_DFLASH=1 ./bin/basalt serve /home/manh354/models/Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_XXS-TANMTP3.basalt \
  --alias 'Qwen4-35B-A3B Uncensored GSQ-RCO IQ3_XXS (tanarchy v1.2)' --gpu 0 \
  --kv int8 --max-context 400000 --kv-resident 32768 --prefill 4096 \
  --mmap-experts --resident-experts --vram-reserve-mib 700 --ram-reserve-mib 4096 \
  --spec 8 --vision dynamic --port 18080 --host 0.0.0.0
```

`BASALT_NO_DFLASH=1` keeps the pack's MTP drafter for `--spec 8`. Expected log:
`kv 1.0GiB cuda0 solo=400000 draft=0.0GiB` / `weights loaded, ctx=400000 images=on` (video off when FFmpeg is absent).
VRAM 15559 MiB used / 586 MiB free; host RAM about 12 GB used; every expert is resident.

## Measured (V100-SXM2-16GB, CUDA 12.9, 500 new tokens, spec 8, kv int8)

| test | tok/s | ms |
| --- | ---: | ---: |
| prompt (282 tokens) decode | 197.6 | 2530.9 |
| prompt prefill (282 tokens) | - | 528-556 |
| struct (97 tokens) decode | 368.7 | 1356.1 |
| conv (37 tokens) decode | 213.4 | 2342.9 |

- After the last two commits (`20eea4b`, `1277466`): prompt 197.23 / 195.29 / 197.90 (avg ~196.8), struct 370.00 / 370.85, conv 214.06 t/s; 500/500 outputs identical to the baseline.
- Long-context serving: requests with ~112k-token prompts complete at 178-228 t/s decode, 0.8-1.5 s TTFT.
- Vision: a 32x32 red PNG and a 48x48 blue PNG sent as `data:image/png;base64,...` under `image_url` are answered "Red" / "blue" (ttft 0.4 s, 44 prompt tokens).

## What `qwen4-opt` adds over `qwen4-sm70`

32 commits after `bcc4424` (`qwen4-sm70`); every kernel change below was verified 500/500 bit-exact on prompt / struct / conv outputs (env-gated opt-ins noted):

- GDN / QSA decode: `native_gu1_kernel` + fused swiglu->q8_1 (`24ce4d9`), `native_down16_iq_kernel` (`154de29`), `gu1_fast` (`9a3a930`), `gu1s` (`cbec21c`),
  hc8 `down4b_256`/`up4b_256` int8 dp4a path (`24843be`, default on `157672e`), `hc8_coop_kernel` cooperative-grid fusion (`6971590`), idle-CTA `p.apply` (`06ff1e8`), q8_1 tail fused into hc8_coop (`2a92e5b`).
- MMVQ: `native_mmvq_warp_kernel` 1-warp/row (`660fdeb`), `native_mmvq_warp2_kernel` double-buffered Q5_K/Q4_K (`b4ce399`),
  Q5K/Q4K traits hoist (`8a34953`), `__ldcs` weight loads (`e84a472`), IQ4_XS n2048 raw `uint2 __ldcs` loads + v=1 prefetch + register codebook lookup (`1277466`).
- Verify head / sampler: q6k `q6k_head` BP=8 double buffer (`82f0635`), `q6k_vhead` 2048-wide dp4a 2-bit verify head (`4be0cfd`), `q6k_vscore_dp4a` polish (`9e17b8e`), split greedy argmax (`faa79b0`).
- Router: cooperative exact router (`cc056d0`); optional `BASALT_ROUTER_FAST=1` (`d602870`, off by default, ~1 ULP change).
- Prefill copy: enable mmq group gather for 100% VRAM-resident experts (`20eea4b`): `copy16_group_kernel` replaces the single-expert copies, prefill 594.8 -> 528-556 ms (prompt), 341.7 -> 316-320 ms (struct).

Per-step decode numbers are in the commit messages. Optional env switches: `BASALT_HC8_DP4A=0`, `BASALT_GU1_SW=0`, `BASALT_MMVQ_W2=0`, `BASALT_ROUTER_FAST=1`.

## Notes

- `--kv-resident 32768` + `--kv int8` + `--vram-reserve-mib 700` is the 16 GB configuration (1.0 GiB int8 KV pool, 400000-token context);
  all 10240 experts are resident. Removing `--kv-resident` or a larger cache will not fit 16 GB with this pack.
- The Uncensored model keeps the Qwen4 vision tower: `--vision dynamic` encodes inside the engine, borrowing expert-cache slots per image (no standing VRAM).
- Spec-0 (no MTP) decode on this pack was not re-measured for this note; earlier Qwen4-35B-A3B IQ4_XS numbers are in docs/qwen4-v100-sm70.md.
