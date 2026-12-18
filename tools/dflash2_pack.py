#!/usr/bin/env python3
"""DFlash 2 (Qwen4-35B-A3B) drafter -> one Basalt-named safetensors container.

Source of truth is the official checkpoint `RadixArk/Qwen4-35B-A3B-Dflash2` model.safetensors: 81 BF16
tensors, 395,158,784 parameters, the exact BF16 payload. The NInfer `.ninfer` extract in
/home/linux1/dfly_extract/dflash2/ is the same drafter round-tripped through a quantised format (max
deviation 1e-2, mean 4e-4 on the projections) plus ten `context_key`/`context_value` tensors the official
model does not have, so it is not the source.

Names are the ones `tools/convert/checkpoint_qwen35.py` writes and `src/models/qwen35/adapter.cpp`
reads, with one change of shape: the checkpoint keeps `fc.weight` as [2048, 10240], the pack keeps
`dflash.fc.{j}.weight` [2048, 2048] per target layer, cut along the columns exactly as the Qwen3.5
converter slices it.

    python3 dflash2_pack.py --safetensors model.safetensors --out dflash2.basalt-drafter.safetensors
    python3 dflash2_pack.py --extract DIR --check        # the NInfer extract, for cross-checking only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import sys

import numpy as np

TARGET_LAYERS = [19, 23, 27, 31, 35]

# official tensor suffix -> pack suffix, per layer (checkpoint_qwen35.py's DRAFTER_LAYER)
OFFICIAL_LAYER = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "attention_conv.base_kernel": "attn_conv.base",
    "attention_conv.kernel_projection.weight": "attn_conv.weight",
    "mlp_conv.base_kernel": "ffn_conv.base",
    "mlp_conv.kernel_projection.weight": "ffn_conv.weight",
}
OFFICIAL_GLOBAL = {
    "hidden_norm.weight": "dflash.hidden_norm.weight",
    "norm.weight": "dflash.norm.weight",
    "candidate_selector.hidden_projection.weight": "dflash.selector.hidden.weight",
    "candidate_selector.predecessor_codebook": "dflash.selector.pred",
    "candidate_selector.successor_codebook": "dflash.selector.succ",
}

# the NInfer extract's names, for --extract mode and for cross-checks
EXTRACT_LAYER = {
    "input_norm": "attn_norm.weight", "post_attention_norm": "post_attention_norm.weight",
    "attention/query": "attn_q.weight", "attention/key": "attn_k.weight", "attention/value": "attn_v.weight",
    "attention/output": "attn_output.weight", "attention/query_norm": "attn_q_norm.weight",
    "attention/key_norm": "attn_k_norm.weight", "attention/context_key": "attn_ck.weight",
    "attention/context_value": "attn_cv.weight", "attention_conv/base_kernel": "attn_conv.base",
    "attention_conv/kernel_projection": "attn_conv.weight", "mlp/gate": "ffn_gate.weight",
    "mlp/up": "ffn_up.weight", "mlp/down": "ffn_down.weight", "mlp_conv/base_kernel": "ffn_conv.base",
    "mlp_conv/kernel_projection": "ffn_conv.weight",
}
EXTRACT_GLOBAL = {
    "context_norm": "dflash.hidden_norm.weight", "final_norm": "dflash.norm.weight",
    "candidate_selector/hidden_projection": "dflash.selector.hidden.weight",
    "candidate_selector/predecessor_codebook": "dflash.selector.pred",
    "candidate_selector/successor_codebook": "dflash.selector.succ",
}


def die(msg: str):
    raise SystemExit(f"dflash2_pack: {msg}")


def read_safetensors(path: pathlib.Path):
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    return head, 8 + n


def official(path: pathlib.Path):
    head, base = read_safetensors(path)
    data = np.memmap(path, dtype="<u2", mode="r", offset=base)
    out, used = [], set()

    def take(name):
        t = head[name]
        a, b = t["data_offsets"]
        if b - a != int(np.prod(t["shape"])) * 2:
            die(f"{name}: {b - a} bytes for shape {t['shape']}")
        used.add(name)
        return np.asarray(data[a // 2:b // 2]).reshape(t["shape"])

    fc = take("fc.weight")
    rows, width = fc.shape
    if width != rows * len(TARGET_LAYERS):
        die(f"fc.weight is {fc.shape}: {width} is not {len(TARGET_LAYERS)} x {rows}")
    for j in range(len(TARGET_LAYERS)):
        out.append((f"dflash.fc.{j}.weight", np.ascontiguousarray(fc[:, j * rows:(j + 1) * rows])))

    for src, dst in OFFICIAL_GLOBAL.items():
        if src not in head:
            die(f"the file has no {src}")
        out.append((dst, take(src)))

    layers = sorted({int(k.split(".")[1]) for k in head if k.startswith("layers.")})
    if layers != list(range(len(layers))):
        die(f"the layers are not 0..N: {layers}")
    for l in range(len(layers)):
        for src, dst in OFFICIAL_LAYER.items():
            name = f"layers.{l}.{src}"
            if name not in head:
                die(f"layer {l} has no {src}")
            out.append((f"dflash.blk.{l}.{dst}", take(name)))
    if extra := sorted(set(head) - used):
        die(f"the file has tensors with no counterpart: {extra}")
    return out, len(head)


def extract(extract_dir: pathlib.Path):
    man = json.loads((extract_dir / "dflash2-manifest.json").read_text())
    by = {t["binding"].replace("dflash2/", ""): t for t in man["tensors"]}
    out, used = [], set()

    def take(binding):
        t = by[binding]
        p = extract_dir / t["file"]
        n = int(np.prod(t["shape"]))
        if p.stat().st_size != n * 2:
            die(f"{p}: {p.stat().st_size} bytes for shape {t['shape']}")
        used.add(binding)
        return np.fromfile(p, dtype="<u2", count=n).reshape(t["shape"])

    fc = take("feature_projection")
    rows, width = fc.shape
    if width != rows * len(TARGET_LAYERS):
        die(f"feature_projection is {fc.shape}")
    for j in range(len(TARGET_LAYERS)):
        out.append((f"dflash.fc.{j}.weight", np.ascontiguousarray(fc[:, j * rows:(j + 1) * rows])))
    for src, dst in EXTRACT_GLOBAL.items():
        out.append((dst, take(src)))
    layers = sorted({int(k.split("/")[1]) for k in by if k.startswith("layers/")})
    for l in range(len(layers)):
        for src, dst in EXTRACT_LAYER.items():
            out.append((f"dflash.blk.{l}.{dst}", take(f"layers/{l}/{src}")))
    if extra := sorted(set(by) - used):
        die(f"the extract has tensors with no counterpart: {extra}")
    return out, len(by)


def write_safetensors(path: pathlib.Path, tensors, meta: dict):
    header, off, report = {}, 0, {}
    for name, a in tensors:
        b = a.astype("<u2", copy=False).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        report[name] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "shape": list(a.shape)}
        off += len(b)
    js = json.dumps({"__metadata__": meta, **header}, separators=(",", ":")).encode("utf-8")
    js += b" " * ((8 - (len(js) + 8) % 8) % 8)
    tmp = pathlib.Path(str(path) + ".partial")
    with tmp.open("wb") as f:
        f.write(len(js).to_bytes(8, "little"))
        f.write(js)
        for _, a in tensors:
            f.write(a.astype("<u2", copy=False).tobytes())
    tmp.replace(path)
    if path.stat().st_size != 8 + len(js) + off:
        die(f"{path}: size mismatch after writing")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--safetensors", help="the official model.safetensors")
    g.add_argument("--extract", help="the NInfer extract directory")
    ap.add_argument("--out", default="/home/linux1/dfly_extract/dflash2.basalt-drafter.safetensors")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.safetensors:
        tensors, nsrc = official(pathlib.Path(a.safetensors))
        source = "RadixArk/Qwen4-35B-A3B-Dflash2 model.safetensors (official BF16)"
    else:
        tensors, nsrc = extract(pathlib.Path(a.extract))
        source = "NInfer dflash2 extract (quantised round-trip, cross-check only)"
    nbytes = sum(x.nbytes for _, x in tensors)
    print(f"{nsrc} source tensors -> {len(tensors)} pack tensors, {nbytes} bytes")
    if a.check:
        print("check: every source tensor is consumed, every shape is consistent; nothing written")
        return 0
    meta = {"arch": "dflash2-qwen4", "source": source, "target_layers": TARGET_LAYERS,
            "is_causal": True, "sliding_window": 2048, "block_size": 8, "selector_rank": 256,
            "selector_top_k": 16, "tensors": len(tensors)}
    report = write_safetensors(pathlib.Path(a.out), tensors, meta)
    print(f"wrote {a.out} ({pathlib.Path(a.out).stat().st_size} bytes)")
    pathlib.Path(a.out + ".sha256.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
