#!/usr/bin/env python3
"""Append a DFlash 2 drafter section (dflash) to a .basalt pack.

    python3 tools/splice_dflash.py PACK.basalt DFLASH2_F16.safetensors UNDO_DIR

The section payload is the F16 safetensors container produced by
tools/convert/dflash2_pack.py (81 official tensors -> 85 dflash.* tensors).
The pack's meta gets a "dflash" provenance record. Nothing else moves.
"""
from __future__ import annotations
import hashlib, json, os, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_file import ModelFile, append_section  # noqa: E402


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    pack, src, undo = sys.argv[1:4]
    m = ModelFile(pack)
    names = m.names()
    if "dflash" in names:
        print("dflash section already present in", pack)
        return 1
    size = os.path.getsize(src)
    with open(src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    ts = {k: v for k, v in hdr.items() if k != "__metadata__"}
    bad = [k for k, v in ts.items() if v["dtype"] != "F16"]
    if len(ts) != 85 or bad:
        print("unexpected drafter container: %d tensors, non-F16: %s" % (len(ts), bad[:4]))
        return 1
    for k in list(ts):
        if not k.startswith("dflash."):
            print("tensor not in the dflash.* namespace:", k)
            return 1
    h = hashlib.sha256()
    with open(src, "rb") as f:
        while True:
            b = f.read(64 << 20)
            if not b:
                break
            h.update(b)
    meta = json.loads(m.read("meta"))
    meta["dflash"] = {
        "section": "dflash",
        "source": "RadixArk/Qwen4-35B-A3B-Dflash2 (model.safetensors)",
        "dtype": "F16",
        "tensors": len(ts),
        "bytes": size,
        "sha256": h.hexdigest(),
        "block": 8,
        "target_layers": [19, 23, 27, 31, 35],
        "window": 2048,
    }
    new_meta = json.dumps(meta, separators=(",", ":")).encode()
    print("meta: %d -> %d bytes; appending dflash %d bytes" % (len(m.read("meta")), len(new_meta), size))
    append_section(pack, "dflash", src, new_meta, undo)
    v = ModelFile(pack)
    ok = v.verify("dflash") and v.verify("meta")
    print("sections:", len(v.names()), "| verify dflash/meta:", ok)
    for k in ("gguf", "experts", "dense", "mtp/dense", "hc8"):
        assert k in v.names()
    print("dflash section at", v.section("dflash"), "file bytes", os.path.getsize(pack))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
