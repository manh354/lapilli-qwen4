"""Attach a DFlash 2 block drafter to an existing inkling2 pack (Lapilli).

    python3 tools/convert/dflash2_graft.py --drafter DIR --into PACK.basalt --undo-dir DIR [--workers N]
    python3 tools/convert/dflash2_graft.py --roll-back --into PACK.basalt --undo-dir DIR
    python3 tools/convert/convert.py --sections-from PACK.basalt --dflash2 DIR --out MODEL.basalt [--workers N] [--force]

DIR holds a DFlash2DraftModel (config.json and model.safetensors; for Inkling 2 Mini: incoai/Inkling-2-Mini-DFlash2, Apache-2.0).
The checkpoint converter writes such a drafter into the pack's `gguf` section (`--dflash2 DIR`), which takes the whole release.
A pack that already exists has its sections, so this tool appends one, `dflash2/weights`, and points `meta.tensors` at it:
pack.cpp reads a tensor from the section its meta entry names.  No other section moves (a DSpark drafter stays where it is, and
the engine runs the DFlash 2 one when a pack has both), and --roll-back restores the file bit for bit.  The converter's form
leaves PACK as it is and writes MODEL, the file --into would make of it (About > Models builds its pack that way).

The tensor map, the rounding (projections Q8_0 from BF16; norms and convolution bases F32; the selector BF16 without the padded
vocabulary rows) and the `inkling2.dflash2.*` settings are the checkpoint converter's own (checkpoint_inkling2.Dflash2), so the
drafter this writes is the one a pack built with --dflash2 carries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import pathlib
import shutil
import sys
import tempfile
from pathlib import Path

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_inkling2 as I  # noqa: E402
from convert import source_record  # noqa: E402
from gguf_writer import TYPE_IDS  # noqa: E402
from model_file import ModelFile, append_section, undo_append  # noqa: E402
import model_sections as S  # noqa: E402

SECTION = "dflash2/weights"
ALIGN = 4096


def die(msg: str) -> None:
    raise SystemExit("convert: " + msg)


class Target:
    """What checkpoint_inkling2.Dflash2 reads of the checkpoint the drafter was trained for: its text configuration."""

    def __init__(self, text: dict):
        self.text = text


def graft(drafter: Path, pack: Path, undo_dir: Path, workers: int) -> None:
    if not drafter.is_dir():
        die(f"missing input: {drafter}")
    if undo_dir.exists():
        die(f"undo directory exists: {undo_dir}")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != "inkling2":
        die(f"{pack}: not an inkling2 pack")
    kv = meta.setdefault("gguf_kv", {})
    if "inkling2.dflash2.block_count" in kv:
        die(f"{pack}: already carries a DFlash 2 drafter")
    tokens = kv.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        die(f"{pack}: meta has no tokenizer vocabulary")
    text = (meta.get("hf_config") or {}).get("text_config") or {}
    lacking = [k for k in ("unpadded_vocab_size", "hidden_size", "vocab_size", "num_hidden_layers", "loop_config") if k not in text]
    if lacking:
        die(f"{pack}: meta's hf_config lacks " + ", ".join(lacking))
    if int(text["unpadded_vocab_size"]) != len(tokens):
        die(f"{pack}: its configuration's vocabulary differs from its {len(tokens)} tokens")
    try:
        d = I.Dflash2(drafter, Target(text))
    except S.ConvertError as e:
        die(str(e))

    entries: dict[str, dict] = {}
    digests: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="basalt_dflash2_graft_", dir=str(pack.parent)) as tmp:
        section = Path(tmp) / "dflash2.section"
        with section.open("wb") as out, multiprocessing.Pool(workers) as pool:
            for name, t in d.tensors.items():
                out.write(b"\0" * ((-out.tell()) % ALIGN))
                off = out.tell()
                h = hashlib.sha256()
                try:
                    for part in (d.chunks(name, pool) if t.type_name == "Q8_0" else [d.float_bytes(name)]):
                        out.write(part)
                        h.update(part)
                except S.ConvertError as e:
                    die(str(e))
                n = out.tell() - off
                if n != t.expected_bytes():
                    die(f"{name}: {n} bytes written, {t.expected_bytes()} expected")
                entries[name] = {"type": t.type_name, "type_id": TYPE_IDS[t.type_name], "shape": [int(x) for x in t.ne],
                                 "bytes": n, "offset": off, "section": SECTION}
                digests[name] = h.hexdigest()
        meta["tensors"].update(entries)
        kv.update(d.kv())
        meta["dflash2"] = {"source": drafter.name, "section": SECTION,
                           "form": "projections Q8_0 from BF16, norms and conv base kernels F32, selector BF16 (padded "
                                   "vocabulary rows dropped)"}
        sources = meta.setdefault("sources", [])
        have = {s.get("path") for s in sources if isinstance(s, dict)}
        for f in d.files:
            # the checkpoint's own files may share a name (model.safetensors): the drafter's go by its directory's
            rec = source_record(f)
            if isinstance(rec, dict) and rec.get("path") in have:
                rec["path"] = f"{drafter.name}/{f.name}"
            sources.append(rec)
        new_meta = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        try:
            append_section(str(pack), SECTION, str(section), new_meta, str(undo_dir))
        except (ValueError, OSError, FileExistsError) as e:
            die(str(e))

    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new section does not read back as written; --roll-back puts the file back")
    blob = m.read(SECTION)
    for name, entry in entries.items():
        got = blob[entry["offset"]:entry["offset"] + entry["bytes"]]
        if hashlib.sha256(got).hexdigest() != digests[name]:
            die(f"{pack}: {name} reads back differently; --roll-back puts the file back")
    print(f"done: {pack} carries {len(entries)} dflash2 tensors in {SECTION} "
          f"({sum(e['bytes'] for e in entries.values()) / (1 << 20):.0f} MiB), {pack.stat().st_size / (1 << 30):.2f} GiB")


def copy_with(drafter: Path, base: Path, out: Path, workers: int, force: bool) -> None:
    """`base` with the drafter as a new file, written as <out>.partial and renamed at its end."""
    if not base.is_file():
        die(f"missing input: {base}")
    if not drafter.is_dir():
        die(f"missing input: {drafter}")
    if out.exists():
        if out.samefile(base):
            die(f"{out} is the pack it reads: --into adds the drafter in place")
        if not force:
            die(f"{out} exists; use --force to overwrite")
    part = out.with_name(out.name + ".partial")
    try:
        shutil.copyfile(base, part)
        with tempfile.TemporaryDirectory(prefix="basalt_dflash2_graft_", dir=str(out.parent)) as tmp:
            graft(drafter, part, Path(tmp) / "undo", workers)
        os.replace(part, out)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    print(f"done: {out} is {out.stat().st_size} bytes")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drafter", metavar="DIR", help="the DFlash2DraftModel directory (config.json, *.safetensors)")
    ap.add_argument("--into", metavar="PACK.basalt", required=True, help="the inkling2 pack to add the drafter to")
    ap.add_argument("--undo-dir", metavar="DIR", required=True, help="a new directory for what --roll-back restores")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--roll-back", action="store_true", help="restore the pack as it was before --into")
    a = ap.parse_args()
    pack = Path(a.into)
    undo = Path(a.undo_dir)
    if not pack.is_file():
        ap.error(f"missing input: {pack}")
    if a.roll_back:
        if a.drafter:
            ap.error("--roll-back takes only --into and --undo-dir")
        if not undo.is_dir():
            ap.error("--roll-back needs the pack and its undo directory")
        try:
            undo_append(str(pack), str(undo))
        except (ValueError, OSError) as e:
            die(str(e))
        print(f"done: {pack} is back to {pack.stat().st_size} bytes")
        return
    if not a.drafter:
        ap.error("--drafter is required without --roll-back")
    graft(Path(a.drafter), pack, undo, a.workers)


if __name__ == "__main__":
    main()
