"""Give a pack the experts of a newer pack of the same model (Lapilli).

    python3 tools/convert/experts_graft.py --experts-from NEWER --base BASE.basalt --out MODEL.basalt [--force]
    python3 tools/convert/convert.py --sections-from BASE.basalt --experts-from NEWER --out MODEL.basalt [--force]

NEWER is the newer .basalt pack, or a directory holding three pieces of it (what About > Models downloads, about half of
the file): header.bin, its first 64 KiB; experts.section and meta.section, those two sections byte for byte. Its `experts`
section must be the size of BASE's and its `experts.layout` the same, to the bit: the engine then reads it as it reads
BASE's. Qwen4-35B-A3B: the pack its packer published on 5 December 2026 (jesdga/Qwen4-35B-A3B-Basalt, revision
1b3070221a) holds NVFP4 experts calibrated with GPTQ, in the layout of the first pack's (revisions c0bba5d2 and 48ac2749),
whose other sections this fork reads; the newer pack's own int8 dense and head and FP8 hyper-connections it does not.

MODEL is BASE with NEWER's `experts`. Every other byte is BASE's (its header, each section in its place, the zeros between
them) but for the header's file size, its `experts` and `meta` entries, and the `meta` section, BASE's last: BASE's meta with
`checkpoint.experts` taken from NEWER's (how those experts were made, word for word) and `checkpoint.sections_from` naming
NEWER (its size and the SHA-256 of its header, which holds each of its sections' SHA-256). The file is the same whether NEWER
is the pack or its pieces. Checked before anything is written: both headers, BASE's layout, the experts' size and layout,
NEWER's meta against its header; while the file is written, each section against the header it comes from (BASE's, or
NEWER's for the experts). MODEL is written as MODEL.partial and renamed when whole; the SHA-256 of the whole file, computed
as it is written, is printed at the end. It reads and writes 64 MiB at a time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from model_file import COPY_CHUNK, ENTRY, HEADER, HEADER_BYTES, MAGIC, SECTION_ALIGN, VERSION  # noqa: E402

PIECES = ("header.bin", "experts.section", "meta.section")


def die(msg: str) -> None:
    raise SystemExit("convert: " + msg)


class Header:
    """A version 2 header: the file's size and each section's offset, size, SHA-256 and place in the table."""

    def __init__(self, raw: bytes, what: str):
        if len(raw) < HEADER_BYTES:
            die(f"{what}: {len(raw)} bytes, not a whole header")
        magic, version, n, total, _ = HEADER.unpack_from(raw, 0)
        if magic != MAGIC:
            die(f"{what}: not a .basalt model file")
        if version != VERSION:
            die(f"{what}: .basalt version {version}, this tool reads version {VERSION}")
        if not 0 < n <= (HEADER_BYTES - HEADER.size) // ENTRY.size:
            die(f"{what}: {n} sections")
        self.raw, self.total, self.what = bytes(raw[:HEADER_BYTES]), total, what
        self.sections: dict[str, tuple[int, int, bytes, int]] = {}
        for i in range(n):
            name, off, size, digest, _ = ENTRY.unpack_from(raw, HEADER.size + i * ENTRY.size)
            name = name.rstrip(b"\0").decode("utf-8")
            if name in self.sections:
                die(f"{what}: two sections named {name}")
            self.sections[name] = (off, size, digest, i)

    def get(self, name: str) -> tuple[int, int, bytes, int]:
        if name not in self.sections:
            die(f"{self.what}: no {name} section")
        return self.sections[name]


class Newer:
    """NEWER: a whole pack, or the directory of its three pieces."""

    def __init__(self, path: Path):
        if path.is_dir():
            missing = [p for p in PIECES if not (path / p).is_file()]
            if missing:
                die(f"{path}: no " + ", ".join(missing))
            raw = (path / "header.bin").read_bytes()
            if len(raw) != HEADER_BYTES:
                die(f"{path / 'header.bin'}: {len(raw)} bytes, a header is {HEADER_BYTES}")
            self.header = Header(raw, str(path / "header.bin"))
            self.experts_file, self.experts_at = path / "experts.section", 0
            size = self.header.get("experts")[1]
            if self.experts_file.stat().st_size != size:
                die(f"{self.experts_file}: {self.experts_file.stat().st_size} bytes, its header says {size}")
            self.meta = (path / "meta.section").read_bytes()
        elif path.is_file():
            with path.open("rb") as f:
                self.header = Header(f.read(HEADER_BYTES), str(path))
                if path.stat().st_size != self.header.total:
                    die(f"{path}: {path.stat().st_size} bytes, its header says {self.header.total}")
                self.experts_file, self.experts_at = path, self.header.get("experts")[0]
                off, size, _, _ = self.header.get("meta")
                f.seek(off)
                self.meta = f.read(size)
        else:
            die(f"missing input: {path}")
        _, size, digest, _ = self.header.get("meta")
        if len(self.meta) != size or hashlib.sha256(self.meta).digest() != digest:
            die(f"{path}: its meta is not the one its header names")
        try:
            meta = json.loads(self.meta)
        except ValueError:
            die(f"{path}: its meta is not JSON")
        experts = meta.get("checkpoint", {}).get("experts") if isinstance(meta, dict) and isinstance(meta.get("checkpoint"), dict) else None
        if not isinstance(experts, dict):
            die(f"{path}: its meta does not say how its experts were made (checkpoint.experts)")
        self.experts_record = experts


def _copy(src, dst, n: int, sums) -> None:
    """n bytes from src's position to dst, every hash of `sums` fed with them."""
    left = n
    while left:
        b = src.read(min(COPY_CHUNK, left))
        if not b:
            raise OSError(f"{src.name}: short read")
        dst.write(b)
        for h in sums:
            h.update(b)
        left -= len(b)


def copy_with(newer_path: Path, base: Path, out: Path, force: bool) -> str:
    """BASE with NEWER's experts, written as <out>.partial and renamed at its end; returns the new file's SHA-256."""
    if not base.is_file():
        die(f"missing input: {base}")
    newer = Newer(newer_path)
    with base.open("rb") as f:
        b = Header(f.read(HEADER_BYTES), str(base))
    if base.stat().st_size != b.total:
        die(f"{base}: {base.stat().st_size} bytes, its header says {b.total}")
    if out.exists():
        if out.samefile(base) or (newer_path.is_file() and out.samefile(newer_path)):
            die(f"{out} is a file it reads")
        if not force:
            die(f"{out} exists; use --force to overwrite")
    _, e_size, e_digest, _ = b.get("experts")
    _, n_size, n_digest, _ = newer.header.get("experts")
    if n_size != e_size:
        die(f"experts: {e_size} bytes in {base}, {n_size} in {newer_path}: not the same model")
    if b.get("experts.layout")[2] != newer.header.get("experts.layout")[2]:
        die(f"experts.layout: {base} and {newer_path} lay their experts out differently")
    if n_digest == e_digest:
        die(f"{base} already holds these experts")
    order = sorted(b.sections.items(), key=lambda kv: kv[1][0])
    end = HEADER_BYTES
    for name, (off, size, _, _) in order:
        if off % SECTION_ALIGN or off < end:
            die(f"{base}: its {name} section at byte {off} is not where a pack's next section starts")
        end = off + size
    m_off, m_size, m_digest, m_index = b.get("meta")
    if order[-1][0] != "meta" or end != b.total:
        die(f"{base}: meta is not its last section, or the file goes on past it")

    with base.open("rb") as f:
        f.seek(m_off)
        raw = f.read(m_size)
    if hashlib.sha256(raw).digest() != m_digest:
        die(f"{base}: its meta is not the one its header names")
    meta = json.loads(raw)
    ck = meta.get("checkpoint") if isinstance(meta, dict) else None
    if not isinstance(ck, dict):
        die(f"{base}: its meta has no checkpoint record")
    if ck.get("sections_from") is not None:
        die(f"{base}: it already holds sections of another pack (checkpoint.sections_from)")
    ck["experts"] = newer.experts_record
    ck["sections_from"] = {"size": newer.header.total, "header_sha256": hashlib.sha256(newer.header.raw).hexdigest(),
                           "copied": ["experts"]}
    new_meta = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    head = bytearray(b.raw)
    total = m_off + len(new_meta)
    HEADER.pack_into(head, 0, MAGIC, VERSION, len(b.sections), total, b.raw[HEADER.size - 40:HEADER.size])
    for name, digest, size in (("experts", n_digest, e_size), ("meta", hashlib.sha256(new_meta).digest(), len(new_meta))):
        off, _, _, i = b.get(name)
        at = HEADER.size + i * ENTRY.size
        reserved = b.raw[at + ENTRY.size - 16:at + ENTRY.size]
        ENTRY.pack_into(head, at, name.encode("utf-8"), off, size, digest, reserved)

    part = out.with_name(out.name + ".partial")
    whole = hashlib.sha256()
    try:
        with base.open("rb") as fb, newer.experts_file.open("rb") as fe, part.open("wb") as w:
            w.write(head)
            whole.update(head)
            pos = HEADER_BYTES
            for name, (off, size, digest, _) in order:
                fb.seek(pos)
                gap = fb.read(off - pos)
                if gap.strip(b"\0"):
                    die(f"{base}: bytes that are not zeros before its {name} section")
                w.write(gap)
                whole.update(gap)
                h = hashlib.sha256()
                if name == "experts":
                    fe.seek(newer.experts_at)
                    _copy(fe, w, size, (h, whole))
                    if h.digest() != n_digest:
                        die(f"{newer_path}: its experts are not the ones its header names")
                    print(f"experts: {size} bytes from {newer_path}, SHA-256 {n_digest.hex()} as its header says", flush=True)
                elif name == "meta":
                    w.write(new_meta)
                    whole.update(new_meta)
                else:
                    fb.seek(off)
                    _copy(fb, w, size, (h, whole))
                    if h.digest() != digest:
                        die(f"{base}: its {name} section is not the one its header names")
                pos = off + size
            w.flush()
            os.fsync(w.fileno())
        if part.stat().st_size != total:
            die(f"{part}: {part.stat().st_size} bytes written, {total} expected")
        os.replace(part, out)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    sha = whole.hexdigest()
    print(f"done: {out} is {total} bytes, SHA-256 {sha}", flush=True)
    return sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experts-from", metavar="NEWER", required=True,
                    help="the newer pack, or a directory of its pieces: header.bin, experts.section, meta.section")
    ap.add_argument("--base", metavar="BASE.basalt", required=True, help="the pack whose experts are replaced")
    ap.add_argument("--out", metavar="MODEL.basalt", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    a = ap.parse_args()
    copy_with(Path(a.experts_from), Path(a.base), Path(a.out), a.force)


if __name__ == "__main__":
    main()
