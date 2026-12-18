"""Tests for giving a pack the experts of a newer pack of the same model (experts_graft.py, convert.py --experts-from)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from model_file import HEADER_BYTES, ModelFile, ModelWriter  # noqa: E402

EXPERTS = 3 * 4096 + 17
LAYOUT = b'{"experts":4,"rows":[1,2,3]}'


def compact(meta: dict) -> bytes:
    return json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def write_pack(path: pathlib.Path, sections: list[tuple[str, bytes]]) -> None:
    w = ModelWriter(str(path))
    for name, data in sections:
        w.add_bytes(name, data)
    w.close()


def run_tool(*args, fails: bool = False) -> str:
    r = subprocess.run([sys.executable, str(HERE / args[0]), *map(str, args[1:])], capture_output=True, text=True)
    if (r.returncode != 0) != fails:
        raise AssertionError(r.stdout + r.stderr)
    return r.stdout + r.stderr


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ExpertsGraft(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="basalt_experts_graft_test_")
        self.dir = pathlib.Path(self._tmp.name)
        self.base_meta = {"name": "Model", "checkpoint": {"dir": "Model", "experts": {"format": "nvfp4", "repack": "nearest"}},
                          "tensors": {"blk.0.ffn_up_exps.weight": {"section": "experts", "offset": 0}},
                          "license": {"name": "Apache License 2.0", "text": "Licensed … to you"}}
        self.newer_meta = {"name": "Model", "checkpoint": {"dir": "Model", "experts": {"format": "nvfp4", "repack": "GPTQ, damp 0.01",
                                                                                       "tail": "fp32 per expert"},
                                                           "sections_from": None},
                           "dense_i8": {"rows": 8}}
        self.base = self.dir / "base.basalt"
        write_pack(self.base, [("tokenizer/vocab.json", b'{"a":1}'), ("dense", bytes(range(256)) * 40),
                               ("experts", b"\x11" * EXPERTS), ("experts.layout", LAYOUT), ("gguf", b"\x07" * 5000),
                               ("meta", compact(self.base_meta))])
        self.newer_experts = bytes(i * 7 % 251 for i in range(EXPERTS))
        self.newer = self.dir / "newer.basalt"
        write_pack(self.newer, [("tokenizer/vocab.json", b'{"a":1}'), ("dense", b"\x05" * 900), ("dense_i8", b"\x06" * 300),
                                ("experts", self.newer_experts), ("experts.layout", LAYOUT), ("gguf", b"\x08" * 4000),
                                ("meta", compact(self.newer_meta))])
        self.before = {p: sha(p) for p in (self.base, self.newer)}

    def tearDown(self):
        self._tmp.cleanup()

    def pieces(self, name: str = "pieces", newer: pathlib.Path | None = None) -> pathlib.Path:
        """The three pieces About > Models downloads of a newer pack."""
        m = ModelFile(str(newer or self.newer))
        d = self.dir / name
        d.mkdir()
        (d / "header.bin").write_bytes((newer or self.newer).read_bytes()[:HEADER_BYTES])
        (d / "experts.section").write_bytes(m.read("experts"))
        (d / "meta.section").write_bytes(m.read("meta"))
        return d

    def graft(self, newer, out, *more, base=None, fails=False) -> str:
        return run_tool("experts_graft.py", "--experts-from", newer, "--base", base or self.base, "--out", out, *more, fails=fails)

    def left(self, stem: str) -> list[str]:
        return sorted(p.name for p in self.dir.iterdir() if p.name.startswith(stem))

    def test_the_new_pack_is_the_base_with_the_newer_experts(self):
        out = self.dir / "model.basalt"
        said = self.graft(self.newer, out)
        b, m = ModelFile(str(self.base)), ModelFile(str(out))
        self.assertEqual(m.names(), b.names())
        for name in m.names():
            self.assertTrue(m.verify(name), name)
            if name not in ("experts", "meta"):
                self.assertEqual(m.section(name), b.section(name), name)
                self.assertEqual(m.read(name), b.read(name), name)
        self.assertEqual(m.read("experts"), self.newer_experts)
        self.assertEqual(m.section("experts"), b.section("experts"))
        self.assertEqual(m.section("meta")[0], b.section("meta")[0])
        meta, want = json.loads(m.read("meta")), json.loads(b.read("meta"))
        want["checkpoint"]["experts"] = self.newer_meta["checkpoint"]["experts"]
        want["checkpoint"]["sections_from"] = {"size": self.newer.stat().st_size,
                                               "header_sha256": hashlib.sha256(self.newer.read_bytes()[:HEADER_BYTES]).hexdigest(),
                                               "copied": ["experts"]}
        self.assertEqual(meta, want)
        self.assertEqual(m.read("meta"), compact(want))               # the converter's own JSON form, non-ASCII kept
        raw, base_raw = out.read_bytes(), self.base.read_bytes()
        e_off, e_size = b.section("experts")
        m_off = b.section("meta")[0]
        self.assertEqual(raw[HEADER_BYTES:e_off], base_raw[HEADER_BYTES:e_off])   # every byte before the experts is BASE's
        self.assertEqual(raw[e_off + e_size:m_off], base_raw[e_off + e_size:m_off])
        self.assertEqual(len(raw), m_off + len(m.read("meta")))
        self.assertIn(f"SHA-256 {sha(out)}", said)
        self.assertEqual({p: sha(p) for p in (self.base, self.newer)}, self.before)
        self.assertEqual(self.left("model"), ["model.basalt"])

    def test_the_pieces_make_the_same_file_as_the_pack(self):
        a, b = self.dir / "from_pack.basalt", self.dir / "from_pieces.basalt"
        self.graft(self.newer, a)
        self.graft(self.pieces(), b)
        self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_convert_py_writes_the_same_file(self):
        a, b = self.dir / "tool.basalt", self.dir / "convert.basalt"
        self.graft(self.pieces(), a)
        args = ("convert.py", "--sections-from", self.base, "--experts-from", self.dir / "pieces", "--out", b)
        run_tool(*args)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertIn("--force", run_tool(*args, fails=True))
        run_tool(*args, "--force")
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertIn("takes --sections-from, --out and --force", run_tool(*args, "--name", "x", "--force", fails=True))
        self.assertIn("takes --sections-from, --out and --force",
                      run_tool("convert.py", "--experts-from", self.newer, "--out", self.dir / "x.basalt", fails=True))
        self.assertEqual(self.left("x."), [])

    def test_another_model_is_refused_and_nothing_is_written(self):
        other = self.dir / "other.basalt"
        write_pack(other, [("experts", b"\x01" * (EXPERTS + 1)), ("experts.layout", LAYOUT), ("meta", compact(self.newer_meta))])
        self.assertIn("not the same model", self.graft(other, self.dir / "out.basalt", fails=True))
        moved = self.dir / "moved.basalt"
        write_pack(moved, [("experts", self.newer_experts), ("experts.layout", LAYOUT + b" "), ("meta", compact(self.newer_meta))])
        self.assertIn("lay their experts out differently", self.graft(moved, self.dir / "out.basalt", fails=True))
        mute = self.dir / "mute.basalt"
        write_pack(mute, [("experts", self.newer_experts), ("experts.layout", LAYOUT), ("meta", compact({"name": "Model"}))])
        self.assertIn("checkpoint.experts", self.graft(mute, self.dir / "out.basalt", fails=True))
        self.assertEqual(self.left("out"), [])

    def test_damaged_pieces_are_refused_and_nothing_is_left(self):
        d = self.pieces()
        meta = bytearray((d / "meta.section").read_bytes())
        meta[5] ^= 1
        (d / "meta.section").write_bytes(bytes(meta))
        self.assertIn("its meta is not the one its header names", self.graft(d, self.dir / "out.basalt", fails=True))
        d = self.pieces("short")
        (d / "experts.section").write_bytes(self.newer_experts[:-1])
        self.assertIn("its header says", self.graft(d, self.dir / "out.basalt", fails=True))
        d = self.pieces("flipped")
        experts = bytearray(self.newer_experts)
        experts[EXPERTS // 2] ^= 0x40
        (d / "experts.section").write_bytes(bytes(experts))
        self.assertIn("its experts are not the ones its header names", self.graft(d, self.dir / "out.basalt", fails=True))
        (self.dir / "partial").mkdir()
        self.assertIn("no header.bin, experts.section, meta.section", self.graft(self.dir / "partial", self.dir / "out.basalt", fails=True))
        self.assertEqual(self.left("out"), [])

    def test_a_damaged_base_is_refused_and_nothing_is_left(self):
        raw = bytearray(self.base.read_bytes())
        off = ModelFile(str(self.base)).section("dense")[0]
        raw[off + 3] ^= 1
        bad = self.dir / "bad.basalt"
        bad.write_bytes(bytes(raw))
        self.assertIn("its dense section is not the one its header names", self.graft(self.newer, self.dir / "out.basalt", base=bad, fails=True))
        raw = bytearray(self.base.read_bytes())
        raw[HEADER_BYTES + 10] = 1
        bad.write_bytes(bytes(raw))
        self.assertIn("not zeros", self.graft(self.newer, self.dir / "out.basalt", base=bad, fails=True))
        bad.write_bytes(self.base.read_bytes() + b"\0")
        self.assertIn("its header says", self.graft(self.newer, self.dir / "out.basalt", base=bad, fails=True))
        self.assertEqual(self.left("out"), [])

    def test_a_pack_that_has_them_or_already_took_sections_is_refused(self):
        out = self.dir / "model.basalt"
        self.graft(self.newer, out)
        self.assertIn("already holds these experts", self.graft(self.newer, self.dir / "again.basalt", base=out, fails=True))
        third = self.dir / "third.basalt"
        write_pack(third, [("experts", b"\x22" * EXPERTS), ("experts.layout", LAYOUT), ("meta", compact(self.newer_meta))])
        self.assertIn("already holds sections of another pack", self.graft(third, self.dir / "again.basalt", base=out, fails=True))
        self.assertEqual(self.left("again"), [])

    def test_the_output_is_never_one_of_its_inputs_nor_overwritten_unasked(self):
        self.assertIn("is a file it reads", self.graft(self.newer, self.base, "--force", fails=True))
        self.assertIn("is a file it reads", self.graft(self.newer, self.newer, "--force", fails=True))
        out = self.dir / "model.basalt"
        out.write_bytes(b"keep")
        self.assertIn("--force", self.graft(self.newer, out, fails=True))
        self.assertEqual(out.read_bytes(), b"keep")
        self.graft(self.newer, out, "--force")
        self.assertTrue(ModelFile(str(out)).verify("experts"))
        self.assertEqual({p: sha(p) for p in (self.base, self.newer)}, self.before)


if __name__ == "__main__":
    unittest.main()
