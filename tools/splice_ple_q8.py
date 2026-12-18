#!/usr/bin/env python3
"""splice_ple_q8.py - replace a .basalt pack's per_layer_token_embd.weight (the PLE n-gram table, IQ4_NL) with the
Q8_0 rows of the official standalone PLE table GGUF (SC117/Qwen4-35B-A3B-abliterated-Strata: Qwen4-35B-A3B-PLE-Q8_0.gguf).

    python3 tools/splice_ple_q8.py OLD.basalt Qwen4-35B-A3B-PLE-Q8_0.gguf OUT.basalt

The table is the last tensor of the `gguf` section (nothing after it), so the new gguf section is the old bytes up to
the table's offset followed by the Q8_0 rows; the sections after it shift and are re-aligned to 2 MiB by ModelWriter,
which also recomputes every section's SHA-256.  meta.tensors[...] gets the new type/shape/bytes; a `ple_splice`
record names the source file and its SHA-256.  The old pack is never modified."""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_file import ModelFile, ModelWriter
from gguf_reader import GGUFFile

CHUNK = 64 << 20
Q8_ROW_BYTES = 136  # 128 values: 4 Q8_0 blocks of 34 bytes


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main(argv):
    if len(argv) != 4:
        sys.exit(__doc__)
    old_path, q8_path, out_path = argv[1:4]
    if os.path.exists(out_path):
        sys.exit(f'{out_path} exists: refusing to overwrite')
    old = ModelFile(old_path)
    meta = json.loads(old.read('meta'))
    T = meta['tensors'].get('per_layer_token_embd.weight')
    if T is None or T.get('type') != 'IQ4_NL' or T.get('type_id') != 20:
        sys.exit(f"old pack's PLE table is not IQ4_NL: {T}")
    table_off, old_bytes = T['offset'], T['bytes']
    old_rows, dim = T['shape'][1], T['shape'][0]
    g_off, g_size = old.section('gguf')
    if table_off + old_bytes != g_size:
        sys.exit('the PLE table is not the last bytes of the gguf section; this splice does not apply')
    later = [(n, t) for n, t in meta['tensors'].items() if t.get('offset', 0) > table_off]
    if later:
        sys.exit(f'tensors after the table: {later[:3]}')
    g = GGUFFile(q8_path)
    if len(g.tensors) != 1 or g.tensors[0].name != 'per_layer_token_embd.weight':
        sys.exit('the Q8 file is not the standalone PLE table GGUF')
    qt = g.tensors[0]
    if qt.type_name != 'Q8_0' or len(qt.shape) != 2 or qt.shape[0] != dim:
        sys.exit(f'unexpected Q8 table tensor: {qt.type_name} {qt.shape}')
    rows = qt.shape[1]
    new_bytes = rows * Q8_ROW_BYTES
    if qt.expected_bytes() != new_bytes or qt.offset != 0:
        sys.exit('unexpected Q8 table layout')
    abs_off = g.data_start + qt.offset
    qsize = os.path.getsize(q8_path)
    if abs_off + new_bytes != qsize:
        sys.exit(f'the Q8 file is {qsize} bytes, table needs {abs_off}+{new_bytes}')
    if rows > old_rows:
        sys.exit('the Q8 table has more rows than the old one')
    if T.get('offset') % 4096:
        sys.exit('unaligned table start')
    print(f'Q8 table: {rows} rows x {Q8_ROW_BYTES} B = {new_bytes} B (sha256 of file: {sha256_file(q8_path)})', flush=True)
    T.update({'type': 'Q8_0', 'type_id': 8, 'bytes': new_bytes, 'shape': [dim, rows]})
    meta['ple_splice'] = {'tool': 'tools/splice_ple_q8.py', 'source': os.path.basename(q8_path),
                          'source_sha256': sha256_file(q8_path), 'new_rows': rows, 'new_row_bytes': Q8_ROW_BYTES,
                          'replaced': {'type': 'IQ4_NL', 'rows': old_rows, 'row_bytes': 72}}
    meta_bytes = json.dumps(meta, separators=(',', ':')).encode('utf-8')
    w = ModelWriter(out_path)
    for name, (off, size, _dig) in old.sections.items():
        if name == 'meta':
            continue
        if name == 'gguf':
            def gen():
                with open(old_path, 'rb') as f:
                    f.seek(g_off)
                    left = table_off
                    while left > 0:
                        b = f.read(min(CHUNK, left))
                        if not b:
                            raise IOError('short read old gguf')
                        left -= len(b)
                        yield b
                with open(q8_path, 'rb') as qf:
                    qf.seek(abs_off)
                    left = new_bytes
                    while left > 0:
                        b = qf.read(min(CHUNK, left))
                        if not b:
                            raise IOError('short read Q8 table')
                        left -= len(b)
                        yield b
            w.add_chunks('gguf', gen())
        else:
            w.add_file(name, old_path, off, size)
    w.add_bytes('meta', meta_bytes)
    w.close()
    new = ModelFile(out_path)
    print(f'wrote {out_path}: {os.path.getsize(out_path)} bytes', flush=True)
    for name, (off, size, dig) in new.sections.items():
        print(f'  {name:28s} off={off:12d} size={size:12d}')
    assert new.section('gguf') == (g_off, table_off + new_bytes), new.section('gguf')
    assert new.verify('meta') and new.read('meta') == meta_bytes
    ng = new.section('gguf')[0]
    with open(new.path, 'rb') as nf, open(q8_path, 'rb') as qf, open(old_path, 'rb') as of:
        for probe in (0, table_off - (1 << 20), table_off - 4096):
            n = (1 << 20) if probe != table_off - 4096 else 4096
            of.seek(g_off + probe); nf.seek(ng + probe)
            if of.read(n) != nf.read(n):
                sys.exit(f'prefix mismatch at {probe}')
        for probe in (0, new_bytes - (1 << 20)):
            nf.seek(ng + table_off + probe); qf.seek(abs_off + probe)
            if nf.read(1 << 20) != qf.read(1 << 20):
                sys.exit(f'table mismatch at {probe}')
    print('spot checks OK (gguf prefix identical to old pack; table heads/tails identical to the Q8 GGUF)')


if __name__ == '__main__':
    main(sys.argv)
