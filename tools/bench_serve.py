#!/usr/bin/env python3
"""Measure one running server with a fixed set of chat requests: the same client for every engine (stdlib only).

    bench_serve.py --url http://127.0.0.1:8080 --label NAME --prompts PROMPTS.jsonl --out RESULTS.jsonl
                   [--passes 3] [--warmup 1] [--model ID] [--timeout 3600]

Any server that answers OpenAI chat completions and returns llama.cpp's `timings` works: Lapilli's (serve/service.py,
request_timings: the engine's own decode clock) and llama-server measure decode the same way, tokens decoded over decode
time, and prefill as prompt tokens over prompt time, both inside the server (no HTTP, no queueing).

PROMPTS.jsonl, one request per line:
    {"id": "story", "messages": [{"role": "user", "content": "..."}] | "prompt": "...",
     "max_tokens": 300, "temperature": 0, "top_p": 0.95, "top_k": 20, "seed": 7, "thinking": false, "fresh": false}
or a long prompt built from a document (prefill), as basalt-bench builds its own:
    {"id": "prefill-16k", "document": "document.txt", "copies": 1.0, "question": "In one sentence, what is this document?"}
("Document:", the file's text `copies` times (a fraction keeps that share of its lines), a blank line, the question;
the path is relative to PROMPTS.jsonl). temperature 0 (or absent) is greedy. "thinking" sets chat_template_kwargs.enable_thinking. "fresh" starts the first user
message with a line no other request has, so no server can reuse a cached prefix (prefill runs).

Each pass sends every request once, in file order on even passes and reversed on odd ones (a slow drift of the card
then touches every request alike); the first --warmup passes are run and kept out of the summary. Every answer is
written to RESULTS.jsonl with its timings and the SHA-256 of its text: greedy requests must give one text per request
across passes, and two settings that claim the same output can be compared by that digest. The summary gives the
median of each figure over the measured passes.
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

SAMPLING = ("temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty", "repeat_penalty")


def document_prompt(p, base):
    lines = (base / p["document"]).read_text(encoding="utf-8").splitlines()
    copies = float(p.get("copies", 1.0))
    whole, part = int(copies), copies - int(copies)
    body = lines * whole + lines[:round(len(lines) * part)]
    return "Document:\n" + "\n".join(body) + "\n\n" + p.get("question", "In one sentence, what is this document?")


def request_body(p, model, nonce, base=Path(".")):
    if "document" in p:
        messages = [{"role": "user", "content": document_prompt(p, base)}]
    elif "messages" in p:
        messages = json.loads(json.dumps(p["messages"]))
    else:
        messages = [{"role": "user", "content": p["prompt"]}]
    if p.get("fresh"):
        for m in messages:
            if m["role"] == "user" and isinstance(m["content"], str):
                m["content"] = f"[request {nonce}]\n" + m["content"]
                break
    body = {"messages": messages, "max_tokens": int(p.get("max_tokens", 300)), "stream": False}
    if model:
        body["model"] = model
    for k in SAMPLING:
        if k in p:
            body[k] = p[k]
    if not p.get("temperature"):
        body["temperature"] = 0.0
        body["top_k"] = 1                  # greedy for servers that sample at temperature 0 anyway
    if "thinking" in p:
        body["chat_template_kwargs"] = {"enable_thinking": bool(p["thinking"])}
    if p.get("fresh"):
        body["cache_prompt"] = False       # llama-server: no prefix reuse (the nonce already makes it moot)
    return body


def post(url, body, timeout):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode())
    return out, time.perf_counter() - t0


def row_of(label, p, n_pass, warm, out, wall):
    ch = (out.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    text = (msg.get("reasoning_content") or "") + "\n\x00\n" + (msg.get("content") or "")
    t = out.get("timings") or {}
    u = out.get("usage") or {}
    return {"label": label, "id": p["id"], "pass": n_pass, "warmup": warm, "finish": ch.get("finish_reason"),
            "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "cache_n": t.get("cache_n"), "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
            "prompt_per_second": t.get("prompt_per_second"), "predicted_n": t.get("predicted_n"),
            "predicted_ms": t.get("predicted_ms"), "predicted_per_second": t.get("predicted_per_second"),
            "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
            "wall_s": round(wall, 3), "sha256": hashlib.sha256(text.encode()).hexdigest()}


def summary(rows):
    by = {}
    for r in rows:
        if not r["warmup"]:
            by.setdefault(r["id"], []).append(r)
    lines = []
    for pid, rs in by.items():
        def med(k):
            v = [r[k] for r in rs if r.get(k) is not None]
            return statistics.median(v) if v else None
        acc = [r["draft_n_accepted"] / r["draft_n"] for r in rs if r.get("draft_n")]
        texts = len({r["sha256"] for r in rs})
        d, p = med("predicted_per_second"), med("prompt_per_second")
        lines.append(f"{pid:<14} decode {d if d is not None else '-':>8} tok/s   prefill {p if p is not None else '-':>8} tok/s   "
                     f"{med('completion_tokens')} tokens out, {med('prompt_tokens')} in"
                     + (f", drafts accepted {100 * statistics.median(acc):.1f}%" if acc else "")
                     + f", {texts} distinct text{'s' if texts > 1 else ''} over {len(rs)} passes")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True, help="the engine and its setting, as the charts name it")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--model", default="")
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()
    prompts = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()]
    ids = [p["id"] for p in prompts]
    if len(set(ids)) != len(ids):
        sys.exit("two requests share an id")
    rows = []
    with open(a.out, "a", encoding="utf-8") as f:
        for n in range(a.warmup + a.passes):
            order = prompts if n % 2 == 0 else list(reversed(prompts))
            for p in order:
                try:
                    out, wall = post(a.url, request_body(p, a.model, uuid.uuid4().hex, Path(a.prompts).parent), a.timeout)
                except (urllib.error.URLError, TimeoutError, OSError) as e:
                    print(f"pass {n} {p['id']}: {e}", file=sys.stderr)
                    return 1
                r = row_of(a.label, p, n, n < a.warmup, out, wall)
                rows.append(r)
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"pass {n}{' (warm-up)' if r['warmup'] else ''} {p['id']}: decode {r['predicted_per_second']} tok/s, "
                      f"prefill {r['prompt_per_second']} tok/s, {r['completion_tokens']} tokens, {r['finish']}", flush=True)
    print(summary(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
