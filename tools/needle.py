#!/usr/bin/env python3
"""Needle retrieval at depth through the endpoint (TODO G1 / T4).

    tools/needle.py --url http://127.0.0.1:18090 --out DIR/needle.jsonl
        [--sizes 32000,64000,128000,250000] [--at 0.9,0.5,0.1] [--max-tokens 2048]

The haystack is the code of bench/workloads/long250k.txt (llama.cpp source in one code block). For
every size (prompt tokens, approximate: the text is cut at a line by the file's characters per token;
the server's own count is recorded) and every position (share of the haystack's lines), one request:
a comment line with a passphrase unique to the request is put at that line, and the single user
message asks for it after the code. Greedy (temperature 0), thinking at the template's default, one
request at a time. A request passes when the passphrase is in the answer's content (not only in its
reasoning). Positions run from the deepest needle to the shallowest so that a server with a prompt
cache reuses the shared prefix.

Prints one line per request and writes one JSON row each: size, position, needle line number,
prompt tokens, cached tokens, completion tokens, prefill and decode time as the server reports
them, pass / fail, the answer.
"""
import argparse
import json
import pathlib
import sys
import time
import urllib.request

REPO = pathlib.Path(__file__).resolve().parent.parent
SOURCE = REPO / "bench/workloads/long250k.txt"
SOURCE_TOKENS = 249_978  # bench/workloads/README.md
INTRO = (
    "Below are C++ source files from llama.cpp in one code block. One comment line in them does not "
    "belong to the code: it states a deployment passphrase. Read the files, then answer the question "
    "after the code block.\n\n```cpp\n"
)
QUESTION = (
    "```\n\nQuestion: what is the deployment passphrase stated in the comment line? Answer with the "
    "passphrase only, exactly as written."
)
WORDS = ["amber", "basalt", "cobalt", "dune", "ember", "fjord", "garnet", "heron", "indigo", "juniper",
         "kestrel", "lichen", "marble", "nickel", "ochre", "pewter"]


def haystack():
    text = SOURCE.read_text()
    body = text.split("```cpp\n", 1)[1].rsplit("```", 1)[0]
    return body.splitlines(keepends=True), len(text) / SOURCE_TOKENS


def build(lines, chars_per_token, size, at, n):
    budget = int(size * chars_per_token) - len(INTRO) - len(QUESTION)
    kept, used = [], 0
    for line in lines:
        if used + len(line) > budget:
            break
        kept.append(line)
        used += len(line)
    secret = f"{WORDS[n % len(WORDS)]}-{WORDS[(7 * n + 3) % len(WORDS)]}-{4096 + 977 * n % 5000}"
    row = int(at * len(kept))
    needle = f'// NOTE(ops): the deployment passphrase for this build is "{secret}".\n'
    return INTRO + "".join(kept[:row]) + needle + "".join(kept[row:]) + QUESTION, secret, row, len(kept)


def ask(url, prompt, max_tokens):
    body = json.dumps({
        "model": "amd-engine",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "cache_prompt": True,
        "stream": False,
    }).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    return d, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="32000,64000,128000,250000")
    ap.add_argument("--at", default="0.9,0.5,0.1")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--dry", action="store_true", help="build the prompts and print their sizes only")
    a = ap.parse_args()
    lines, cpt = haystack()
    failed = n = 0
    out = None if a.dry else open(a.out, "w")
    for size in map(int, a.sizes.split(",")):
        for at in map(float, a.at.split(",")):
            prompt, secret, row, rows = build(lines, cpt, size, at, n)
            n += 1
            if a.dry:
                print(f"size {size:>7} at {at:.2f}: line {row} of {rows}, {len(prompt)} characters, {secret}")
                continue
            d, wall = ask(a.url, prompt, a.max_tokens)
            msg = d["choices"][0]["message"]
            answer = msg.get("content") or ""
            ok = secret in answer
            failed += not ok
            u, tm = d.get("usage", {}), d.get("timings", {})
            rec = {
                "size": size, "at": at, "line": row, "lines": rows, "secret": secret, "pass": ok,
                "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                "cached_tokens": tm.get("cache_n"), "prompt_ms": tm.get("prompt_ms"),
                "predicted_ms": tm.get("predicted_ms"), "wall_s": round(wall, 2),
                "finish_reason": d["choices"][0].get("finish_reason"), "answer": answer[:400],
                "reasoning_chars": len(msg.get("reasoning_content") or ""),
            }
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"size {size:>7} at {at:.2f}: {'pass' if ok else 'FAIL'}  prompt {rec['prompt_tokens']} tokens "
                  f"(cached {rec['cached_tokens']}), {rec['completion_tokens']} generated, {wall:.1f} s  "
                  f"answer {answer.strip()[:60]!r}", flush=True)
    if not a.dry:
        print(f"{n - failed} of {n} needles found")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
