#!/usr/bin/env python3
"""Needle retrieval at depth through the endpoint (TODO G1 / T4, N5).

    tools/needle.py --url http://127.0.0.1:18090 --out DIR/needle.jsonl
        [--sizes 32000,64000,128000,250000] [--at 0.9,0.5,0.1|tail] [--max-tokens 2048] [--triple]

The haystack is the code of bench/workloads/long250k.txt (llama.cpp source in one code block). For
every size (prompt tokens, approximate: the text is cut at a line by the file's characters per token;
the server's own count is recorded) and every position (share of the haystack's lines, or `tail`:
after the last kept line, the marker the last partial chunk and the tail that goes through the
windows carry — Basalt issue #1540), one request: a comment line with a passphrase unique to the
request is put at that line, and the single user message asks for it after the code. With `--triple`
one request per size carries every position's needle at once — the three spread over the prompt's
depth, the ring and the host tier at 262144 — and the question asks for all of them; such a row
passes only when every passphrase is found. Greedy (temperature 0), thinking at the template's
default, one request at a time. A request passes when the passphrase is in the answer's content (not
only in its reasoning). Positions run from the deepest needle to the shallowest so that a server
with a prompt cache reuses the shared prefix.

Prints one line per request and writes one JSON row each: size, position (a list under "triple":
true), the needle line numbers, the secrets, prompt tokens, cached tokens, completion tokens,
prefill and decode time as the server reports them, pass / fail, the answer.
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
QUESTION_TRIPLE = (
    "```\n\nQuestion: three comment lines in the code each state a deployment passphrase. Answer with "
    "the three passphrases, in the order they appear in the code, one per line, exactly as written."
)
WORDS = ["amber", "basalt", "cobalt", "dune", "ember", "fjord", "garnet", "heron", "indigo", "juniper",
         "kestrel", "lichen", "marble", "nickel", "ochre", "pewter"]


def secret_of(n):
    return f"{WORDS[n % len(WORDS)]}-{WORDS[(7 * n + 3) % len(WORDS)]}-{4096 + 977 * n % 5000}"


def kept_lines(lines, chars_per_token, size):
    budget = int(size * chars_per_token) - len(INTRO) - len(QUESTION)
    kept, used = [], 0
    for line in lines:
        if used + len(line) > budget:
            break
        kept.append(line)
        used += len(line)
    return kept


def build(lines, chars_per_token, size, at, n):
    kept = kept_lines(lines, chars_per_token, size)
    secret = secret_of(n)
    needle = f'// NOTE(ops): the deployment passphrase for this build is "{secret}".\n'
    if at == "tail":
        row = len(kept)  # after the last kept line: the end the last partial chunk carries
        return INTRO + "".join(kept) + needle + QUESTION, secret, row, len(kept)
    row = int(at * len(kept))
    return INTRO + "".join(kept[:row]) + needle + "".join(kept[row:]) + QUESTION, secret, row, len(kept)


def build_triple(lines, chars_per_token, size, ats, n):
    kept = kept_lines(lines, chars_per_token, size)
    secrets = [secret_of(n + k) for k in range(len(ats))]
    rows = [len(kept) if at == "tail" else int(at * len(kept)) for at in ats]
    needles = {
        row: f'// NOTE(ops): deployment passphrase {k + 1} of {len(ats)} is "{secrets[k]}".\n'
        for k, row in enumerate(rows)
    }
    if len(needles) != len(rows):
        raise ValueError(f"the --at positions land on the same line: {ats}")
    out = [INTRO]
    for i, line in enumerate(kept):
        if i in needles:
            out.append(needles.pop(i))
        out.append(line)
    out.extend(needles.values())  # a tail needle goes after the last kept line
    return "".join(out) + QUESTION_TRIPLE, secrets, sorted(rows), len(kept)


def haystack():
    text = SOURCE.read_text()
    body = text.split("```cpp\n", 1)[1].rsplit("```", 1)[0]
    return body.splitlines(keepends=True), len(text) / SOURCE_TOKENS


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
    ap.add_argument("--at", default="0.9,0.5,0.1",
                    help="shares of the haystack's lines, or `tail`; with --triple one needle per position")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--triple", action="store_true",
                    help="one request per size carrying every --at position's needle at once")
    ap.add_argument("--dry", action="store_true", help="build the prompts and print their sizes only")
    a = ap.parse_args()
    ats = [p if p == "tail" else float(p) for p in a.at.split(",")]
    lines, cpt = haystack()
    jobs, n = [], 0
    for size in map(int, a.sizes.split(",")):
        if a.triple:
            prompt, secrets, rows, nrows = build_triple(lines, cpt, size, ats, n)
            jobs.append({"size": size, "label": "triple", "prompt": prompt, "at": ats, "secrets": secrets,
                         "rows": rows, "lines": nrows, "triple": True})
            n += 1
            continue
        for at in ats:
            prompt, secret, row, nrows = build(lines, cpt, size, at, n)
            label = "at tail" if at == "tail" else f"at {at:.2f}"
            jobs.append({"size": size, "label": label, "prompt": prompt, "at": at, "secrets": [secret],
                         "rows": [row], "lines": nrows, "triple": False})
            n += 1
    failed = 0
    out = None if a.dry else open(a.out, "w")
    for job in jobs:
        size, label = job["size"], job["label"]
        if a.dry:
            where = "line" if len(job["rows"]) == 1 else "lines"
            print(f"size {size:>7} {label}: {where} {job['rows']} of {job['lines']}, "
                  f"{len(job['prompt'])} characters, {job['secrets']}")
            continue
        d, wall = ask(a.url, job["prompt"], a.max_tokens)
        msg = d["choices"][0]["message"]
        answer = msg.get("content") or ""
        ok = [secret in answer for secret in job["secrets"]]
        ok_all = all(ok)
        failed += not ok_all
        u, tm = d.get("usage", {}), d.get("timings", {})
        rec = {
            "size": size, "lines": job["lines"], "pass": ok_all,
            "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "cached_tokens": tm.get("cache_n"), "prompt_ms": tm.get("prompt_ms"),
            "predicted_ms": tm.get("predicted_ms"), "wall_s": round(wall, 2),
            "finish_reason": d["choices"][0].get("finish_reason"), "answer": answer[:400],
            "reasoning_chars": len(msg.get("reasoning_content") or ""),
        }
        if job["triple"]:
            rec.update(triple=True, at=ats, line=job["rows"], secret=job["secrets"])
            if not ok_all:
                rec["passes"] = ok
        else:
            rec.update(at=job["at"], line=job["rows"][0], secret=job["secrets"][0])
        out.write(json.dumps(rec) + "\n")
        out.flush()
        verdict = "pass" if ok_all else f"FAIL {ok}"
        print(f"size {size:>7} {label}: {verdict}  prompt {rec['prompt_tokens']} tokens "
              f"(cached {rec['cached_tokens']}), {rec['completion_tokens']} generated, {wall:.1f} s  "
              f"answer {answer.strip()[:60]!r}", flush=True)
    if not a.dry:
        print(f"{n - failed} of {n} needle requests passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
