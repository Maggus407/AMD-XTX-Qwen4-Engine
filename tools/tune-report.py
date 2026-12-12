#!/usr/bin/env python3
"""Summarize measured timings, compare two winners.tsv files or replay K6."""

import argparse
import csv
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent / "tune"))
import metrics

KNOBS = {
    "mvr_iq4_xs": "MVR_RPG_IQ4 / MVR_LUT / MVR_DEDUP / wave",
    "mvr_q4_k": "MVR_RPG_Q4K / MVR_Q4B / MVR_DEDUP / wave",
    "mvd_q5_k": "MVD_RPG / MVD_WAVE",
    "mvd_q8_0": "MVD8_RPG / MVD8_WG / MVD8_WAVE",
    "hc_down_q8_0": "HC_XP / HC_DOWN_RPG",
    "hc_up_q6_k": "HC_XP",
    "gemm_f16": "PF_GEMM_WM / XROWS / AHEAD",
    "attn_sparse": "test threads / Q8 V load count",
    "moe_route": "test wave winner merge",
    "attn_topk": "test wave / load group",
    "attn_score": "test threads / blocks per wave",
    "gdn_delta_win": "test workgroup size / rows per wave",
    "pf_moe_sort": "test threads per expert",
    "pf_gdn_delta": "test workgroup size",
    "pack16": "pack16_order",
}


def save(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def logs(folder):
    results = {}
    for ok in sorted(folder.glob("*.ok")):
        path = ok.with_suffix(".log")
        data = path.read_bytes()
        if (
            hashlib.sha256(data).hexdigest() != ok.read_text().strip()
            or b"test result: ok. 1 passed;" not in data
        ):
            raise ValueError(f"unverified {path}")
        results[path.stem] = data.decode()
    return results


def costs(runs, folder):
    rows = []
    for phase in ("window", "prefill"):
        key = phase + "-profile-1"
        if key not in runs:
            continue
        total, times = metrics.profile(runs[key], phase)
        for label, us in times.items():
            k = label.split(":")[0]
            knobs = "lpr / wg / wave" if k.startswith("mv_") else KNOBS.get(k, "-")
            family = (
                "shapes"
                if k.startswith(("mv_", "mvd_", "mvr_"))
                else "windows"
                if k.startswith("hc_")
                else "gemm"
                if k == "gemm_f16"
                else "route"
                if k == "moe_route"
                else k.removeprefix("attn_")
                if k in ("attn_sparse", "attn_score", "attn_topk")
                else "delta"
                if k == "gdn_delta_win"
                else "sort"
                if k == "pf_moe_sort"
                else "gdn"
                if k == "pf_gdn_delta"
                else "pack"
            )
            swept = folder / (family + "-2.ok")
            date = "-"
            if knobs != "-" and swept.exists():
                date = (
                    datetime.datetime.fromtimestamp(swept.stat().st_mtime, datetime.UTC)
                    .date()
                    .isoformat()
                )
            rows.append(
                {
                    "phase": phase,
                    "kernel": label,
                    "us": us,
                    "pct": round(100 * us / total, 3),
                    "saving_10pct_us": round(us * 0.1, 2),
                    "swept_knobs": knobs,
                    "last_sweep_utc": date,
                }
            )
    return sorted(rows, key=lambda r: (r["phase"], -r["saving_10pct_us"]))


def report(folder):
    meta = json.loads((folder / "key.json").read_text())
    key = {k: meta[k] for k in ("driver", "uuid", "kernels", "model", "power", "wait")}
    key["attention"] = meta.get("attention", "paired")
    runs = logs(folder)
    failures = []
    for marker in sorted(folder.glob("*.failed")):
        path = marker.with_suffix(".log")
        data = path.read_bytes()
        if (
            path.stem in runs
            or hashlib.sha256(data).hexdigest() != marker.read_text().strip()
        ):
            raise ValueError(f"unverified {path}")
        failures.append(path.stem)
        print(f"FAILED {path.stem}. Prefill recommendations blocked.")
    rows = []

    def both(f):
        return [runs[k] for i in [1, 2] if (k := f"{f}-{i}") in runs]

    for name, fn in [
        ("pack", metrics.pack),
        ("gdn", metrics.gdns),
        ("sort", metrics.sorts),
        ("gemm", metrics.gemms),
        ("shapes", metrics.chains),
    ]:
        if len(pair := both(name)) == 2:
            rows.extend(fn(pair))
    for group in [
        "windows",
        "delta",
        "sparse",
        "score",
        "topk",
        "route",
        "k5",
        "k5b",
        "k6",
        "k10",
        "z1",
        "ma",
    ]:
        pair = both(group)
        if len(pair) == 2 or (group == "ma" and pair):
            results = list(metrics.windows(pair, group))
            if group in metrics.GRIDS and any("GRID_BITS " in t for t in pair):
                raw = runs.get(f"{group}-bits-1", "")
                if metrics.grid_coverage(group, raw) != {r["shape"] for r in results}:
                    raise ValueError(f"{group} raw output checks missing or incomplete")
            rows.extend(results)
    for family in ("delta", "sparse", "score", "topk", "route"):
        if len(pair := both(family)) == 2:
            save(folder / f"{family}.tsv", list(metrics.delta_detail(pair)))
    if len(both("chunk")) == 2:
        form = next(r["shape"] for r in rows if r["kernel"] == "gemm_f16")
        rows.append(
            metrics.chunk(
                both("chunk"),
                form,
                {"pad-1", "pad-candidate-1", "deep-1", "deep-candidate-1"}
                <= runs.keys(),
            )
        )
    for r in rows:
        r.update(key)
        name = r["shape"]
        if (
            r["verdict"] == "needs-bits"
            and r["kernel"] == "window-3col"
            and {f"cols-{name}", f"steps-{name}"} <= runs.keys()
        ):
            r["verdict"] = "verify"
        if failures and r["family"] == "prefill":
            r["verdict"] = "blocked-bits"
        if meta["power"] != "high" and r["verdict"] == "verify":
            r["verdict"] = "repeat-pinned"
    save(folder / "winners.tsv", rows)
    save(folder / "kernels.tsv", costs(runs, folder))
    ab = {}
    for t in both("windows"):
        for name, cost in re.findall(
            r"^ABL (\S+)\s+-?\d+\s+-?\d+\s+(-?\d+)", t, re.MULTILINE
        ):
            ab.setdefault(name, []).append(int(cost))
    save(
        folder / "ablation.tsv",
        [
            {
                "family": k,
                "paired_runs_us": ",".join(map(str, v)),
                "median_us": median(v),
            }
            for k, v in ab.items()
        ],
    )
    print(f"{len(runs)} verified jobs, {len(rows)} results in {folder}")
    if meta["power"] != "high":
        print("Automatic clocks. Diagnostic results only.")
    for r in rows:
        if r["verdict"] not in ("keep", "control"):
            print(
                f"{r['family']} {r['kernel']} {r['shape']} {r['gain_pct']:+.2f}% {r['verdict']}"
            )


def compare(paths):
    def keyed(p):
        with p.open() as f:
            data = list(csv.DictReader(f, delimiter="\t"))
        if not data:
            raise ValueError("empty winners table")
        return {
            (
                r["family"],
                r["kernel"],
                r["shape"]
                if r["kernel"]
                in ("window-3col", "pf_gdn_delta-2048", "pf_moe_sort-2048")
                else "",
            ): r
            for r in data
        }

    a, b = map(keyed, paths)
    for k in ("driver", "uuid", "kernels", "model", "power", "wait", "attention"):
        if {r.get(k) for r in a.values()} != {r.get(k) for r in b.values()}:
            print(f"measurement key changed: {k}")

    def verdict(r):
        if r is None:
            return "absent"
        return r["shape"] + " " + r["verdict"]

    changes = [
        (k, verdict(a.get(k)), verdict(b.get(k)))
        for k in sorted(a.keys() | b.keys())
        if verdict(a.get(k)) != verdict(b.get(k))
    ]
    for k, x, y in changes:
        print(f"{' '.join(k)}: {x} -> {y}")
    if not changes:
        print("No candidate or verdict changed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    paths = parser.parse_args().paths
    try:
        if len(paths) == 2:
            compare(paths)
        elif len(paths) != 1:
            parser.error("pass one results directory or two winners.tsv paths")
        elif paths[0].name == "shapes.txt":
            metrics.historical(paths[0])
        else:
            report(paths[0])
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        parser.error(str(e))
