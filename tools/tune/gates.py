"""Re-run the correctness checks under each distinct, eligible window setting."""

from flight import DELTA, GRIDS
from metrics import windows

W64 = {"MVD_WAVE": "64", "MVD8_WAVE": "64"}
CANDIDATES = {
    "w64": W64,
    "q8": {"MVD8_RPG": "8", "MVD8_WG": "128", "MVD8_WAVE": "64"},
    "wave64": {"MV_WAVE": "64"},
    "w64sh": W64 | {"MVR_DEDUP": "1"},
    "shared": {"MVR_DEDUP": "1"},
    "hc_xp": {"HC_XP": "1"},
    "rpg3": {"HC_DOWN_RPG": "3"},
    "rpg5": {"HC_DOWN_RPG": "5"},
    "old": {"MVR_LUT": "0", "MVR_Q4B": "0"},
    "lut": {"MVR_LUT": "2", "MVR_Q4B": "0"},
    "lut2": {"MVR_LUT": "2", "MVR_Q4B": "1"},
    "q4b": {"MVR_LUT": "0", "MVR_Q4B": "1"},
}


def with_checks(jobs, folder):
    checked = set()
    for job in jobs:
        yield job
        tag, _, _, _, rule = job
        if rule not in ("window", "window-set") or not tag.endswith("-2"):
            continue
        family = tag[:-2]
        pair = [(folder / f"{family}-{n}.log").read_text() for n in (1, 2)]
        rows = list(windows(pair, family))
        if family == "delta" or family in GRIDS:
            # A full 2,400-position replay is expensive. Check the fastest
            # qualifying geometry. The others retain their needs-bits status.
            eligible = [r for r in rows if r["verdict"] == "needs-bits"]
            rows = sorted(eligible, key=lambda r: -r["gain_pct"])[:1]
        for row in rows:
            name = row["shape"]
            if row["verdict"] != "needs-bits" or name in checked:
                continue
            checked.add(name)
            if family in GRIDS:
                env = {("MOE_GRID" if family == "route" else "ATTN_GRID"): name}
            elif family == "delta" and name in DELTA:
                env = {"GDN_WIN": name}
            else:
                env = CANDIDATES[name]
            yield f"cols-{name}", "matvec", "mv_cols", env, "bits"
            yield (
                f"steps-{name}",
                "window",
                "window_vs_steps",
                env | {"KV_Q8": "1"},
                "bits",
            )
