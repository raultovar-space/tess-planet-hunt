"""Collapse duplicate survivors: same star, periods within 1% at a low-order alias (p/q, p,q <= 5).
A survivor with the same period (0.1%) as a signal that vetting rejected on that star is a leftover of it, at any
epoch: e.g. the secondary eclipse of a rejected eclipsing binary."""
import glob
import json
import os

ALIAS = sorted({p / q for p in range(1, 6) for q in range(1, 6)})


def duplicates(vet_dir, prefix=""):
    """Return {key: kept_key} for every passed_all report that duplicates a higher-SNR one on the same star."""
    reps, rejected = [], {}
    for p in glob.glob(os.path.join(vet_dir, f"{prefix}*.json")):
        try:
            r = json.load(open(p))
        except Exception:
            continue
        if r.get("passed_all") and r.get("period") == r.get("period"):
            reps.append(r)
        elif r.get("kill_step") not in (None, "1_known", "1b_snr", "error", "timeout") and r.get("period"):
            rejected.setdefault(r["tic"], []).append(r)  # rejected on physics or systematics, not just too weak
    reps.sort(key=lambda r: -float(r.get("snr_box") or r.get("snr") or 0))
    kept, dup = {}, {}
    for r in reps:
        bad = next((x for x in rejected.get(r["tic"], []) if abs(r["period"] / x["period"] - 1) < 1e-3), None)
        if bad:
            dup[r["key"]] = bad["key"]
            continue
        for k in kept.get(r["tic"], []):
            if any(abs(r["period"] / (f * k["period"]) - 1) < 0.01 for f in ALIAS):
                dup[r["key"]] = k["key"]
                break
        else:
            kept.setdefault(r["tic"], []).append(r)
    return dup
