"""Data for the live candidate page: live/data.json (run status + candidates) and live/curves.json (folded light curves).

python export_live.py            one export
python export_live.py --watch    export every 60 s until the orchestrator stops
"""
import glob
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import lcio
import search
import vet
from common import CACHE, ROOT, STATE_DIR
from dedupe import duplicates
from known_db import KnownDB
from orchestrator import STAGES
from stellar import ld_quadratic
from vet_all import tri_finished

LIVE = os.path.join(ROOT, "live")
LY_PER_PC = 3.26156
N_BINS = 121


def num(x, nd=6):
    """JSON-safe rounded float (None for missing / NaN)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return float(f"{x:.{nd}g}") if math.isfinite(x) else None


def read(path, default=None):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return default


def write(name, obj):
    tmp = os.path.join(LIVE, name + ".tmp")
    json.dump(obj, open(tmp, "w"), separators=(",", ":"), allow_nan=False)
    os.replace(tmp, os.path.join(LIVE, name))


def placeholder(star):
    """The TIC has no parameters for this star, so stellar.star_dict filled in a Sun-like one."""
    return star.get("R") == 1.0 and star.get("M") == 1.0 and star.get("Teff") == 5500


def deep_check(rep):
    """(verdict, TRICERATOPS result) of the manual deep vetting in results/<tic>_report.md, if it covers this signal's period."""
    path = os.path.join(ROOT, "results", f"{rep['tic']}_report.md")
    if not os.path.exists(path):
        return None, {}
    txt = open(path).read()
    per = re.search(r"P = ([\d.]+) d", txt.splitlines()[0])
    if not per or abs(float(per[1]) / rep["period"] - 1) > 1e-3:
        return None, {}
    verdict = re.search(r"^## Verdict: (.+)$", txt, re.M)
    tri = read(os.path.join(ROOT, "results", "deepvet", str(rep["tic"]), "tri.json"), {})
    return (verdict[1].split(" \u2014 ")[0] if verdict else None), (tri if "FPP_mean" in tri else {})


def curve(rep, known):
    """Folded, binned light curve (+-3 durations) in ppm relative to the out-of-transit level, plus the fitted model."""
    tic, hunt = rep["tic"], rep["hunt"]
    spoc = hunt == "A" or (hunt == "C" and os.path.exists(os.path.join(STATE_DIR, "A", f"{tic}.json")))
    d = search.prepare(lcio.load(tic, "spoc" if spoc else "ffi"), known, rep["star"], dict(search.CFG_A, bin_d=0))
    P, t0, dur = rep.get("period"), rep["t0_btjd"], rep["duration_h"] / 24
    ph = vet.phase(d["t"], t0, P) if P and math.isfinite(P) and hunt != "C" else d["t"] - t0
    m = np.abs(ph) < 3 * dur
    ph, f = ph[m], d["f"][m]
    edges = np.linspace(-3 * dur, 3 * dur, N_BINS + 1)
    idx = np.digitize(ph, edges) - 1
    base = np.median(f[np.abs(ph) > 0.75 * dur])
    x, y, e = [], [], []
    for i in range(N_BINS):
        v = f[idx == i]
        if len(v) >= 3:
            x.append(num((edges[i] + edges[i + 1]) / 2 * 24, 4))
            y.append(num((v.mean() / base - 1) * 1e6, 4))
            e.append(num(v.std() / np.sqrt(len(v)) * 1e6, 3))
    out = {"key": rep["key"], "h": x, "ppm": y, "err": e}
    fit = (rep.get("fit") or {}).get("prior") or {}
    if "k" in fit:
        grid = np.linspace(-3 * dur, 3 * dur, 181)
        mod = vet._batman_model([fit["dt"], fit["k"], fit["a_rs"], fit["b"]], grid, P, ld_quadratic(rep["star"]["Teff"]), 2 / 1440)
        out["mh"], out["mppm"] = [num(v * 24, 4) for v in grid], [num((v - 1) * 1e6, 4) for v in mod]
    return out


def export(db, curves):
    reps = [r for r in (read(p) for p in glob.glob(os.path.join(STATE_DIR, "vet", "*.json"))) if r]
    dup = duplicates(os.path.join(STATE_DIR, "vet"))
    surv = [r for r in reps if r.get("passed_all") and r["key"] not in dup]
    # Hunt C single events have no period and no TRICERATOPS test: only duotransits go on the atlas, one row per star
    seen = set()
    surv = [r for r in sorted(surv, key=lambda r: r["key"]) if r["hunt"] != "C" or
            (r.get("type") == "duotransit" and r["tic"] not in seen and not seen.add(r["tic"]))]
    e_plx = pd.read_csv(os.path.join(CACHE, "tic_params.csv"), usecols=["ID", "e_plx"]).drop_duplicates("ID").set_index("ID")["e_plx"]
    ps = subprocess.run(["ps", "-Ao", "command"], capture_output=True, text=True).stdout.splitlines()
    running = any("python" in l.split()[0] and "orchestrator.py" in l for l in ps if l.strip())
    cur = next((l.split()[-1] for l in ps if "tri_one.py" in l and "python" in l.split()[0]), None)

    cands = []
    for r in surv:
        s, tri = r["star"], read(os.path.join(STATE_DIR, "tri", f"{r['key']}.json"), {})
        verdict, deep_tri = deep_check(r)
        tri = deep_tri or tri  # more runs, and a speckle contrast curve where one exists
        known = db.entries(r["tic"])
        if r["key"] not in curves:
            try:
                curves[r["key"]] = curve(r, [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in known])
            except Exception as ex:
                print(f"curve {r['key']}: {ex!r}", flush=True)
                curves[r["key"]] = {"key": r["key"], "h": [], "ppm": [], "err": []}
        plx, ep = num(s.get("plx")), num(e_plx.get(r["tic"]))
        pc = num(s.get("d")) or (1000 / plx if plx and plx > 0 else None)
        noparam = placeholder(s)
        fpp = num(tri.get("FPP_mean"), 3)
        nfpp = num(tri.get("NFPP_mean"), 3)
        if verdict and verdict.startswith("REJECTED"):
            status = "rejected"
        elif r["key"] == cur:
            status = "testing"
        elif fpp is not None:
            status = "strong" if fpp < 0.015 and nfpp < 0.001 else "tested"
        elif noparam:
            status = "nodata"
        else:
            status = "waiting" if not tri or not tri_finished(tri) else "failed"
        fit = (r.get("fit") or {}).get("prior") or {}
        cands.append({
            "key": r["key"], "tic": r["tic"], "hunt": r["hunt"], "status": status, "deep": verdict,
            "imaging": bool(tri.get("contrast_curve")),
            "names": sorted({e["name"] for e in known}), "ra": num(s["ra"], 8), "dec": num(s["dec"], 8),
            "ly": num(pc * LY_PER_PC, 4) if pc else None,
            "lyUncertain": bool(pc and (not plx or plx <= 0 or (ep and plx / ep < 5))),
            "tmag": num(s.get("Tmag"), 4), "teff": None if noparam else num(s["Teff"], 4), "rstar": None if noparam else num(s["R"], 3),
            "period": num(r.get("period"), 7), "durH": num(r["duration_h"], 3), "depth": num(r["depth_ppm"], 3),
            "snr": num(r.get("snr_box") or r.get("snr"), 3), "rp": None if noparam else num(r.get("rp_rearth"), 3),
            "rpErr": None if noparam else num(r.get("rp_err_rearth"), 2), "teq": None if noparam else num(r.get("teq_k"), 3),
            "k": num(fit.get("k"), 4), "b": num(fit.get("b"), 3), "fpp": fpp, "fppStd": num(tri.get("FPP_std"), 2), "nfpp": nfpp,
            "transits": [[num(t["tc"], 8), num(t["depth"] * 1e6, 3), num(t["err"] * 1e6, 3)]
                         for t in r["steps"].get("9_per_transit", {}).get("transits", [])][:60]})
    done = read(os.path.join(STATE_DIR, "orchestrator.json"), {}).get("done", {})
    power = open(os.path.join(ROOT, "logs", "power.log")).read().splitlines()[-1:] or [""]
    write("data.json", {
        "generated": int(time.time()), "running": running, "paused": running and "paused=True" in power[0],
        "stage": next((x for x in STAGES if x not in done), "finished"), "stages": [[x, done.get(x)] for x in STAGES], "current": cur,
        "searched": {h: len(glob.glob(os.path.join(STATE_DIR, h, "*.json"))) for h in "ABC"},
        "signals": len(reps), "candidates": cands})
    write("curves.json", [curves[c["key"]] for c in cands])
    print(time.strftime("%H:%M:%S"), f"{len(cands)} candidates, stage running={running}, testing {cur}", flush=True)
    return running


if __name__ == "__main__":
    db = KnownDB.load(run_checks=False)
    curves = {c["key"]: c for c in read(os.path.join(LIVE, "curves.json"), []) if c.get("h")}
    while export(db, curves) and "--watch" in sys.argv:
        time.sleep(60)
