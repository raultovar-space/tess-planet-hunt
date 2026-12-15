"""Vet every signal that survived the search (Hunts A, B, C), then TRICERATOPS on full survivors.

python vet_all.py [--no-tri] [--workers 6]
Checkpoints: state/vet/<hunt>_<tic>_<i>.json, state/tri/<key>.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # one thread per worker: CPU limit (~80%) is set by the worker count

import argparse
import sys
import glob
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from common import STATE_DIR, get_logger

COINCIDENT_D, COINCIDENT_MIN = 0.25, 3  # chance rate is ~0.1 other star per event; 3+ stars at once = systematic
MAX_EVENTS_PER_STAR = 3  # a long-period planet shows 1-2 events in TESS; many "singles" = variability
VET_DIR = os.path.join(STATE_DIR, "vet")


def coincident_counts(events):
    """events: [(tic, tc)] -> {(tic, tc): number of distinct TICs with an event within COINCIDENT_D d}."""
    tc = np.array([t for _, t in events])
    tics = np.array([s for s, _ in events])
    return {(s, t): len(set(tics[np.abs(tc - t) < COINCIDENT_D])) for s, t in events}
TRI_DIR = os.path.join(STATE_DIR, "tri")
for d in (VET_DIR, TRI_DIR):
    os.makedirs(d, exist_ok=True)


_DB = None


def _db():
    global _DB
    if _DB is None:
        from known_db import KnownDB
        _DB = KnownDB.load(run_checks=False)
    return _DB


class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout()


def _vet_periodic(args):
    key, hunt, tic, kind, sig, cfg = args
    import signal
    import lcio
    import stellar
    import vet
    db = _db()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(1200)
    star = {}
    try:
        star = stellar.star_dict(stellar.get([tic]).loc[tic])
        lc = lcio.load(tic, kind)
        known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(tic)]
        rep = vet.vet_signal(tic, hunt, sig, lc, star, db, known, kind, cfg)
    except _Timeout:
        rep = {"tic": tic, "hunt": hunt, "error": "vetting timeout 1200 s", "failed": ["timeout: skipped after 20 min"],
               "passed_all": False, "kill_step": "timeout", "period": sig["period"], "snr": sig["snr"], "sde": sig["sde"]}
        open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "skipped.log"), "a").write(f"vet {key}: timeout\n")
    except Exception as ex:
        rep = {"tic": tic, "hunt": hunt, "error": repr(ex)[:400], "failed": [f"error: {ex!r}"[:200]], "passed_all": False,
               "kill_step": "error", "period": sig["period"], "snr": sig["snr"], "sde": sig["sde"]}
    finally:
        signal.alarm(0)
    rep["key"] = key
    rep["star"] = star
    json.dump(rep, open(os.path.join(VET_DIR, f"{key}.json"), "w"), default=float)
    return key, rep


def _vet_single(args):
    key = args[0]
    try:
        return _vet_single_inner(args)
    except Exception as ex:
        rep = {"key": key, "tic": args[1], "hunt": "C", "failed": [f"error: {ex!r}"[:200]], "passed_all": False,
               "kill_step": "error", "snr": args[4].get("snr"), "period": np.nan, "star": {}}
        json.dump(rep, open(os.path.join(VET_DIR, f"{key}.json"), "w"), default=float)
        return key, rep


def _vet_single_inner(args):
    """Hunt C events: star-level known check, edge/shape (from the search), density-vs-duration, radius, Gaia, centroid."""
    key, tic, kind, res, ev = args
    import stellar
    import vet
    import search
    db = _db()
    star = stellar.star_dict(stellar.get([tic]).loc[tic])
    rep = {"key": key, "tic": tic, "hunt": "C", "t0_btjd": ev["tc"], "duration_h": ev["dur_d"] * 24,
           "depth_ppm": ev["depth"] * 1e6, "snr": ev["snr"], "sde": np.nan, "steps": {}, "failed": [], "star": star}
    duo = res.get("duo")
    periods = duo["allowed_periods"] if duo else []
    rep["type"] = "duotransit" if duo and duo.get("consistent") else "single"
    rep["allowed_periods"] = periods
    rep["period"] = min(periods) if periods else np.nan
    rep["n_transits"] = 2 if rep["type"] == "duotransit" else 1

    def record(name, ok, info):
        rep["steps"][name] = dict(info, passed=bool(ok))
        if not ok:
            rep["failed"].append(f"{name}: {info.get('reason', '')}")

    # 1: known? a known ephemeris predicting a transit at this time, or any allowed period matching a known one
    status, why = ("KNOWN_STAR" if db.entries(tic) else "NEW"), ""
    for e in db.entries(tic):
        if np.isfinite(e["t0"]) and (not np.isfinite(e["period"]) or e["period"] <= 0):
            if abs(e["t0"] - ev["tc"]) < 1:
                status, why = "KNOWN", f"single-transit entry {e['name']}"
        elif np.isfinite(e["t0"]) and np.isfinite(e["period"]) and e["period"] > 0:
            # a known planet's transit that drifted past the search mask
            off = abs(ev["tc"] - (e["t0"] + np.round((ev["tc"] - e["t0"]) / e["period"]) * e["period"]))
            d = e.get("dur_h")
            dur = d / 24 if d is not None and np.isfinite(d) and d > 0 else 4 / 24
            if off < dur + 0.1:
                status, why = "KNOWN", f"{off:.2f} d from a predicted transit of {e['name']}"
        for P in periods[:200]:
            s, w = db.is_known(tic, P, ev["tc"], ev["dur_d"] * 24, star["ra"], star["dec"])
            if s == "KNOWN":
                status, why = s, w
                break
    rep["known_status"] = status
    record("1_known", status != "KNOWN", {"status": status, "reason": why})
    ncoin = ev.get("n_coincident", 1)
    nstar = sum(1 for e in res.get("events", []) if e.get("accepted"))
    edge = ev["near_edge"] or ev["near_dump"]
    bad = edge or ncoin >= COINCIDENT_MIN or nstar > MAX_EVENTS_PER_STAR
    record("2_systematics", not bad,
           {"n_coincident_stars": ncoin, "n_events_this_star": nstar, "reason": "" if not bad else
            "event at gap/sector edge or momentum dump" if edge else
            f"{ncoin} different stars show an event within {COINCIDENT_D} d: spacecraft-wide systematic"
            if ncoin >= COINCIDENT_MIN else
            f"{nstar} separate single events on this star: variability or an unmasked periodic signal"})
    record("3_shape", ev["shape_ok"], {"reason": ev["shape_reason"]})
    pmax = max(periods) if periods else 1000.0
    t14 = search.t14_max(pmax, star["R"], star["M"])
    record("4_density", ev["dur_d"] <= 1.3 * t14,
           {"t14_max_at_pmax_h": t14 * 24, "reason": "" if ev["dur_d"] <= 1.3 * t14 else
            f"duration {ev['dur_d'] * 24:.1f} h too long for this star even at P={pmax:.0f} d"})
    k = np.sqrt(max(ev["depth"], 0))
    props = vet.planet_props(rep["period"] if np.isfinite(rep["period"]) else 100.0, k, star)
    rep.update(props)
    record("5_radius", props["rp_rjup"] < 2.0, {"reason": "" if props["rp_rjup"] < 2 else f"Rp {props['rp_rjup']:.2f} RJ"})
    if not rep["failed"]:
        record("7_gaia", *vet.gaia_check(star, ev["depth"], db))
        record("6_centroid", *vet.centroid_test(tic, star, 1e6, ev["tc"], ev["dur_d"], [ev["sector"]], kind))
    rep["passed_all"] = not rep["failed"]
    rep["kill_step"] = rep["failed"][0].split(":")[0] if rep["failed"] else None
    json.dump(rep, open(os.path.join(VET_DIR, f"{key}.json"), "w"), default=float)
    return key, rep


def duo_partner_check():
    """A duotransit is two events of one planet: if either event fails vetting, both fail."""
    reps = {}
    for p in glob.glob(os.path.join(VET_DIR, "C_*.json")):
        r = json.load(open(p))
        if r.get("type") == "duotransit":
            reps.setdefault(r["tic"], []).append((p, r))
    for pairs in reps.values():
        bad = [r for _, r in pairs if not r.get("passed_all") and r.get("kill_step") != "duo_partner"]
        for p, r in pairs:
            if r.get("passed_all") and bad:
                r["failed"].append(f"duo_partner: other event {bad[0]['key']} failed ({bad[0]['kill_step']})")
                r["passed_all"], r["kill_step"] = False, "duo_partner"
                json.dump(r, open(p, "w"), default=float)


def tri_finished(prev):
    """True if a saved TRICERATOPS result needs no new run (success, skip, or a real error already retried once)."""
    if "error" not in prev:
        return True
    if "NameResolutionError" in prev["error"]:  # the Mac was offline: says nothing about the star, always retry
        return False
    return prev.get("attempts", 1) >= 2


def wait_online(log, host="mastresolver.stsci.edu"):
    import socket
    import time
    while True:
        try:
            socket.getaddrinfo(host, 80)
            return
        except OSError:
            log.warning(f"cannot resolve {host} (offline?) - waiting 60 s")
            time.sleep(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-tri", action="store_true")
    ap.add_argument("--hunt", choices=["A", "B", "C"], default=None)
    ap.add_argument("--tri-threads", type=int, default=5)
    a = ap.parse_args()
    hunts = [a.hunt] if a.hunt else ["A", "B", "C"]
    import search
    log = get_logger("vet_all")
    jobs, cjobs = [], []
    for hunt, kind, cfg in (("A", "spoc", search.CFG_A), ("B", "ffi", search.CFG_B)):
        if hunt not in hunts:
            continue
        for p in glob.glob(os.path.join(STATE_DIR, hunt, "*.json")):
            r = json.load(open(p))
            for i, s in enumerate(r.get("signals", [])):
                if not s.get("accepted"):
                    continue
                key = f"{hunt}_{r['tic']}_{i}"
                if not os.path.exists(os.path.join(VET_DIR, f"{key}.json")):
                    jobs.append((key, hunt, r["tic"], kind, s, cfg))
    cres = [json.load(open(p)) for p in (glob.glob(os.path.join(STATE_DIR, "C", "*.json")) if "C" in hunts else [])]
    ncoin = coincident_counts([(r["tic"], e["tc"]) for r in cres for e in r.get("events", []) if e.get("accepted")])
    for r in cres:
        kind = "spoc" if os.path.exists(os.path.join(STATE_DIR, "A", f"{r['tic']}.json")) else "ffi"
        for i, ev in enumerate(e for e in r.get("events", []) if e.get("accepted")):
            key = f"C_{r['tic']}_{i}"
            if not os.path.exists(os.path.join(VET_DIR, f"{key}.json")):
                cjobs.append((key, r["tic"], kind, r, dict(ev, n_coincident=ncoin[(r["tic"], ev["tc"])])))
    log.info(f"vetting {len(jobs)} periodic signals and {len(cjobs)} single events")
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_vet_periodic, j) for j in jobs] + [ex.submit(_vet_single, j) for j in cjobs]
        for f in as_completed(futs):
            key, rep = f.result()
            log.info(f"{key}: {'PASS' if rep.get('passed_all') else 'fail'} {rep.get('failed', [])[:1]}")
    if "C" in hunts:
        duo_partner_check()
    if a.no_tri:
        return
    # step 10: TRICERATOPS on full survivors, one at a time in a subprocess that may use `--tri-threads`
    # numba threads (the vetting pool is finished, so this stays inside the same CPU budget)
    import subprocess
    import time as _t
    from dedupe import duplicates
    dup = duplicates(VET_DIR)
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ, NUMBA_NUM_THREADS=str(a.tri_threads), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    reps = []
    for p in glob.glob(os.path.join(VET_DIR, "*.json")):
        try:
            reps.append(json.load(open(p)))
        except Exception:
            pass
    reps.sort(key=lambda r: -float(r.get("snr_box") or r.get("snr") or 0))  # best first
    for rep in reps:
        key = rep.get("key")
        out = os.path.join(TRI_DIR, f"{key}.json")
        if not rep.get("passed_all") or rep.get("hunt") not in hunts:
            continue
        if os.path.exists(out):
            prev = json.load(open(out))
            if tri_finished(prev):
                continue
            attempts = prev.get("attempts", 1) + 1
        else:
            attempts = 1
        if key in dup:
            json.dump({"skipped": f"duplicate of {dup[key]}"}, open(out, "w"))
            continue
        if rep["hunt"] == "C" and rep.get("type") != "duotransit":
            json.dump({"skipped": "single transit: period unconstrained"}, open(out, "w"))
            continue
        wait_online(log)
        t0 = _t.time()
        try:
            subprocess.run([sys.executable, "-W", "ignore", os.path.join(here, "tri_one.py"), key], env=env, cwd=here,
                           timeout=3 * 3600, check=False)
        except subprocess.TimeoutExpired:
            json.dump({"error": "TRICERATOPS timeout after 3 h"}, open(out, "w"))
        if os.path.exists(out):
            res = json.load(open(out))
            res["attempts"] = attempts
            json.dump(res, open(out, "w"), default=float)
        log.info(f"{key}: TRICERATOPS done in {(_t.time() - t0) / 60:.0f} min")

if __name__ == "__main__":
    main()
