"""Hunt C: single-transit / duotransit search on Hunt A+B stars observed in >= 2 TESS years.

Box matched filter (durations 1-15 h) on a biweight-detrended light curve (window 3 x 15 h), with known
transits and accepted periodic signals masked. Event SNR = box depth / robust scatter of the filter output
at that duration (so red noise is included). Shape tests reject spikes, ramps, steps and gap-edge events.
Two events in different TESS years -> list of allowed periods gap/N not excluded by observed data.

python hunt_c.py [--workers 7] [--limit N]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # one thread per worker: CPU limit (~80%) is set by the worker count

import argparse
import glob
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from common import STATE_DIR, RateLogger, get_logger

DURS_H = [1, 1.5, 2, 3, 4.5, 6, 9, 12, 15]
SNR_MIN = 7.0


def tess_year(sector):
    """Observing year (1-based): Y1 S1-13, Y2 S14-26, Y3 S27-39, Y4 S40-55, Y5 S56-69, Y6 S70-83, Y7 S84-97, Y8 S98+"""
    for y, last in enumerate([13, 26, 39, 55, 69, 83, 97], 1):
        if sector <= last:
            return y
    return 8


def box_scan(t, f, dur):
    """Depth and robust SNR of a box of width dur centred on every 30-min grid point."""
    step = 0.5 / 24
    centers = np.arange(t.min(), t.max(), step)
    cs = np.concatenate([[0], np.cumsum(f)])
    n = len(t)
    lo_in = np.searchsorted(t, centers - dur / 2)
    hi_in = np.searchsorted(t, centers + dur / 2)
    wing = max(dur, 3 / 24)
    lo_out = np.searchsorted(t, centers - dur / 2 - wing)
    hi_out = np.searchsorted(t, centers + dur / 2 + wing)
    n_in = hi_in - lo_in
    n_pre, n_post = lo_in - lo_out, hi_out - hi_in
    s_in = cs[hi_in] - cs[lo_in]
    s_pre, s_post = cs[lo_in] - cs[lo_out], cs[hi_out] - cs[hi_in]
    with np.errstate(invalid="ignore", divide="ignore"):
        m_in = s_in / n_in
        m_pre, m_post = s_pre / n_pre, s_post / n_post
        depth = 0.5 * (m_pre + m_post) - m_in
    cad = np.median(np.diff(t))
    expect = dur / cad
    ok = (n_in >= max(3, 0.6 * expect)) & (n_pre >= 0.5 * wing / cad) & (n_post >= 0.5 * wing / cad)
    depth = np.where(ok, depth, np.nan)
    good = np.isfinite(depth)
    if good.sum() < 20:
        return centers, depth, np.full_like(depth, np.nan), m_pre, m_post
    d = depth[good]
    scat = 1.4826 * np.median(np.abs(d - np.median(d)))
    return centers, depth, depth / scat, m_pre, m_post


def shape_ok(t, f, tc, dur, depth, sig_pt):
    """Reject spikes (too few low points), ramps (unequal halves) and steps (pre != post)."""
    m = np.abs(t - tc) < dur / 2
    if m.sum() < 3:
        return False, "spike: <3 in-transit points"
    first, second = m & (t < tc), m & (t >= tc)
    if first.sum() >= 2 and second.sum() >= 2:
        d1, d2 = f[first].mean(), f[second].mean()
        err = sig_pt * np.sqrt(1 / first.sum() + 1 / second.sum())
        if abs(d1 - d2) > max(3 * err, 0.5 * depth):
            return False, f"ramp: halves differ by {abs(d1 - d2) * 1e6:.0f} ppm"
    pre = (t > tc - dur / 2 - max(dur, 0.125)) & (t < tc - dur / 2)
    post = (t < tc + dur / 2 + max(dur, 0.125)) & (t > tc + dur / 2)
    if pre.sum() > 2 and post.sum() > 2:
        step = abs(f[pre].mean() - f[post].mean())
        if step > 0.5 * depth:
            return False, f"step: pre/post differ by {step * 1e6:.0f} ppm"
    below = (f[m] < 1 - 0.5 * depth).sum()
    if below < 0.5 * m.sum():
        return False, "spike: dip carried by few points"
    return True, ""


def search_singles(t, f, e, gaps_edges, dumps):
    events = []
    sig_pt = 1.4826 * np.median(np.abs(f - np.median(f)))
    for dh in DURS_H:
        dur = dh / 24
        c, d, snr, pre, post = box_scan(t, f, dur)
        for i in np.where(np.nan_to_num(snr) >= SNR_MIN)[0]:
            events.append({"tc": float(c[i]), "dur_d": dur, "depth": float(d[i]), "snr": float(snr[i])})
    # merge: keep the best SNR within 1 day
    events.sort(key=lambda x: -x["snr"])
    kept = []
    for ev in events:
        if all(abs(ev["tc"] - k["tc"]) > 1.0 for k in kept):
            kept.append(ev)
    out = []
    for ev in kept:
        near_edge = len(gaps_edges) and np.min(np.abs(np.array(gaps_edges) - ev["tc"])) < max(0.5, ev["dur_d"])
        near_dump = len(dumps) and np.min(np.abs(np.array(dumps) - ev["tc"])) < ev["dur_d"]
        ok, why = shape_ok(t, f, ev["tc"], ev["dur_d"], ev["depth"], sig_pt)
        ev.update(shape_ok=ok, shape_reason=why, near_edge=bool(near_edge), near_dump=bool(near_dump),
                  accepted=bool(ok and not near_edge and not near_dump and ev["depth"] < 0.3))
        out.append(ev)
    return out


def allowed_periods(ev1, ev2, t, f, pmin=1.0):
    """Periods gap/N for which no predicted transit lands on observed data without a dip."""
    gap = ev2["tc"] - ev1["tc"]
    dur = 0.5 * (ev1["dur_d"] + ev2["dur_d"])
    depth = 0.5 * (ev1["depth"] + ev2["depth"])
    sig_pt = 1.4826 * np.median(np.abs(f - np.median(f)))
    allowed = []
    nmax = int(gap / pmin)
    for N in range(1, nmax + 1):
        P = gap / N
        ok = True
        k0, k1 = int(np.floor((t.min() - ev1["tc"]) / P)) - 1, int(np.ceil((t.max() - ev1["tc"]) / P)) + 1
        for k in range(k0, k1 + 1):
            tc = ev1["tc"] + k * P
            if abs(tc - ev1["tc"]) < 0.5 or abs(tc - ev2["tc"]) < 0.5:
                continue
            m = np.abs(t - tc) < 0.4 * dur
            if m.sum() < 3:
                continue
            d = np.median(f[(np.abs(t - tc) > dur) & (np.abs(t - tc) < 3 * dur)]) - f[m].mean() if m.any() else 0
            if d < depth - 3 * sig_pt / np.sqrt(m.sum()):  # a transit should have been seen here
                ok = False
                break
        if ok:
            allowed.append(P)
    return allowed


def run_star(args):
    tic, kind, known, periodic, star = args
    import lcio
    import search
    from wotan import flatten
    try:
        lc = lcio.load(tic, kind)
        secs = sorted({int(s) for s in np.unique(lc["sector"])})
        years = sorted({tess_year(s) for s in secs})
        if len(years) < 2:
            return {"tic": tic, "status": "single_year"}
        t, f, e = lc["time"], lc["flux"], lc["flux_err"]
        o = np.argsort(t)
        t, f, e, s = t[o], f[o], e[o], lc["sector"][o]
        m = search.known_mask(t, known + periodic, 1.5)
        t, f, e, s = t[~m], f[~m], e[~m], s[~m]
        fl = flatten(t, f, method="biweight", window_length=3 * 15 / 24, break_tolerance=0.5)
        ok = np.isfinite(fl)
        t, fl, e, s = t[ok], fl[ok], e[ok], s[ok]
        mad = 1.4826 * np.median(np.abs(fl - 1))
        ok = fl < 1 + 3 * mad
        t, fl, e, s = t[ok], fl[ok], e[ok], s[ok]
        tb, fb, eb = search.bin_lc(t, fl, e, 30 / 1440)
        gi = np.where(np.diff(tb) > 0.5)[0]
        edges = list(tb[gi]) + list(tb[gi + 1]) + [tb[0], tb[-1]]
        dumps = [x for mm in lc["meta"].values() for x in mm.get("dumps", [])]
        evs = search_singles(tb, fb, eb, edges, dumps)
        sb = np.interp(tb, t, s.astype(float)).round().astype(int)
        for ev in evs:
            ev["sector"] = int(sb[np.argmin(np.abs(tb - ev["tc"]))])
            ev["year"] = tess_year(ev["sector"])
        acc = [ev for ev in evs if ev["accepted"]]
        res = {"tic": tic, "status": "ok", "years": years, "sectors": secs, "events": evs, "n_accepted": len(acc)}
        if len(acc) == 2 and acc[0]["year"] != acc[1]["year"]:
            a, b = sorted(acc, key=lambda x: x["tc"])
            consistent = abs(a["depth"] - b["depth"]) < 0.5 * max(a["depth"], b["depth"]) and \
                0.5 < a["dur_d"] / b["dur_d"] < 2
            res["duo"] = {"t1": a["tc"], "t2": b["tc"], "depth": 0.5 * (a["depth"] + b["depth"]),
                          "dur_d": 0.5 * (a["dur_d"] + b["dur_d"]), "consistent": bool(consistent),
                          "allowed_periods": allowed_periods(a, b, tb, fb) if consistent else []}
        return res
    except Exception as ex:
        return {"tic": tic, "status": "error", "error": repr(ex)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import lcio
    import stellar
    from known_db import KnownDB
    log = get_logger("huntC")
    db = KnownDB.load(run_checks=False)
    outdir = os.path.join(STATE_DIR, "C")
    os.makedirs(outdir, exist_ok=True)
    jobs = []
    for hunt, kind in (("A", "spoc"), ("B", "ffi")):
        for p in glob.glob(os.path.join(STATE_DIR, hunt, "*.json")):
            r = json.load(open(p))
            tic = r["tic"]
            if r.get("status") != "ok" or os.path.exists(os.path.join(outdir, f"{tic}.json")):
                continue
            secs = r.get("sectors", [])
            if len({tess_year(s) for s in secs}) < 2:
                continue
            known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(tic)]
            periodic = [{"period": s.get("period_refined", s["period"]), "t0": s.get("t0_refined", s["t0"]),
                         "dur_h": s["duration_d"] * 24} for s in r["signals"] if s.get("accepted")]
            jobs.append((tic, kind, known, periodic, None))
    if a.limit:
        jobs = jobs[:a.limit]
    log.info(f"Hunt C: {len(jobs)} multi-year stars to scan")
    rl = RateLogger(log, len(jobs), "hunt C", every=50)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_star, j) for j in jobs]
        for fu in as_completed(futs):
            r = fu.result()
            json.dump(r, open(os.path.join(outdir, f"{r['tic']}.json"), "w"), default=float)
            if r.get("n_accepted"):
                log.info(f"TIC {r['tic']}: {r['n_accepted']} single event(s)" + (f", DUO allowed P: {len(r['duo']['allowed_periods'])}" if r.get("duo") else ""))
            rl.tick()


if __name__ == "__main__":
    main()
