"""Deep check of one candidate (default TIC 306990399, P = 13.375321 d).

python deepcheck.py <step> [...]   steps: mask, research, detrend, ffi, persector, inject
Each step writes results/deepcheck_<tic>/<step>.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import lcio
import search
import stellar
from common import RESULTS, get_logger
from known_db import KnownDB
from vet import box_depth, phase

log = get_logger("deepcheck")
TIC = 306990399
P, T0, DUR, DEPTH = 13.375321, 3102.80764, 3.0 / 24, 1480e-6
P_ALT = 4.705
TOI1 = dict(period=8.704186, t0=2459368.41981 - 2457000, dur_h=2.726, per_err=9.21e-05, t0_err=0.0065665)
OUT = os.path.join(RESULTS, f"deepcheck_{TIC}")
os.makedirs(OUT, exist_ok=True)


def save(name, obj):
    json.dump(obj, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1, default=float)
    print(json.dumps(obj, indent=1, default=float)[:4000])


def old_mask(t, known):
    """The mask used in the original search: +-0.75 x duration around the TOI-table ephemeris, no error growth."""
    m = np.zeros(len(t), bool)
    for k in known:
        Pk, tk, d = k["period"], k["t0"], (k["dur_h"] or 4) / 24
        if np.isfinite(Pk) and Pk > 0 and np.isfinite(tk):
            m |= np.abs((t - tk + 0.5 * Pk) % Pk - 0.5 * Pk) < 0.75 * d
    return m


def detrend(t, f, e, win, mask=None):
    from wotan import flatten
    fl = flatten(t, f, method="biweight", window_length=win, break_tolerance=0.5, edge_cutoff=0.0)
    ok = np.isfinite(fl)
    t, fl, e = t[ok], fl[ok], e[ok]
    mad = 1.4826 * np.median(np.abs(fl - np.median(fl)))
    ok = (fl < 1 + 3 * mad) & (fl > 1 - 20 * mad)
    return t[ok], fl[ok], e[ok]


def load(mask_kind="new", win=None):
    db = KnownDB.load(run_checks=False)
    star = stellar.star_dict(stellar.get([TIC]).loc[TIC])
    lc = lcio.load(TIC, "spoc")
    known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(TIC)]
    o = np.argsort(lc["time"])
    t, f, e, s = lc["time"][o], lc["flux"][o], lc["flux_err"][o], lc["sector"][o]
    m = old_mask(t, [dict(k, period=8.7042937, t0=2459377.128539 - 2457000) if abs(k["period"] - 8.704) < 0.01 else k
                     for k in known]) if mask_kind == "old" else search.known_mask(t, known)
    t, f, e, s = t[~m], f[~m], e[~m], s[~m]
    if win is None:
        win = float(np.clip(3 * search.t14_max(100, star["R"], star["M"]), 0.5, 3.0))
    from wotan import flatten
    fl = flatten(t, f, method="biweight", window_length=win, break_tolerance=0.5, edge_cutoff=0.0)
    ok = np.isfinite(fl)
    t, fl, e, s = t[ok], fl[ok], e[ok], s[ok]
    mad = 1.4826 * np.median(np.abs(fl - np.median(fl)))
    ok = (fl < 1 + 3 * mad) & (fl > 1 - 20 * mad)
    return dict(t=t[ok], f=fl[ok], e=e[ok], s=s[ok], star=star, n_masked=int(m.sum()), win=win, known=known)


def bls_spectrum(t, f, e, star, pmin=0.5, pmax=None):
    from astropy.timeseries import BoxLeastSquares
    from transitleastsquares import period_grid
    from transitleastsquares.stats import spectra
    tb, fb, eb = search.bin_lc(t, f, e, 20 / 1440)
    span = tb.max() - tb.min()
    per = np.sort(period_grid(star["R"], star["M"], span, pmin, pmax or span / 2, oversampling_factor=2))
    durs = np.array([0.03, 0.05, 0.08, 0.12, 0.18, 0.25])
    res = BoxLeastSquares(tb, fb, eb).power(per, durs, objective="likelihood")
    w = 1 / eb**2
    chi2_0 = np.sum(w * (fb - np.sum(w * fb) / w.sum()) ** 2)
    chi2 = np.maximum(chi2_0 - 2 * np.where(np.asarray(res.depth) > 0, res.power, 0), 1e-9)
    _, _, pw, _, sde = spectra(chi2, 2)
    return per, pw, sde, tb, fb, eb


def sde_at(per, pw, Pq, frac=0.003):
    m = np.abs(per / Pq - 1) < frac
    return float(pw[m].max()) if m.any() else float("nan")


def tls_window(t, f, e, star, Pq):
    from transitleastsquares import transitleastsquares
    tb, fb, eb = search.bin_lc(t, f, e, 20 / 1440)
    r = transitleastsquares(tb, fb, eb, verbose=False).power(
        period_min=Pq * 0.98, period_max=Pq * 1.02, R_star=star["R"], M_star=star["M"], R_star_min=star["R"] * 0.7,
        R_star_max=star["R"] * 1.3, M_star_min=star["M"] * 0.7, M_star_max=star["M"] * 1.3, oversampling_factor=5,
        use_threads=1, show_progress_bar=False)
    return {"tls_period": float(r.period), "tls_snr": float(r.snr), "tls_sde_window": float(r.SDE),
            "tls_depth_ppm": float((1 - r.depth) * 1e6), "tls_n_transits": int(r.distinct_transit_count)}


# --------------------------------------------------------------------------------------------- steps
def step_mask():
    out = {"lafarga_ephemeris": TOI1, "mask_rule_new": "2 x duration + 3 sigma propagated ephemeris error (cap 0.5 d)",
           "mask_rule_old": "+-0.75 x duration around TOI-table ephemeris (no error growth)"}
    for kind in ("old", "new"):
        d = load(kind)
        per, pw, sde, *_ = bls_spectrum(d["t"], d["f"], d["e"], d["star"], 0.5, 40)
        # residual 8.70-d transit depth measured from the UNMASKED-at-.01 data around the predicted times
        ph = phase(d["t"], TOI1["t0"], TOI1["period"])
        near = np.abs(ph) < 2.726 / 24 * 0.6
        out[kind] = {"points_masked": d["n_masked"], "bls_sde_at_8.704d": sde_at(per, pw, 8.704186),
                     "bls_sde_at_17.408d": sde_at(per, pw, 17.408372), "bls_sde_at_4.352d": sde_at(per, pw, 4.352093),
                     "top_peak_period": float(per[np.argmax(pw)]), "top_peak_sde": float(pw.max()),
                     "points_left_inside_TOI5034.01_transits": int(near.sum()),
                     "mean_flux_of_those_ppm": float((1 - d["f"][near].mean()) * 1e6) if near.any() else None}
    save("1_mask", out)


def step_research():
    d = load("new")
    per, pw, sde, tb, fb, eb = bls_spectrum(d["t"], d["f"], d["e"], d["star"])
    out = {"span_d": float(tb.max() - tb.min()), "n_periods": int(len(per)),
           "top5_peaks": [(float(per[i]), float(pw[i])) for i in np.argsort(pw)[::-1][:400:80]]}
    for name, Pq in (("13.375d", P), ("4.705d", P_ALT)):
        r = {"bls_sde_TLS_normalised": sde_at(per, pw, Pq)}
        r.update(tls_window(d["t"], d["f"], d["e"], d["star"], Pq))
        if name == "13.375d":
            bd, be, _ = box_depth(d["t"], d["f"], d["e"], T0, P, DUR)
            r.update(box_depth_ppm=bd * 1e6, box_err_ppm=be * 1e6, box_snr=bd / be)
        out[name] = r
    out["kill_if_snr_lt_7"] = out["13.375d"]["box_snr"] < 7
    save("2_research", out)


def step_detrend():
    import celerite2
    from celerite2 import terms
    from scipy.optimize import minimize
    out = {}
    for win in (0.5, 1.0):
        d = load("new", win=win)
        bd, be, _ = box_depth(d["t"], d["f"], d["e"], T0, P, DUR)
        out[f"biweight_{win}d"] = {"depth_ppm": bd * 1e6, "err_ppm": be * 1e6, "snr": bd / be}
    # GP with a rotation kernel (Prot = 10.47 d), fitted per sector with the candidate transits masked
    db = KnownDB.load(run_checks=False)
    lc = lcio.load(TIC, "spoc")
    known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(TIC)]
    o = np.argsort(lc["time"])
    t, f, e, s = lc["time"][o], lc["flux"][o], lc["flux_err"][o], lc["sector"][o]
    m = search.known_mask(t, known)
    t, f, e, s = t[~m], f[~m], e[~m], s[~m]
    T, F, E = [], [], []
    for sec in np.unique(s):
        k = s == sec
        tt, ff, ee = t[k], f[k], e[k]
        tb, fb, eb = search.bin_lc(tt, ff, ee, 10 / 1440)
        intr = np.abs(phase(tb, T0, P)) < 1.0 * DUR

        def nll(p):
            sig, rho_, tau, s2 = np.exp(p)
            gp = celerite2.GaussianProcess(terms.RotationTerm(sigma=sig, period=10.47, Q0=1.0, dQ=1.0, f=0.5)
                                           + terms.SHOTerm(sigma=s2, rho=rho_, tau=tau), mean=1.0)
            try:
                gp.compute(tb[~intr], diag=eb[~intr] ** 2 + 1e-8)
                return -gp.log_likelihood(fb[~intr])
            except Exception:
                return 1e25
        p0 = np.log([np.std(fb), 1.0, 1.0, np.std(fb) / 2])
        sol = minimize(nll, p0, method="Nelder-Mead", options={"maxiter": 400})
        sig, rho_, tau, s2 = np.exp(sol.x)
        gp = celerite2.GaussianProcess(terms.RotationTerm(sigma=sig, period=10.47, Q0=1.0, dQ=1.0, f=0.5)
                                       + terms.SHOTerm(sigma=s2, rho=rho_, tau=tau), mean=1.0)
        gp.compute(tb[~intr], diag=eb[~intr] ** 2 + 1e-8)
        mu = gp.predict(fb[~intr], t=tt, return_var=False)
        T.append(tt), F.append(ff / mu), E.append(ee)
    t, f, e = np.concatenate(T), np.concatenate(F), np.concatenate(E)
    bd, be, _ = box_depth(t, f, e, T0, P, DUR)
    out["gp_rotation_10.47d"] = {"depth_ppm": bd * 1e6, "err_ppm": be * 1e6, "snr": bd / be}
    deps = np.array([v["depth_ppm"] for v in out.values()])
    errs = np.array([v["err_ppm"] for v in out.values()])
    w = 1 / errs**2
    mean = np.sum(w * deps) / w.sum()
    out["consistent_within_2sigma"] = bool(np.all(np.abs(deps - mean) < 2 * errs))
    out["all_snr_ge_7"] = bool(np.all(np.array([v["snr"] for k, v in out.items() if isinstance(v, dict)]) >= 7))
    save("3_detrend", out)


def step_persector():
    d = load("new")
    rows = []
    for sec in np.unique(d["s"]):
        k = d["s"] == sec
        bd, be, nin = box_depth(d["t"], d["f"], d["e"], T0, P, DUR, sel=k)
        ntr = len({int(np.round((x - T0) / P)) for x in d["t"][k & (np.abs(phase(d["t"], T0, P)) < 0.4 * DUR)]})
        rows.append({"sector": int(sec), "n_transits": ntr, "depth_ppm": bd * 1e6, "err_ppm": be * 1e6})
    good = [r for r in rows if np.isfinite(r["depth_ppm"])]
    w = np.array([1 / r["err_ppm"] ** 2 for r in good])
    dd = np.array([r["depth_ppm"] for r in good])
    mean = float(np.sum(w * dd) / w.sum())
    for r in good:
        r["dev_sigma"] = (r["depth_ppm"] - mean) / r["err_ppm"]
    chi2 = float(sum(r["dev_sigma"] ** 2 for r in good))
    save("5_persector", {"weighted_mean_ppm": mean, "sectors": rows, "chi2": chi2, "dof": len(good) - 1,
                         "all_within_2sigma": bool(all(abs(r["dev_sigma"]) < 2 for r in good))})


def _inject_one(args):
    i, ph0 = args
    import os as _o
    _o.environ["NUMBA_NUM_THREADS"] = "1"
    d = load("new")
    t, f, e, star = d["t"], d["f"], d["e"], d["star"]
    # remove the real candidate transits first, then inject at a new phase
    keep = np.abs(phase(t, T0, P)) > 1.5 * DUR
    t, f, e = t[keep], f[keep].copy(), e[keep]
    tinj = T0 + ph0 * P
    f[np.abs(phase(t, tinj, P)) < DUR / 2] -= DEPTH
    per, pw, sde, tb, fb, eb = bls_spectrum(t, f, e, star)
    ib = int(np.argmax(pw))
    Pb = float(per[ib])
    r = tls_window(t, f, e, star, Pb)
    hit = abs(Pb / P - 1) < 0.01
    ok = hit and pw[ib] >= 9 and r["tls_n_transits"] >= 3
    n_obs = len({int(np.round((x - tinj) / P)) for x in t[np.abs(phase(t, tinj, P)) < 0.4 * DUR]})
    return {"i": i, "phase": ph0, "t_inj": tinj, "n_transits_in_data": n_obs, "bls_top_period": Pb, "bls_top_sde": float(pw[ib]),
            "sde_at_P": sde_at(per, pw, P), "tls_snr": r["tls_snr"], "recovered": bool(ok)}


def step_inject(n=20, workers=5):
    rng = np.random.default_rng(42)
    phases = rng.uniform(0.15, 0.85, n)  # keep away from the real transit (phase 0)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_inject_one, enumerate(phases)))
    rec = sum(r["recovered"] for r in res)
    save("6_inject", {"n": n, "recovered": rec, "rate": rec / n, "injections": res,
                      "criterion": "BLS top peak within 1% of 13.375 d, TLS-normalised SDE >= 9, >= 3 transits"})


if __name__ == "__main__":
    {"mask": step_mask, "research": step_research, "detrend": step_detrend, "persector": step_persector,
     "inject": step_inject}[sys.argv[1]]()
