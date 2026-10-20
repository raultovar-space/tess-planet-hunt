"""Per-star search: mask known transits -> wotan biweight -> BLS pre-screen -> iterative TLS.

search_star(tic, kind, star, known, cfg) -> dict (written as the per-star checkpoint).
"""
import time

import numpy as np
from astropy.timeseries import BoxLeastSquares
from transitleastsquares import period_grid, transitleastsquares
from transitleastsquares.stats import spectra
from wotan import flatten

from stellar import ld_quadratic

G = 6.674e-11
RSUN, MSUN = 6.957e8, 1.989e30


def t14_max(P, R, M):
    """Central-transit duration [d] for a circular orbit."""
    a = (G * M * MSUN * (P * 86400) ** 2 / (4 * np.pi**2)) ** (1 / 3)
    return P / np.pi * np.arcsin(min(1.0, R * RSUN / a))


def known_mask(t, known, factor=None):
    """True for points inside any known transit.
    Window half-width = 1 x duration (i.e. a 2 x duration window) + 3 sigma of the ephemeris uncertainty
    propagated to each epoch (sigma_tc^2 = t0_err^2 + (n * per_err)^2), capped at 0.5 d.
    Missing errors default to t0_err = 0.005 d and per_err = 2e-5 * P (conservative). `factor` is ignored
    (kept for backwards compatibility)."""
    m = np.zeros(len(t), bool)
    for k in known:
        P, t0 = k.get("period"), k.get("t0")
        d = k.get("dur_h")
        d = d / 24 if d is not None and np.isfinite(d) and d > 0 else 4 / 24
        if t0 is None or not np.isfinite(t0):
            continue
        e0 = k.get("t0_err")
        e0 = e0 if e0 is not None and np.isfinite(e0) and e0 > 0 else 0.005
        if P is None or not np.isfinite(P) or P <= 0:
            m |= np.abs(t - t0) < d + 3 * e0
            continue
        eP = k.get("per_err")
        eP = eP if eP is not None and np.isfinite(eP) and eP > 0 else 2e-5 * P
        n = np.round((t - t0) / P)
        sig = np.sqrt(e0**2 + (n * eP) ** 2)
        half = np.minimum(d + 3 * sig, 0.5)
        m |= np.abs(t - (t0 + n * P)) < half
    return m


def bin_lc(t, f, e, width):
    """Bin to `width` days within contiguous segments (no bins across gaps)."""
    if width <= 0 or len(t) < 2 or np.median(np.diff(t)) >= 0.8 * width:
        return t, f, e
    idx = np.floor((t - t[0]) / width).astype(np.int64)
    uniq, inv, cnt = np.unique(idx, return_inverse=True, return_counts=True)
    tb = np.bincount(inv, t) / cnt
    fb = np.bincount(inv, f) / cnt
    w = 1 / e**2
    eb = 1 / np.sqrt(np.bincount(inv, w))
    return tb, fb, eb


def prepare(lc, known, star, cfg):
    t, f, e, s = lc["time"], lc["flux"], lc["flux_err"], lc["sector"]
    o = np.argsort(t)
    t, f, e, s = t[o], f[o], e[o], s[o]
    km = known_mask(t, known, cfg["mask_factor"])
    t, f, e, s = t[~km], f[~km], e[~km], s[~km]
    # detrending window: 3x the longest trial duration (clipped to a sane range)
    pmax_eff = min(cfg["pmax_cap"], max(cfg["pmin"] * 2, 0.5 * (t.max() - t.min()) if len(t) else 1))
    win = float(np.clip(3 * t14_max(pmax_eff, star["R"], star["M"]), cfg["win_min"], cfg["win_max"]))
    fl = flatten(t, f, method="biweight", window_length=win, break_tolerance=0.5, edge_cutoff=0.0)
    ok = np.isfinite(fl)
    t, fl, e, s = t[ok], fl[ok], e[ok], s[ok]
    # clip upward outliers (flares) and extreme low points (>10 sigma, single cadence glitches)
    mad = 1.4826 * np.median(np.abs(fl - np.median(fl)))
    ok = (fl < 1 + 3 * mad) & (fl > 1 - 20 * mad)
    t, fl, e, s = t[ok], fl[ok], e[ok], s[ok]
    tb, fb, eb = bin_lc(t, fl, e, cfg["bin_d"])
    return {"t": t, "f": fl, "e": e, "s": s, "tb": tb, "fb": fb, "eb": eb, "window_d": win, "n_known_masked": int(km.sum())}


def bls_sde(tb, fb, eb, periods, star, oversample=2):
    """BLS (likelihood objective) turned into chi2 and passed through TLS's own spectrum
    detrending, so the SDE is on the same scale as the TLS SDE."""
    durs = np.array([0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35])
    durs = durs[durs < 0.5 * periods.min()] if (durs < 0.5 * periods.min()).any() else durs[:1]
    bls = BoxLeastSquares(tb, fb, eb)
    res = bls.power(periods, durs, objective="likelihood")
    w = 1 / eb**2
    chi2_0 = np.sum(w * (fb - np.sum(w * fb) / np.sum(w)) ** 2)
    power = np.where(np.asarray(res.depth) > 0, np.asarray(res.power), 0.0)
    chi2 = np.maximum(chi2_0 - 2 * power, 1e-9)
    _, _, pw, _, sde = spectra(chi2, int(oversample))
    i = int(np.argmax(pw))
    return float(sde), float(res.period[i]), float(res.transit_time[i]), float(res.duration[i]), float(res.depth[i])


def refine(t, f, e, P, t0, dur, span):
    """Fine BLS scan around P (and over duration) so the ephemeris and width stay accurate across
    multi-year baselines. TLS durations are unreliable on heavily gapped data, so the BLS width is used."""
    durs = np.array([0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10]) / 24
    durs = durs[durs < 0.3 * P] if (durs < 0.3 * P).any() else durs[:1]
    dP = 3 * max(dur, durs.max()) * P / max(span, P)
    grid = np.linspace(P - dP, P + dP, 3001)
    res = BoxLeastSquares(t, f, e).power(grid, durs, objective="likelihood")
    i = int(np.argmax(np.where(np.asarray(res.depth) > 0, res.power, 0)))
    return float(res.period[i]), float(res.transit_time[i]), float(res.duration[i])


def search_star(tic, lc, known, star, cfg):
    t_start = time.time()
    out = {"tic": int(tic), "status": "ok", "signals": [], "iterations": []}
    if len(lc["time"]) < cfg["min_points"]:
        out["status"] = "too_few_points"
        return out
    d = prepare(lc, known, star, cfg)
    t, f, e = d["tb"], d["fb"], d["eb"]
    span = t.max() - t.min()
    out.update(window_d=d["window_d"], n_known_masked=d["n_known_masked"], n_points=int(len(t)),
               baseline_d=float(span), sectors=sorted({int(x) for x in np.unique(d["s"])}))
    pmax = min(cfg["pmax"] if cfg["pmax"] else span / 2, span / 2)
    if pmax <= cfg["pmin"] * 1.5:
        out["status"] = "baseline_too_short"
        return out
    u = ld_quadratic(star["Teff"])
    mask = np.zeros(len(t), bool)
    R = float(np.clip(star["R"], 0.1, 5))
    M = float(np.clip(star["M"], 0.08, 3))
    periods = period_grid(R, M, span, cfg["pmin"], pmax, oversampling_factor=cfg["oversample"])
    periods = np.sort(periods)
    out["n_periods"] = int(len(periods))
    for it in range(cfg["max_signals"]):
        tt, ff, ee = t[~mask], f[~mask], e[~mask]
        if len(tt) < 0.5 * len(t) or len(tt) < 200:
            out["iterations"].append({"iter": it, "stop": f"masking left {len(tt)}/{len(t)} points"})
            break
        try:
            _iterate = True
            sde_b, P_b, t0_b, dur_b, dep_b = bls_sde(tt, ff, ee, periods, star, cfg["oversample"])
            rec = {"iter": it, "bls_sde": sde_b, "bls_period": P_b}
            if sde_b < cfg["bls_sde_min"]:
                rec["stop"] = "BLS SDE below pre-screen"
                out["iterations"].append(rec)
                break
            model = transitleastsquares(tt, ff, ee, verbose=False)
            full = span <= cfg["full_tls_max_baseline"]
            # long baselines: full-grid BLS (TLS-normalised SDE) + TLS in a +-2% window around the BLS peak
            p_lo, p_hi = (cfg["pmin"], pmax) if full else (max(cfg["pmin"], P_b * 0.98), min(pmax, P_b * 1.02))
            r = model.power(period_min=p_lo, period_max=p_hi, R_star=R, R_star_min=R * 0.7, R_star_max=R * 1.3,
                            M_star=M, M_star_min=M * 0.7, M_star_max=M * 1.3, u=list(u),
                            oversampling_factor=cfg["oversample"] if full else 5, duration_grid_step=cfg["dur_step"],
                            use_threads=cfg["threads"], show_progress_bar=False, transit_depth_min=cfg["depth_min"])
            rec["mode"] = "full_tls" if full else "bls_grid+tls_window"
            sde = (float(r.SDE) if np.isfinite(r.SDE) else 0.0) if full else sde_b
            ntr = int(r.distinct_transit_count) if np.isfinite(r.distinct_transit_count) else 0
            rec.update(tls_sde=sde, tls_period=float(r.period), n_transits=ntr)
            out["iterations"].append(rec)
            if sde < cfg["sde_min"] or not np.isfinite(r.period):
                rec["stop"] = "TLS SDE below threshold"
                break
            sig = {"period": float(r.period), "period_err": float(r.period_uncertainty), "t0": float(r.T0),
                   "duration_d": float(r.duration), "depth": float(1 - r.depth), "sde": sde, "snr": float(r.snr),
                   "n_transits": ntr, "odd_even_mismatch_sigma": float(r.odd_even_mismatch),
                   "rp_rs": float(r.rp_rs), "bls_sde": sde_b, "iter": it, "mode": rec["mode"],
                   "tls_sde_window": float(r.SDE) if np.isfinite(r.SDE) else None,
                   "transit_times": [float(x) for x in r.transit_times],
                   "per_transit_depth": [float(1 - x) if np.isfinite(x) else None for x in r.transit_depths],
                   "per_transit_count": [int(x) for x in r.per_transit_count],
                   "accepted": bool(ntr >= cfg["min_transits"])}
            Pr, t0r, dr = refine(tt, ff, ee, sig["period"], sig["t0"], sig["duration_d"], span)
            sig.update(period_refined=Pr, t0_refined=t0r, duration_tls_d=sig["duration_d"], duration_d=dr)
            out["signals"].append(sig)
            # mask this signal (2x duration, refined ephemeris) and search again
            mask |= np.abs((t - t0r + 0.5 * Pr) % Pr - 0.5 * Pr) < sig["duration_d"]
        except Exception as ex:  # keep the signals already found; record why the iteration stopped
            out["iterations"].append({"iter": it, "stop": f"error: {ex!r}"[:200]})
            break
    out["seconds"] = time.time() - t_start
    return out


CFG_A = dict(pmin=0.5, pmax=None, pmax_cap=100.0, win_min=0.5, win_max=3.0, bin_d=20 / 1440, mask_factor=1.5,
             oversample=2, dur_step=1.1, threads=1, sde_min=9.0, bls_sde_min=7.0, min_transits=3, max_signals=3,
             depth_min=50e-6, min_points=1000, full_tls_max_baseline=400.0)
CFG_B = dict(CFG_A, pmin=0.3, pmax=30.0, pmax_cap=30.0, max_signals=2, bin_d=10 / 1440, min_points=500)
