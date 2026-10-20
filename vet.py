"""Vetting chain (run in order; the first failure is recorded as the kill reason, later steps still
run where cheap so every candidate has a full report).

vet_signal(tic, hunt, sig, lc, star, db, known) -> dict
"""
import numpy as np
from astropy.timeseries import LombScargle
from scipy.optimize import least_squares

import search
from common import get_logger
from stellar import ld_quadratic

log = get_logger("vet")
RHO_SUN = 1.408  # g/cc
RJ_RE = 11.209
RE_RS = 109.076
STEP_NAMES = ["1_known", "1b_snr", "2_systematics", "3_oddeven_secondary", "4_density", "5_radius", "6_centroid", "7_gaia",
              "8_starspot", "9_per_transit"]


def phase(t, t0, P):
    return (t - t0 + 0.5 * P) % P - 0.5 * P


def box_depth(t, f, e, t0, P, dur, sel=None, center=0.0):
    """Depth of a box at phase `center` (days) vs local out-of-transit level; returns (depth, err, n_in)."""
    ph = phase(t - center, t0, P)
    m_in = np.abs(ph) < 0.4 * dur
    m_out = (np.abs(ph) > 0.75 * dur) & (np.abs(ph) < 2.5 * dur)
    if sel is not None:
        m_in &= sel
        m_out &= sel
    if m_in.sum() < 3 or m_out.sum() < 3:
        return np.nan, np.nan, int(m_in.sum())
    w_in, w_out = 1 / e[m_in] ** 2, 1 / e[m_out] ** 2
    fin, fout = np.sum(w_in * f[m_in]) / w_in.sum(), np.sum(w_out * f[m_out]) / w_out.sum()
    # empirical scatter (captures red noise better than formal errors)
    s_in = np.std(f[m_in]) / np.sqrt(m_in.sum()) if m_in.sum() > 5 else np.sqrt(1 / w_in.sum())
    s_out = np.std(f[m_out]) / np.sqrt(m_out.sum())
    return float(fout - fin), float(np.hypot(max(s_in, np.sqrt(1 / w_in.sum())), s_out)), int(m_in.sum())


# ------------------------------------------------------------------ step 2
def systematics(P, t0, dur, t, meta):
    bad = []
    for base in (1.0, 13.7, 27.4):
        for k in range(1, 6):
            for p in (base * k, base / k):
                if abs(P - p) / p < 0.02:
                    bad.append(f"{P:.3f} d within 2% of {p:.2f} d")
    edges, dumps = [], []
    for sec, m in meta.items():
        if "tmin" in m:
            edges += [m["tmin"], m["tmax"]]
            dumps += m.get("dumps", [])
    ts = np.sort(t)
    gaps = np.where(np.diff(ts) > 0.5)[0]
    edges += list(ts[gaps]) + list(ts[gaps + 1])
    edges, dumps = np.array(edges), np.array(dumps)
    n = int(np.floor((t.min() - t0) / P)), int(np.ceil((t.max() - t0) / P))
    obs, flagged = 0, 0
    for k in range(n[0], n[1] + 1):
        tc = t0 + k * P
        if not (np.abs(t - tc) < 0.5 * dur).any():
            continue
        obs += 1
        near_edge = len(edges) and np.min(np.abs(edges - tc)) < 0.5
        near_dump = len(dumps) and np.min(np.abs(dumps - tc)) < dur
        flagged += bool(near_edge or near_dump)
    all_edge = obs > 0 and flagged == obs
    ok = not bad and not all_edge
    bad = list(dict.fromkeys(bad))
    ok = not bad and not all_edge
    return ok, {"alias_of_systematic": bad, "n_observed_transits": obs, "n_at_edge_or_dump": flagged,
                "reason": "; ".join(bad) or ("all transits at sector edges / momentum dumps" if all_edge else "")}


# ------------------------------------------------------------------ step 3
def odd_even_secondary(t, f, e, P, t0, dur):
    ep = np.round((t - t0) / P).astype(int)
    do, eo, _ = box_depth(t, f, e, t0, P, dur, sel=(ep % 2 == 1))
    de, ee, _ = box_depth(t, f, e, t0, P, dur, sel=(ep % 2 == 0))
    oe = abs(do - de) / np.hypot(eo, ee) if np.isfinite(do) and np.isfinite(de) else np.nan
    ds, es, _ = box_depth(t, f, e, t0, P, dur, center=0.5 * P)
    sec_snr = ds / es if np.isfinite(ds) and es > 0 else np.nan
    ok = not (np.isfinite(oe) and oe >= 3) and not (np.isfinite(sec_snr) and sec_snr >= 3)
    reason = []
    if np.isfinite(oe) and oe >= 3:
        reason.append(f"odd/even differ {oe:.1f} sigma")
    if np.isfinite(sec_snr) and sec_snr >= 3:
        reason.append(f"secondary eclipse SNR {sec_snr:.1f}")
    return ok, {"odd_depth": do, "odd_err": eo, "even_depth": de, "even_err": ee, "odd_even_sigma": oe,
                "secondary_depth": ds, "secondary_err": es, "secondary_snr": sec_snr, "reason": "; ".join(reason)}


# ------------------------------------------------------------------ step 4/5
def _batman_model(params, t, P, u, exp_d):
    import batman
    tc, k, ars, b = params
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a = tc, P, k, ars
    p.inc = np.degrees(np.arccos(np.clip(b / ars, 0, 1)))
    p.ecc, p.w, p.u, p.limb_dark = 0.0, 90.0, list(u), "quadratic"
    ss = 7 if exp_d > 4 / 1440 else 1
    m = batman.TransitModel(p, t, supersample_factor=ss, exp_time=exp_d)
    return m.light_curve(p)


def fit_transit(t, f, e, P, t0, dur, depth, star):
    """Two fits: free a/R* (for the density test) and with a stellar-density prior (adopted)."""
    ph = phase(t, t0, P)
    m = np.abs(ph) < 3 * dur
    tt, ff, ee = ph[m], f[m], e[m]
    exp_d = float(np.median(np.diff(np.sort(t)))) if len(t) > 1 else 2 / 1440
    u = ld_quadratic(star["Teff"])
    a_prior = (6.674e-11 * star["M"] * 1.989e30 * (P * 86400) ** 2 / (4 * np.pi**2)) ** (1 / 3) / (star["R"] * 6.957e8)
    ea_prior = a_prior * np.hypot(star["eM"] / star["M"] / 3, star["eR"] / star["R"])
    k0 = np.sqrt(max(depth, 1e-5))
    x0 = [0.0, min(k0, 0.9), max(a_prior, 1.5), 0.3]
    lo, hi = [-dur / 2, 0.003, 1.1, 0.0], [dur / 2, 1.0, 500, 1.5]
    out = {}
    for label, prior in (("free", False), ("prior", True)):
        def resid(p):
            r = (ff - _batman_model(p, tt, P, u, exp_d)) / ee
            return np.append(r, (p[2] - a_prior) / ea_prior) if prior else r
        try:
            res = least_squares(resid, x0, bounds=(lo, hi), x_scale=[dur / 10, 0.01, 1, 0.1])
            J = res.jac[: len(ff)] if prior else res.jac
            chi2r = max(np.sum(res.fun[: len(ff)] ** 2) / max(len(ff) - 4, 1), 1)
            cov = np.linalg.pinv(res.jac.T @ res.jac) * chi2r
            err = np.sqrt(np.clip(np.diag(cov), 0, None))
            out[label] = {"dt": res.x[0], "k": res.x[1], "a_rs": res.x[2], "b": res.x[3],
                          "k_err": err[1], "a_rs_err": err[2], "b_err": err[3], "chi2r": chi2r}
        except Exception as ex:
            out[label] = {"error": str(ex)[:200]}
    out["a_rs_prior"], out["a_rs_prior_err"] = a_prior, ea_prior
    return out


def density_test(fit, P, star):
    fr = fit.get("free", {})
    if "a_rs" not in fr:
        return True, {"reason": "free fit failed; test skipped", "inconclusive": True}
    rho = 3 * np.pi / (6.674e-8 * (P * 86400) ** 2) * fr["a_rs"] ** 3 / RHO_SUN
    erho = rho * 3 * fr["a_rs_err"] / fr["a_rs"] if fr["a_rs"] > 0 else np.inf
    diff = (rho - star["rho"]) / np.hypot(erho, star["erho"]) if np.isfinite(erho) else 0.0
    ok = abs(diff) < 3
    return ok, {"rho_transit_solar": rho, "rho_transit_err": erho, "rho_tic_solar": star["rho"],
                "rho_tic_err": star["erho"], "sigma": diff,
                "reason": "" if ok else f"transit rho* {rho:.2f}±{erho:.2f} vs TIC {star['rho']:.2f}±{star['erho']:.2f} ({diff:+.1f} sigma)"}


# ------------------------------------------------------------------ step 6
def centroid_test(tic, star, P, t0, dur, sectors, kind, max_sectors=3):
    """Difference-image centroid (out-of-transit minus in-transit) vs out-of-transit centroid."""
    import lightkurve as lk
    offs = []
    info = {"sectors_used": []}
    try:
        if kind == "spoc":
            sr = lk.search_targetpixelfile(f"TIC {tic}", author="SPOC", exptime=120)
        else:
            sr = lk.search_tesscut(f"{star['ra']} {star['dec']}")
    except Exception as ex:
        return True, {"inconclusive": True, "reason": f"TPF search failed: {ex}"}
    rows = [i for i in range(len(sr)) if int(str(sr.mission[i]).split()[-1]) in sectors][:max_sectors]
    for i in rows:
        try:
            tpf = sr[i].download(cutout_size=11) if kind != "spoc" else sr[i].download()
        except Exception as ex:
            info.setdefault("errors", []).append(str(ex)[:120])
            continue
        tt = tpf.time.value
        q = (tpf.quality == 0) & np.isfinite(tt)
        img = tpf.flux.value
        ph = phase(tt, t0, P)
        m_in = q & (np.abs(ph) < 0.35 * dur)
        m_out = q & (np.abs(ph) > 0.75 * dur) & (np.abs(ph) < 1.75 * dur)
        if m_in.sum() < 3 or m_out.sum() < 6:
            continue
        oot = np.nanmean(img[m_out], axis=0)
        intr = np.nanmean(img[m_in], axis=0)
        diff = oot - intr
        noise = np.hypot(np.nanstd(img[m_out], axis=0) / np.sqrt(m_out.sum()),
                         np.nanstd(img[m_out], axis=0) / np.sqrt(m_in.sum()))

        def cen(im):
            im = np.nan_to_num(im)
            r0, c0 = np.unravel_index(np.argmax(im), im.shape)
            r = slice(max(r0 - 1, 0), min(r0 + 2, im.shape[0]))  # clip at the stamp edge
            c = slice(max(c0 - 1, 0), min(c0 + 2, im.shape[1]))
            sub = np.clip(im[r, c], 0, None)
            yy, xx = np.mgrid[r, c]
            s = sub.sum()
            return (np.sum(xx * sub) / s, np.sum(yy * sub) / s) if s > 0 else (np.nan, np.nan)

        cx0, cy0 = cen(oot)
        cx, cy = cen(diff)
        rng = np.random.default_rng(1)
        mc = [cen(diff + rng.normal(0, np.nan_to_num(noise, nan=0))) for _ in range(100)]
        mc = np.array(mc)
        sig = float(np.nanstd(np.hypot(mc[:, 0] - cx, mc[:, 1] - cy))) + 1e-3
        dsnr = float(np.nanmax(diff / noise)) if np.isfinite(noise).any() else 0
        off = float(np.hypot(cx - cx0, cy - cy0))
        offs.append((off, sig, dsnr))
        info["sectors_used"].append({"sector": int(tpf.sector), "offset_px": off, "sigma_px": sig, "diff_snr": dsnr})
    if not offs:
        return True, dict(info, inconclusive=True, reason="no usable TPF/cutout with in-transit data")
    w = np.array([1 / s**2 for _, s, _ in offs])
    off = float(np.sum(w * np.array([o for o, _, _ in offs])) / w.sum())
    sig = float(1 / np.sqrt(w.sum()))
    best_snr = max(d for _, _, d in offs)
    info.update(offset_px=off, sigma_px=sig, offset_sigma=off / sig, max_diff_snr=best_snr)
    if best_snr < 3:
        return True, dict(info, inconclusive=True, reason=f"difference image too faint (SNR {best_snr:.1f})")
    ok = not (off > 1.0 or off / sig > 3)
    info["reason"] = "" if ok else f"centroid offset {off:.2f} px ({off / sig:.1f} sigma)"
    return ok, info


# ------------------------------------------------------------------ step 7
def gaia_check(star, depth, db):
    from astroquery.gaia import Gaia
    from common import retry
    if not np.isfinite(star["ra"]):
        return True, {"reason": "no coordinates", "flags": []}
    q = f"""SELECT source_id, phot_g_mean_mag AS g, ruwe, parallax,
            DISTANCE(POINT({star['ra']},{star['dec']}), POINT(ra,dec))*3600 AS sep
            FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({star['ra']},{star['dec']},{65 / 3600}))
            ORDER BY sep"""
    try:
        r = retry(lambda: Gaia.launch_job(q).get_results(), "Gaia cone", log=log).to_pandas()
    except Exception as ex:
        return True, {"reason": f"Gaia query failed: {ex}", "flags": ["gaia_unavailable"]}
    if star.get("gaia") and (r["source_id"] == star["gaia"]).any():
        tgt = r[r["source_id"] == star["gaia"]].iloc[0]
    else:
        tgt = r.iloc[0]
    flags, nb = [], []
    ruwe = float(tgt["ruwe"]) if np.isfinite(tgt["ruwe"]) else np.nan
    if np.isfinite(ruwe) and ruwe > 1.4:
        flags.append(f"RUWE {ruwe:.2f} > 1.4")
    for _, n in r.iterrows():
        if n["source_id"] == tgt["source_id"] or n["sep"] > 60 or not np.isfinite(n["g"]):
            continue
        dG = n["g"] - tgt["g"]
        fr = 10 ** (-0.4 * dG)
        need = depth * (1 + fr) / fr
        if need < 1.0:
            nb.append({"source_id": int(n["source_id"]), "sep": float(n["sep"]), "dG": float(dG), "required_depth": float(need)})
    if nb:
        flags.append(f"{len(nb)} neighbour(s) within 60\" bright enough to mimic the depth")
    ids = [int(tgt["source_id"])] + [x["source_id"] for x in nb]
    try:
        ebs = {k: v for k, v in db.gaia_eb(ids).items() if v}
    except Exception as ex:
        ebs = {}
        flags.append(f"Gaia EB lookup failed: {ex}")
    if ebs:
        flags.append("Gaia DR3 EB: " + ", ".join(f"{k} (P={v['period']:.3f} d)" for k, v in ebs.items() if v.get("period")))
    return True, {"ruwe": ruwe, "target_source_id": int(tgt["source_id"]), "neighbours_able": nb, "gaia_eb": ebs,
                  "flags": flags, "reason": "; ".join(flags)}


# ------------------------------------------------------------------ step 8
def starspot(lc, P):
    t, f = lc["time"], lc["flux"]
    ok = np.isfinite(f)
    t, f = t[ok], f[ok]
    if len(t) < 100:
        return True, {"reason": "too few points"}
    tb, fb, _ = search.bin_lc(np.sort(t), f[np.argsort(t)], np.ones(len(t)), 30 / 1440)
    ls = LombScargle(tb, fb)
    freq = np.linspace(1 / 15.0, 1 / 0.1, 20000)
    pw = ls.power(freq)
    i = int(np.argmax(pw))
    prot = 1 / freq[i]
    fap = float(ls.false_alarm_probability(pw[i], minimum_frequency=freq[0], maximum_frequency=freq[-1]))
    amp = float(np.sqrt(pw[i]) * np.std(fb) * 2)
    match = [k for k in (0.5, 1.0, 2.0) if abs(P - k * prot) / P < 0.02]
    ok = not (fap < 1e-3 and match)
    return ok, {"prot": prot, "fap": fap, "amplitude": amp, "power": float(pw[i]),
                "reason": "" if ok else f"P matches {match[0]}x rotation period {prot:.3f} d"}


# ------------------------------------------------------------------ step 9
def per_transit(t, f, e, P, t0, dur, depth):
    rows = []
    n = int(np.floor((t.min() - t0) / P)), int(np.ceil((t.max() - t0) / P))
    for k in range(n[0], n[1] + 1):
        tc = t0 + k * P
        sel = np.abs(t - tc) < 3 * dur
        if not sel.any():
            continue
        d, s, nin = box_depth(t, f, e, tc, 1e9, dur, sel=sel)
        cover = nin / max(1, 0.8 * dur / max(np.median(np.diff(t[sel])) if sel.sum() > 1 else dur, 1e-4))
        if not np.isfinite(d) or cover < 0.5:
            continue
        rows.append({"epoch": k, "tc": float(tc), "depth": d, "err": s, "snr": d / s if s > 0 else 0,
                     "consistent_with_zero_3sigma": bool(d < 3 * s),
                     "missing": bool(d < depth - 3 * s and d < 0.5 * depth)})
    if not rows:
        return False, {"transits": [], "reason": "no individual transit measurable"}
    snr2 = np.array([max(r["snr"], 0) ** 2 for r in rows])
    dom = float(snr2.max() / snr2.sum()) if snr2.sum() > 0 else 1.0
    missing = [r["epoch"] for r in rows if r["missing"]]
    czero = [r["epoch"] for r in rows if r["consistent_with_zero_3sigma"]]
    reason = []
    if missing:
        reason.append(f"transit(s) {missing} missing (depth >3 sigma below mean)")
    if len(rows) >= 3 and dom > 0.6:
        reason.append(f"one event carries {dom:.0%} of the SNR")
    if len(rows) < 3:
        reason.append(f"only {len(rows)} measurable transits")
    ok = not reason
    return ok, {"transits": rows, "n_measured": len(rows), "missing_epochs": missing,
                "consistent_with_zero_epochs": czero, "max_snr_fraction": dom, "reason": "; ".join(reason)}


# ------------------------------------------------------------------ driver
def planet_props(P, k, star):
    a_au = (star["M"] * (P / 365.25) ** 2) ** (1 / 3)
    rp = k * star["R"] * RE_RS
    teq = star["Teff"] * np.sqrt(star["R"] * 0.00465047 / (2 * a_au))
    s = star["R"] ** 2 * (star["Teff"] / 5772) ** 4 / a_au**2
    return {"rp_rearth": rp, "rp_rjup": rp / RJ_RE, "a_au": a_au, "teq_k": teq, "insolation_earth": s}


def vet_signal(tic, hunt, sig, lc, star, db, known, kind, cfg, do_centroid=True):
    P = sig.get("period_refined", sig["period"])
    t0 = sig.get("t0_refined", sig["t0"])
    dur = sig["duration_d"]
    rep = {"tic": int(tic), "hunt": hunt, "period": P, "t0_btjd": t0, "duration_h": dur * 24, "depth_ppm": sig["depth"] * 1e6,
           "sde": sig["sde"], "snr": sig["snr"], "n_transits": sig["n_transits"], "steps": {}, "failed": []}

    def record(name, ok, info):
        rep["steps"][name] = dict(info, passed=bool(ok))
        if not ok:
            rep["failed"].append(f"{name}: {info.get('reason', '')}")

    status, why = db.is_known(tic, P, t0, dur * 24, star["ra"], star["dec"])
    rep["known_status"] = status
    record("1_known", status != "KNOWN", {"status": status, "reason": why})
    if status == "KNOWN":
        rep["passed_all"], rep["kill_step"] = False, "1_known"
        return rep  # nothing else matters for a known signal

    d = search.prepare(lc, known, star, dict(cfg, bin_d=0))
    t, f, e = d["t"], d["f"], d["e"]
    # 1b: signal must be real in the vetting light curve (box SNR over all transits >= 7)
    bd, be, _ = box_depth(t, f, e, t0, P, dur)
    snr_box = bd / be if np.isfinite(bd) and be > 0 else 0.0
    rep["snr_box"] = snr_box
    record("1b_snr", snr_box >= 7, {"snr_box": snr_box, "depth_box": bd,
                                    "reason": "" if snr_box >= 7 else f"box SNR {snr_box:.1f} < 7"})
    record("2_systematics", *systematics(P, t0, dur, t, lc["meta"]))
    record("3_oddeven_secondary", *odd_even_secondary(t, f, e, P, t0, dur))
    fit = fit_transit(t, f, e, P, t0, dur, sig["depth"], star)
    rep["fit"] = fit
    record("4_density", *density_test(fit, P, star))
    k = fit.get("prior", {}).get("k", sig.get("rp_rs", np.sqrt(sig["depth"])))
    ek = fit.get("prior", {}).get("k_err", 0.1 * k)
    props = planet_props(P, k, star)
    props["rp_err_rearth"] = props["rp_rearth"] * np.hypot(ek / k if k else 0, star["eR"] / star["R"])
    rep.update(props)
    record("5_radius", props["rp_rjup"] < 2.0, {"rp_rjup": props["rp_rjup"],
                                                "reason": "" if props["rp_rjup"] < 2 else f"Rp = {props['rp_rjup']:.2f} RJ"})
    record("8_starspot", *starspot(lc, P))
    record("9_per_transit", *per_transit(t, f, e, P, t0, dur, sig["depth"]))
    # expensive network steps only for signals still alive
    if not rep["failed"]:
        record("7_gaia", *gaia_check(star, sig["depth"], db))
        if do_centroid:
            sectors = sorted({int(s) for s in np.unique(lc["sector"])})
            record("6_centroid", *centroid_test(tic, star, P, t0, dur, sectors, kind))
    rep["passed_all"] = not rep["failed"]
    rep["kill_step"] = rep["failed"][0].split(":")[0] if rep["failed"] else None
    return rep
