"""TRICERATOPS (step 10) for vetting survivors: 10 calc_probs runs -> FPP/NFPP mean +- std.

Multiplicity boost (Hunt A only, reported separately and clearly labelled):
    FPP_boosted = FPP / (FPP + B * (1 - FPP)),  B = 25
B = 25 is the Kepler-derived boost for systems with >= 2 candidates (Lissauer et al. 2012); Guerrero et al. (2021)
discuss applying the same logic to TESS multis. B is NOT re-derived for TESS here - treat the boosted value as indicative.
"""
import numpy as np

from common import get_logger
from vet import phase

log = get_logger("tri")
BOOST_B = 25.0


def run(tic, P, t0, dur, depth, t, f, sectors_with_transits, n_runs=10, P_range=None, contrast_curve_file=None, filt="TESS"):
    import triceratops.triceratops as tr
    secs = np.array(sorted(sectors_with_transits))[:4]  # TessCut per sector is slow; 4 sectors is plenty
    ph = phase(t, t0, P) if P_range is None else t - t0
    m = np.abs(ph) < 3 * dur
    time_, flux = ph[m], f[m]
    if len(time_) > 6000:  # bin in phase for speed
        edges = np.linspace(-3 * dur, 3 * dur, 1201)
        idx = np.digitize(time_, edges)
        keep = [i for i in np.unique(idx) if (idx == i).sum() > 0]
        time_ = np.array([time_[idx == i].mean() for i in keep])
        flux = np.array([flux[idx == i].mean() for i in keep])
    oot = np.abs(time_) > 0.75 * dur
    ferr = float(np.std(flux[oot])) if oot.sum() > 10 else float(np.std(flux))
    target = tr.target(ID=int(tic), sectors=secs)
    aps = target.get_spoc_apertures()
    for i, a in enumerate(aps):
        if a is None:  # FFI-only sector: 3x3 pixels centred on the target
            c = np.round(target.pix_coords[i][0])
            aps[i] = np.array([[c[0] + dx, c[1] + dy] for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    target.calc_depths(tdepth=float(depth), all_ap_pixels=aps)
    runs = []
    for k in range(n_runs):
        target.calc_probs(time=time_, flux_0=flux, flux_err_0=ferr, P_orb=P_range if P_range else float(P),
                          contrast_curve_file=contrast_curve_file, filt=filt, parallel=True, verbose=0)
        df = target.probs
        fp = df[~df["scenario"].isin(["TP", "PTP", "DTP"])].sort_values("prob", ascending=False).iloc[0]
        runs.append({"FPP": float(target.FPP), "NFPP": float(target.NFPP), "degenerate": bool(target.FPP_degenerate),
                     "top_fp": f"{fp['scenario']}:{int(fp['ID'])}", "top_fp_prob": float(fp["prob"])})
        log.info(f"TIC {tic} TRICERATOPS run {k + 1}/{n_runs}: FPP={target.FPP:.3g} NFPP={target.NFPP:.3g} top={runs[-1]['top_fp']}")
    fpp = np.array([r["FPP"] for r in runs])
    nfpp = np.array([r["NFPP"] for r in runs])
    if n_runs > 1 and np.ptp(fpp) == 0 and all(r["top_fp"].startswith(":") for r in runs):
        raise RuntimeError("TRICERATOPS degenerate: identical FPP/NFPP in every run, no scenario evaluated")
    tops = {}
    for r in runs:
        tops[r["top_fp"]] = tops.get(r["top_fp"], 0) + 1
    return {"FPP_mean": float(fpp.mean()), "FPP_std": float(fpp.std(ddof=1)) if n_runs > 1 else 0.0,
            "NFPP_mean": float(nfpp.mean()), "NFPP_std": float(nfpp.std(ddof=1)) if n_runs > 1 else 0.0,
            "dominant_fp": max(tops, key=tops.get), "any_degenerate": any(r["degenerate"] for r in runs),
            "sectors": secs.tolist(), "contrast_curve": contrast_curve_file, "runs": runs}


def boosted(fpp, B=BOOST_B):
    return float(fpp / (fpp + B * (1 - fpp))) if np.isfinite(fpp) else np.nan
