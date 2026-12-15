"""Deep check, external data: python deepcheck_ext.py ffi|ground"""
import io
import json
import os
import re
import sys

import numpy as np
import requests

import lcio
import search
from deepcheck import DUR, OUT, P, T0, DEPTH, TIC, save
from vet import box_depth, phase

P_ERR = 0.001428  # 1-sigma period error from the TLS fit
DL = "https://mast.stsci.edu/api/v0.1/Download/file?uri="


def sigma_tc(t):
    n = np.round((t - T0) / P)
    return float(np.sqrt(0.002**2 + (n * P_ERR) ** 2))


def detrended_hlsp(uri, prov):
    r = requests.get(DL + uri, timeout=180)
    r.raise_for_status()
    res = lcio._read(r.content, prov)
    if res is None:
        return None
    t, f, e, _ = res
    from wotan import flatten
    fl = flatten(t, f, method="biweight", window_length=1.0, break_tolerance=0.5)
    ok = np.isfinite(fl)
    t, fl, e = t[ok], fl[ok], e[ok]
    mad = 1.4826 * np.median(np.abs(fl - 1))
    ok = (fl < 1 + 3 * mad) & (fl > 1 - 20 * mad)
    return t[ok], fl[ok], e[ok]


def scan_window(t, f, e, tc, half=0.3):
    """Best 3-h box within +-half d of the predicted time; also the depth exactly at the prediction."""
    best = None
    for c in np.arange(tc - half, tc + half + 1e-9, 0.25 / 24):
        d, s, n = box_depth(t, f, e, c, 1e9, DUR, sel=np.abs(t - c) < 3 * DUR)
        if np.isfinite(d) and n >= 3 and (best is None or d / s > best[1]):
            best = (c, d / s, d, s)
    d0, s0, n0 = box_depth(t, f, e, tc, 1e9, DUR, sel=np.abs(t - tc) < 3 * DUR)
    cover = float(np.mean(np.abs(t[np.abs(t - tc) < half] - tc) < half)) if np.any(np.abs(t - tc) < half) else 0.0
    return {"tc_pred_btjd": tc, "sigma_tc_d": sigma_tc(tc), "n_points_in_pm0.3d": int(np.sum(np.abs(t - tc) < half)),
            "depth_at_pred_ppm": d0 * 1e6 if np.isfinite(d0) else None, "err_at_pred_ppm": s0 * 1e6 if np.isfinite(s0) else None,
            "best_in_window": None if best is None else {"tc": best[0], "snr": best[1], "depth_ppm": best[2] * 1e6, "err_ppm": best[3] * 1e6}}


def step_ffi():
    prods = lcio.list_products([TIC], "ffi")[TIC]
    out = {"products": [(s, p, u.split("/")[-1]) for s, p, u, _ in prods], "early_sectors": {}, "late_sectors_compare": {}}
    for s, prov, uri, exp in sorted(prods):
        try:
            res = detrended_hlsp(uri, prov)
        except Exception as ex:
            out.setdefault("errors", []).append(f"S{s} {prov}: {ex}")
            continue
        if res is None:
            continue
        t, f, e = res
        if s in (12, 13, 39):
            n0, n1 = int(np.floor((t.min() - T0) / P)), int(np.ceil((t.max() - T0) / P))
            trs = [scan_window(t, f, e, T0 + n * P) for n in range(n0, n1 + 1) if t.min() - 0.3 < T0 + n * P < t.max() + 0.3]
            trs = [x for x in trs if x["n_points_in_pm0.3d"] > 5]
            fold_d, fold_e, _ = box_depth(t, f, e, T0, P, DUR)
            out["early_sectors"][f"S{s}_{prov}"] = {"cadence_s": exp, "point_scatter_ppm": float(np.std(f) * 1e6),
                                                   "transits": trs, "fold_depth_ppm": fold_d * 1e6 if np.isfinite(fold_d) else None,
                                                   "fold_err_ppm": fold_e * 1e6 if np.isfinite(fold_e) else None}
        elif s >= 66:
            d, er, n = box_depth(t, f, e, T0, P, DUR)
            out["late_sectors_compare"][f"S{s}_{prov}"] = {"depth_ppm": d * 1e6 if np.isfinite(d) else None,
                                                          "err_ppm": er * 1e6 if np.isfinite(er) else None, "n_in": n}
    # combined early-sector fold (all providers' best: prefer TESS-SPOC > TGLC > QLP per sector)
    save("4_ffi", out)


def step_ground():
    tgt = json.load(open(os.path.expanduser("~/Desktop/TIC306990399_candidate/exofop_target.json")))
    files = [f for f in tgt["files"] if f["ftype"] == "Light_Curve" and re.search(r"measurements.*\.tbl$", f["fname"], re.I)]
    out = {"tables": []}
    for fdesc in files:
        try:
            r = requests.get(f"https://exofop.ipac.caltech.edu/tess/get_file.php?id={fdesc['fid']}", timeout=180)
            r.raise_for_status()
            lines = r.text.splitlines()
            hdr = lines[0].lstrip("#").split("\t")
            rows = [l.split("\t") for l in lines[1:] if l.strip()]
            cols = {h.strip(): i for i, h in enumerate(hdr)}
            tc = next(c for c in ("BJD_TDB", "BJD_TDB_MOBS", "BJD_TDB_B", "JD_UTC") if c in cols)
            fc = next((c for c in ("rel_flux_T1", "rel_flux_T1_n") if c in cols), None)
            bjd = np.array([float(x[cols[tc]]) for x in rows])
            flux = np.array([float(x[cols[fc]]) for x in rows]) if fc else None
        except Exception as ex:
            out["tables"].append({"file": fdesc["fname"], "error": str(ex)[:200]})
            continue
        if bjd.max() < 2.4e6:
            bjd = bjd + 2400000.0 if bjd.max() > 5e4 else bjd + 2457000.0
        tb = bjd - 2457000.0
        n = round(((tb.min() + tb.max()) / 2 - T0) / P)
        tcs = [T0 + k * P for k in (n - 1, n, n + 1)]
        near = min(tcs, key=lambda x: abs(x - (tb.min() + tb.max()) / 2))
        sig = sigma_tc(near)
        covered = (tb.min() - 3 * sig < near + DUR / 2) and (tb.max() + 3 * sig > near - DUR / 2)
        rec = {"file": fdesc["fname"], "bjd_start": float(bjd.min()), "bjd_end": float(bjd.max()), "n": int(len(bjd)),
               "nearest_pred_13.375d_tc_bjd": near + 2457000, "sigma_tc_h": sig * 24,
               "hours_from_obs_window": float(min(abs(near - tb.min()), abs(near - tb.max())) * 24) if not covered else 0.0,
               "covers_predicted_transit": bool(covered)}
        if covered and flux is not None:
            fl = flux / np.nanmedian(flux)
            intr = np.abs(tb - near) < DUR / 2
            oot = ~intr
            if intr.sum() > 3 and oot.sum() > 3:
                d = np.nanmedian(fl[oot]) - np.nanmean(fl[intr])
                er = np.nanstd(fl[oot]) * np.sqrt(1 / intr.sum() + 1 / oot.sum())
                rec.update(depth_ppm=d * 1e6, err_ppm=er * 1e6, verdict="dip" if d > 3 * er else "flat")
        out["tables"].append(rec)
    out["any_covering"] = any(t.get("covers_predicted_transit") for t in out["tables"])
    save("7_ground", out)


if __name__ == "__main__":
    {"ffi": step_ffi, "ground": step_ground}[sys.argv[1]]()
