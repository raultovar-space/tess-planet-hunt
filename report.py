"""Build results/: candidates_ranked.csv, top-10 vetting sheets (PNG + JSON), ctoi_submission/, summary.md."""
import glob
import json
import os
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import lcio
import search
from common import RESULTS, STATE_DIR, get_logger
from vet import STEP_NAMES, phase

log = get_logger("report")
VET_DIR = os.path.join(STATE_DIR, "vet")
TRI_DIR = os.path.join(STATE_DIR, "tri")
INK, INK2, GRID, BLUE, ORANGE, GREY = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834", "#b9b8b3"


def load_candidates(hunt=None):
    rows = []
    for p in glob.glob(os.path.join(VET_DIR, f"{hunt}_*.json" if hunt else "*.json")):
        r = json.load(open(p))
        if "key" not in r:
            continue
        if r.get("known_status") == "KNOWN" and not r.get("kill_step"):
            r["kill_step"], r["passed_all"] = "1_known", False
        tp = os.path.join(TRI_DIR, f"{r['key']}.json")
        t = json.load(open(tp)) if os.path.exists(tp) else {}
        st = r.get("steps", {})
        row = {"key": r["key"], "TIC": r["tic"], "hunt": r["hunt"], "status": r.get("known_status"),
               "type": r.get("type", "periodic"), "P_days": r.get("period"), "T0_BTJD": r.get("t0_btjd"),
               "T0_BJD": (r.get("t0_btjd") or np.nan) + 2457000, "duration_h": r.get("duration_h"),
               "depth_ppm": r.get("depth_ppm"), "Rp_Rearth": r.get("rp_rearth"), "Rp_err": r.get("rp_err_rearth"),
               "Teq_K": r.get("teq_k"), "insolation": r.get("insolation_earth"), "SNR": r.get("snr_box", r.get("snr")),
               "SNR_TLS": r.get("snr"),
               "SDE": r.get("sde"), "n_transits": r.get("n_transits"),
               "Tmag": r.get("star", {}).get("Tmag"), "Teff": r.get("star", {}).get("Teff"),
               "Rstar": r.get("star", {}).get("R"), "ra": r.get("star", {}).get("ra"), "dec": r.get("star", {}).get("dec"),
               "passes_all": bool(r.get("passed_all")), "kill_step": r.get("kill_step"),
               "fail_reasons": " | ".join(r.get("failed", [])),
               "FPP": t.get("FPP_mean"), "FPP_std": t.get("FPP_std"), "NFPP": t.get("NFPP_mean"), "NFPP_std": t.get("NFPP_std"),
               "FPP_multiplicity_boosted": t.get("FPP_boosted_mean"), "tri_note": t.get("skipped") or t.get("error"),
               "allowed_periods": ";".join(f"{x:.3f}" for x in r.get("allowed_periods", [])[:50]) or None}
        for s in STEP_NAMES + ["3_shape", "10_triceratops"]:
            if s in st:
                row[f"v{s}"] = "pass" if st[s]["passed"] else "FAIL"
                if st[s].get("inconclusive"):
                    row[f"v{s}"] = "inconclusive"
        g = st.get("7_gaia", {})
        row["gaia_flags"] = "; ".join(g.get("flags", [])) if g else None
        row["odd_even_sigma"] = st.get("3_oddeven_secondary", {}).get("odd_even_sigma")
        row["secondary_snr"] = st.get("3_oddeven_secondary", {}).get("secondary_snr")
        row["rho_sigma"] = st.get("4_density", {}).get("sigma")
        row["centroid_offset_px"] = st.get("6_centroid", {}).get("offset_px")
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    from dedupe import duplicates
    dup = duplicates(VET_DIR, f"{hunt}_" if hunt else "")
    m = df["key"].isin(dup)
    df.loc[m, "passes_all"] = False
    df.loc[m, "kill_step"] = "duplicate"
    df.loc[m, "fail_reasons"] = df.loc[m, "key"].map(lambda k: f"duplicate of {dup[k]}")
    fpp = df["FPP"].astype(float).fillna(9)
    df["score"] = df["passes_all"].astype(int) * 100 + (1 - fpp.clip(0, 1)) * 10 * (fpp < 9) + np.log10(df["SNR"].astype(float).clip(1, None))
    df = df.sort_values(["passes_all", "FPP", "SNR"], ascending=[False, True, False], na_position="last").reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def sheet(row, rep):
    """One-page vetting sheet."""
    tic, P, t0, dur = int(row["TIC"]), row["P_days"], row["T0_BTJD"], row["duration_h"] / 24
    kind = "spoc" if row["hunt"] == "A" or os.path.exists(os.path.join(STATE_DIR, "A", f"{tic}.json")) else "ffi"
    lc = lcio.load(tic, kind)
    from known_db import KnownDB
    db = KnownDB.load(run_checks=False)
    known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(tic)]
    d = search.prepare(lc, known, rep["star"], dict(search.CFG_A, bin_d=0))
    t, f = d["t"], d["f"]
    fig = plt.figure(figsize=(14, 17))
    gs = fig.add_gridspec(5, 3, hspace=0.45, wspace=0.28)
    plt.rcParams.update({"font.size": 8})
    title = (f"TIC {tic} · Hunt {row['hunt']} · {row['status']} · P={P:.5f} d · depth {row['depth_ppm']:.0f} ppm · "
             f"Rp={row['Rp_Rearth']:.2f} R⊕ · SNR {row['SNR']:.1f} · SDE {row['SDE']:.1f} · "
             f"{'PASSES ALL VETTING' if row['passes_all'] else 'FAILED: ' + str(row['kill_step'])}")
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=INK)

    def style(ax, xl, yl, ttl):
        ax.set_xlabel(xl), ax.set_ylabel(yl), ax.set_title(ttl, loc="left", fontsize=9, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    ax = fig.add_subplot(gs[0, :])
    tb, fb, _ = search.bin_lc(t, f, np.ones(len(t)), 30 / 1440)
    ax.plot(tb, (fb - 1) * 1e6, ".", ms=1.5, color=GREY)
    if np.isfinite(P):
        for k in range(int((t.min() - t0) / P) - 1, int((t.max() - t0) / P) + 2):
            tc = t0 + k * P
            if t.min() - 1 < tc < t.max() + 1:
                ax.axvline(tc, color=BLUE, lw=0.6, alpha=0.6)
    else:
        ax.axvline(t0, color=BLUE, lw=0.8)
    style(ax, "BTJD", "ppm", "Detrended light curve (30-min bins), predicted transits in blue")

    Pf = P if np.isfinite(P) else 1e6
    ph = phase(t, t0, Pf)
    m = np.abs(ph) < 3 * dur
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(ph[m] * 24, (f[m] - 1) * 1e6, ".", ms=1.5, color=GREY)
    edges = np.linspace(-3 * dur, 3 * dur, 61)
    idx = np.digitize(ph[m], edges)
    bc = [ph[m][idx == i].mean() * 24 for i in range(1, 61) if (idx == i).sum() > 2]
    bf = [(f[m][idx == i].mean() - 1) * 1e6 for i in range(1, 61) if (idx == i).sum() > 2]
    ax.plot(bc, bf, "o", ms=4, color=INK)
    style(ax, "hours from mid-transit", "ppm", "Folded transit")

    ax = fig.add_subplot(gs[1, 1])
    if np.isfinite(P):
        ep = np.round((t - t0) / P).astype(int)
        for par, col, lab in ((1, ORANGE, "odd"), (0, BLUE, "even")):
            mm = m & (ep % 2 == par)
            idx = np.digitize(ph[mm], edges)
            ax.plot([ph[mm][idx == i].mean() * 24 for i in range(1, 61) if (idx == i).sum() > 2],
                    [(f[mm][idx == i].mean() - 1) * 1e6 for i in range(1, 61) if (idx == i).sum() > 2], "o-", ms=3, lw=1, color=col, label=lab)
        ax.legend(frameon=False)
    oe = row.get("odd_even_sigma")
    style(ax, "hours", "ppm", f"Odd/even ({oe:.1f}σ)" if oe is not None and np.isfinite(oe) else "Odd/even")

    ax = fig.add_subplot(gs[1, 2])
    if np.isfinite(P):
        ph2 = phase(t - 0.5 * P, t0, P)
        m2 = np.abs(ph2) < 3 * dur
        idx = np.digitize(ph2[m2], edges)
        ax.plot(ph2[m2] * 24, (f[m2] - 1) * 1e6, ".", ms=1.5, color=GREY)
        ax.plot([ph2[m2][idx == i].mean() * 24 for i in range(1, 61) if (idx == i).sum() > 2],
                [(f[m2][idx == i].mean() - 1) * 1e6 for i in range(1, 61) if (idx == i).sum() > 2], "o", ms=4, color=INK)
    ss = row.get("secondary_snr")
    style(ax, "hours from phase 0.5", "ppm", f"Secondary window (SNR {ss:.1f})" if ss is not None and np.isfinite(ss) else "Secondary window")

    trs = rep.get("steps", {}).get("9_per_transit", {}).get("transits", [])[:8]
    if not trs and not np.isfinite(P):
        trs = [{"tc": t0, "epoch": 0, "depth": row["depth_ppm"] * 1e-6, "err": 0}]
    # per-transit panels in a strip
    ax_pt = fig.add_subplot(gs[2, :])
    ax_pt.axis("off")
    n = max(len(trs), 1)
    for j, tr_ in enumerate(trs):
        sub = ax_pt.inset_axes([j / n + 0.005, 0.0, 1 / n - 0.01, 1.0])
        mm = np.abs(t - tr_["tc"]) < 3 * dur
        sub.plot((t[mm] - tr_["tc"]) * 24, (f[mm] - 1) * 1e6, ".", ms=1.5, color=GREY)
        tbb, fbb, _ = search.bin_lc(t[mm], f[mm], np.ones(mm.sum()), 20 / 1440)
        sub.plot((tbb - tr_["tc"]) * 24, (fbb - 1) * 1e6, "o", ms=3, color=INK)
        sub.set_title(f"E{tr_['epoch']}: {tr_['depth'] * 1e6:.0f}±{tr_['err'] * 1e6:.0f}", fontsize=7)
        sub.tick_params(labelsize=6)
    ax_pt.set_title("Individual transits (depth ± err, ppm)", loc="left", fontsize=9)

    ax = fig.add_subplot(gs[3, 0:2])
    if np.isfinite(P):
        try:
            span = t.max() - t.min()
            per = np.exp(np.linspace(np.log(0.5), np.log(max(1, min(span / 2, 3 * P))), 20000))
            from astropy.timeseries import BoxLeastSquares
            tb2, fb2, eb2 = search.bin_lc(t, f, d["e"], 20 / 1440)
            res = BoxLeastSquares(tb2, fb2, eb2).power(per, [min(dur, 0.3)], objective="snr")
            ax.plot(per, res.power, color=INK, lw=0.6)
            ax.axvline(P, color=BLUE, lw=1, alpha=0.5)
            ax.set_xscale("log")
        except Exception as ex:
            ax.text(0.5, 0.5, f"periodogram failed: {ex}", ha="center")
    style(ax, "period (d)", "BLS SNR", "Periodogram (BLS at fixed duration; TLS used for detection)")

    ax = fig.add_subplot(gs[3, 2])
    c = rep.get("steps", {}).get("6_centroid", {})
    txt = "Centroid (difference image)\n"
    if c:
        txt += f"offset {c.get('offset_px', np.nan):.2f} ± {c.get('sigma_px', np.nan):.2f} px\n"
        txt += "\n".join(f"S{s['sector']}: {s['offset_px']:.2f}±{s['sigma_px']:.2f} px, diff SNR {s['diff_snr']:.1f}"
                         for s in c.get("sectors_used", []))
        if c.get("inconclusive"):
            txt += "\nINCONCLUSIVE: " + c.get("reason", "")
    else:
        txt += "not run (failed earlier step)"
    ax.text(0, 1, txt, va="top", fontsize=8, family="monospace")
    ax.axis("off")

    ax = fig.add_subplot(gs[4, 0])
    g = rep.get("steps", {}).get("7_gaia", {})
    if g and g.get("neighbours_able") is not None:
        ax.plot(0, 0, "*", ms=14, color=BLUE)
        for n_ in g.get("neighbours_able", []):
            ax.plot(n_["sep"] * np.cos(hash(n_["source_id"]) % 628 / 100), n_["sep"] * np.sin(hash(n_["source_id"]) % 628 / 100),
                    "o", ms=max(2, 10 - n_["dG"]), color=ORANGE)
        circ = plt.Circle((0, 0), 60, fill=False, color=INK2, lw=0.6)
        ax.add_patch(circ)
        ax.set_xlim(-65, 65), ax.set_ylim(-65, 65), ax.set_aspect("equal")
    style(ax, "arcsec", "arcsec", "Gaia neighbours able to mimic depth (orange)")
    ax.text(0.02, 0.02, f"RUWE {g.get('ruwe', np.nan):.2f}" if g else "Gaia not run", transform=ax.transAxes, fontsize=8)

    ax = fig.add_subplot(gs[4, 1:])
    lines = [f"{k}: {'PASS' if v.get('passed') else 'FAIL'}{' (inconclusive)' if v.get('inconclusive') else ''}  {v.get('reason', '')}"[:120]
             for k, v in sorted(rep.get("steps", {}).items())]
    tp = os.path.join(TRI_DIR, f"{row['key']}.json")
    tr_res = json.load(open(tp)) if os.path.exists(tp) else {}
    if "FPP_mean" in tr_res:
        lines.append(f"10_triceratops: FPP {tr_res['FPP_mean']:.2e}±{tr_res['FPP_std']:.1e}  NFPP {tr_res['NFPP_mean']:.2e}±{tr_res['NFPP_std']:.1e}  top FP {tr_res['dominant_fp']}")
        if "FPP_boosted_mean" in tr_res:
            lines.append(f"    multiplicity-boosted FPP (B=25, Lissauer+2012, indicative): {tr_res['FPP_boosted_mean']:.2e}")
    lines.append(f"star: Tmag {row['Tmag']:.2f}  Teff {row['Teff']:.0f} K  R* {row['Rstar']:.2f}  Teq {row['Teq_K']:.0f} K  S {row['insolation']:.1f} S⊕")
    ax.text(0, 1, "\n".join(lines), va="top", fontsize=7.5, family="monospace")
    ax.axis("off")
    out = os.path.join(RESULTS, "vetting_sheets", f"TIC{tic}_{row['key']}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    json.dump(dict(rep, triceratops=tr_res, ranking=row.to_dict()), open(out.replace(".png", ".json"), "w"), indent=1, default=float)
    return out


CTOI_COLS = ["TIC ID", "Transit Epoch (BJD)", "Transit Epoch (BJD) err", "Period (days)", "Period (days) Error",
             "Depth ppm", "Depth ppm Error", "Duration (hrs)", "Duration (hrs) Error", "Planet Radius (R_Earth)",
             "Planet Radius (R_Earth) Error", "Insolation (Earth Flux)", "Equilibrium Temp (K)", "User Disposition", "Notes"]


def ctoi(df):
    d = os.path.join(RESULTS, "ctoi_submission")
    os.makedirs(d, exist_ok=True)
    sel = df[df["passes_all"] & (df["FPP"].astype(float) < 0.05)]
    rows = []
    for _, r in sel.iterrows():
        rep = json.load(open(os.path.join(VET_DIR, f"{r['key']}.json")))
        fit = rep.get("fit", {}).get("prior", {})
        rows.append({"TIC ID": int(r["TIC"]), "Transit Epoch (BJD)": round(r["T0_BJD"], 5), "Transit Epoch (BJD) err": 0.002,
                     "Period (days)": round(r["P_days"], 6), "Period (days) Error": round(rep.get("period_err", 0.0001) or 0.0001, 6),
                     "Depth ppm": round(r["depth_ppm"]), "Depth ppm Error": round(r["depth_ppm"] / max(r["SNR"], 1)),
                     "Duration (hrs)": round(r["duration_h"], 2), "Duration (hrs) Error": round(0.1 * r["duration_h"], 2),
                     "Planet Radius (R_Earth)": round(r["Rp_Rearth"], 2), "Planet Radius (R_Earth) Error": round(r["Rp_err"] or 0, 2),
                     "Insolation (Earth Flux)": round(r["insolation"], 1), "Equilibrium Temp (K)": round(r["Teq_K"]),
                     "User Disposition": "PC",
                     "Notes": f"Hunt {r['hunt']} ({r['status']}); TLS SDE {r['SDE']:.1f}, SNR {r['SNR']:.1f}, {r['n_transits']} transits; "
                              f"TRICERATOPS FPP {r['FPP']:.3f}, NFPP {r['NFPP']:.3g}; b={fit.get('b', np.nan):.2f}"})
    out = pd.DataFrame(rows, columns=CTOI_COLS)
    out.to_csv(os.path.join(d, "ctoi_rows.csv"), index=False)
    out.to_csv(os.path.join(d, "ctoi_rows_pipe.txt"), index=False, sep="|")
    open(os.path.join(d, "README.txt"), "w").write(
        "Rows use the column names of the ExoFOP CTOI *table* (download_ctoi.php). The ExoFOP CTOI upload template\n"
        "(behind the ExoFOP login) could not be retrieved to confirm its exact column order; map these columns onto\n"
        "the current template before uploading. Epoch/period errors are placeholders where the pipeline had no fit\n"
        "uncertainty - replace them with values from a proper MCMC before submitting.\n")
    return len(out)


def main(hunt=None, n_sheets=10):
    df = load_candidates(hunt)
    if df.empty:
        log.warning("no vetted candidates")
    suffix = f"_{hunt}" if hunt else ""
    df.to_csv(os.path.join(RESULTS, f"candidates_ranked{suffix}.csv"), index=False)
    for _, row in df.head(n_sheets).iterrows():
        if os.path.exists(os.path.join(RESULTS, "vetting_sheets", f"TIC{int(row['TIC'])}_{row['key']}.png")) and not row["passes_all"]:
            continue
        try:
            sheet(row, json.load(open(os.path.join(VET_DIR, f"{row['key']}.json"))))
        except Exception as ex:
            log.warning(f"sheet {row['key']}: {ex}")
    n_ctoi = ctoi(df) if not df.empty else 0
    log.info(f"{len(df)} candidates, {n_ctoi} CTOI rows")
    return df


if __name__ == "__main__":
    main()
