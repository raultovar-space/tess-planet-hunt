"""Deep vetting of the top candidates (see results/<TIC>_report.md).

python deepvet.py <step> <TIC> [...]   steps: tce, literature, centroid, gaia, pipelines, tri, ctoi
Each step writes results/deepvet/<TIC>/<step>.json
"""
import json
import os
import re
import socket
import sys

socket.setdefaulttimeout(300)
import numpy as np
import requests

from common import RESULTS, get_logger

log = get_logger("deepvet")
DV = os.path.join(RESULTS, "deepvet")
# signal under test: P [d], T0 [BTJD], duration [h], depth [ppm] (from state/vet/<key>.json)
CANDS = {
    55092869: dict(key="A_55092869_0", name="KELT-11 / TOI-664"),
    306990399: dict(key="A_306990399_0", name="TOI-5034"),
    154741689: dict(key="A_154741689_1", name="TOI-2170"),
    269728501: dict(key="A_269728501_0", name="TOI-4566"),
    300381700: dict(key="A_300381700_0", name="TOI-7387"),
}
for _t, _c in CANDS.items():
    _r = json.load(open(os.path.join(os.path.dirname(__file__), "state", "vet", f"{_c['key']}.json")))
    _c.update(P=_r["period"], t0=_r["t0_btjd"], dur_h=_r["duration_h"], depth_ppm=_r["depth_ppm"], star=_r["star"], rep=_r)
# full-baseline ephemerides (QLP 2018-2025 + SPOC 2-min), see ephemeris_fullbaseline.json: the 2-min-only period
# drifts by ~2.7 h when propagated back to 2018
EPH_OVERRIDE = {300381700: dict(P=3.1452521, t0=3668.9573839)}
for _t, _o in EPH_OVERRIDE.items():
    CANDS[_t].update(_o, eph_source="full-baseline QLP+SPOC BLS")


def out_dir(tic):
    d = os.path.join(DV, str(tic))
    os.makedirs(d, exist_ok=True)
    return d


def save(tic, name, obj):
    json.dump(obj, open(os.path.join(out_dir(tic), f"{name}.json"), "w"), indent=1, default=float)
    print(json.dumps(obj, indent=1, default=float)[:3000])


def alias_match(P, Pq, tol=0.01):
    """Alias factor if P matches Pq within tol: low-order p/q (p,q<=5), or an integer multiple / fraction up to 40
    (a long-period TCE that only caught a few of the transits). Returns e.g. "5/4", "15/1", "1/12" or None."""
    for p in range(1, 6):
        for q in range(1, 6):
            if abs(P / (Pq * p / q) - 1) < tol:
                return f"{p}/{q}"
    for n in range(6, 41):
        if abs(P / (Pq * n) - 1) < tol / n * 5:
            return f"{n}/1"
        if abs(P / (Pq / n) - 1) < tol:
            return f"1/{n}"
    return None


# ------------------------------------------------------------------ SPOC TCEs (DV time series headers)
def step_tce(tic):
    from astropy.io import fits
    from astroquery.mast import Observations
    c = CANDS[tic]
    obs = Observations.query_criteria(obs_collection="TESS", target_name=str(tic), dataproduct_type="timeseries")
    pr = Observations.get_product_list(obs)
    want = [i for i, f in enumerate(pr["productFilename"]) if f.endswith("_dvt.fits") or f.endswith("_dvr.xml")]
    pr = pr[want]
    _, idx = np.unique(pr["productFilename"], return_index=True)
    pr = pr[idx]
    dl = Observations.download_products(pr, download_dir=out_dir(tic), cache=True)
    rows = []
    for p in sorted(dl["Local Path"]):
        if not p.endswith("_dvt.fits"):
            continue
        m = re.search(r"-s(\d{4})-s(\d{4})-", p)
        with fits.open(p) as h:
            for ext in h[1:]:
                hd = ext.header
                if "TPERIOD" not in hd:
                    continue
                Pk = float(hd["TPERIOD"])
                ep = float(hd["TEPOCH"])
                ph = ((ep - c["t0"]) / c["P"] + 0.5) % 1 - 0.5  # in units of the candidate period
                rows.append({"run": f"s{int(m.group(1))}-s{int(m.group(2))}", "tce": int(hd.get("TCE_NUM", ext.ver or 0)),
                             "period": Pk, "epoch_btjd": ep, "depth_ppm": float(hd.get("TDEPTH", np.nan)),
                             "dur_h": float(hd.get("TDUR", np.nan)), "mes": float(hd.get("MAXMES", np.nan)),
                             "snr": float(hd.get("TSNR", np.nan)), "alias_of_candidate": alias_match(Pk, c["P"]),
                             "epoch_offset_h": ph * c["P"] * 24 if alias_match(Pk, c["P"]) else None, "file": os.path.basename(p)})
    save(tic, "tce", {"candidate_P": c["P"], "candidate_t0": c["t0"], "n_dvt_files": sum(p.endswith('_dvt.fits') for p in dl["Local Path"]),
                      "tces": rows, "match": [r for r in rows if r["alias_of_candidate"]]})


# ------------------------------------------------------------------ shared
_DB = None


def db():
    global _DB
    if _DB is None:
        from known_db import KnownDB
        _DB = KnownDB.load(run_checks=False)
    return _DB


def known(tic):
    return [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db().entries(tic)]


def prep(tic):
    """SPOC 2-min light curve, other known planets masked, detrended exactly as in the search."""
    import lcio
    import search
    c = CANDS[tic]
    lc = lcio.load(tic, "spoc")
    d = search.prepare(lc, known(tic), c["rep"]["star"], dict(search.CFG_A, bin_d=0))
    return d


def ph(t, t0, P):
    return (t - t0 + 0.5 * P) % P - 0.5 * P


def transit_sectors(d, c):
    dur = c["dur_h"] / 24
    m = np.abs(ph(d["t"], c["t0"], c["P"])) < 0.4 * dur
    return sorted({int(s) for s in np.unique(d["s"][m])})


def flatten(t, f, dur):
    from wotan import flatten as fl
    return fl(t, f, method="biweight", window_length=max(3 * dur, 0.75), break_tolerance=0.5, edge_cutoff=0.0)


def gaia_dr3_id(tic):
    d = json.load(open(os.path.join(DV, f"exofop_{tic}.json")))
    m = re.search(r"Gaia DR3 (\d+)", d["basic_info"]["star_names"])
    return int(m.group(1)) if m else None


# ------------------------------------------------------------------ 1. literature / catalogues
PERIOD_STR = {55092869: ["36.6"], 306990399: ["13.37", "13.38"], 154741689: ["53.28", "53.3"], 269728501: ["50.3"],
              300381700: ["3.145", "3.14"]}


def step_literature(tic):
    import pandas as pd
    c = CANDS[tic]
    ex = json.load(open(os.path.join(DV, f"exofop_{tic}.json")))
    names = [n.strip() for n in ex["basic_info"]["star_names"].split(",")]
    out = {"names": names}
    # ExoFOP: TOIs, CTOIs and their notes, plus every uploaded file description that mentions a period
    toi = pd.read_csv(os.path.join("cache", "known", "toi.csv"), low_memory=False)
    toi = toi[toi["TIC ID"] == tic]
    out["exofop_tois"] = [{"toi": r["TOI"], "period": r["Period (days)"], "depth_ppm": r["Depth (ppm)"], "tfopwg": r["TFOPWG Disposition"],
                           "source": r["Source"], "signal_id": r.get("Pipeline Signal ID"), "comments": r.get("Comments")}
                          for _, r in toi.iterrows()]
    out["exofop_tois_alias_of_candidate"] = [x for x in out["exofop_tois"] if alias_match(float(x["period"]), c["P"])]
    out["exofop_ctois"] = ex["ctois"]
    ct = pd.read_csv(os.path.join("cache", "known", "ctoi.csv"), low_memory=False)
    ct = ct[ct["TIC ID"] == tic]
    out["ctoi_alias_of_candidate"] = [{"ctoi": r["CTOI"], "period": r["Period (days)"]} for _, r in ct.iterrows()
                                      if np.isfinite(r["Period (days)"]) and alias_match(float(r["Period (days)"]), c["P"])]
    out["exofop_file_mentions"] = [{"fname": f["fname"], "desc": f.get("fdesc")} for f in ex["files"]
                                   if any(s in (f["fname"] + str(f.get("fdesc"))) for s in PERIOD_STR[tic])]
    out["exofop_time_series_notes"] = [{"tel": x.get("tstel"), "date": x.get("tsdate"), "notes": x.get("tsnotes"), "toi": x.get("tstoi")}
                                       for x in ex.get("time_series", [])]
    out["exofop_planet_parameters"] = [{k: p.get(k) for k in ("ptoi", "pplname", "pper", "pepoch", "pdepth", "pdate", "puser", "pnotes")}
                                       for p in ex.get("planet_parameters", [])]
    # SPOC TCEs (from the tce step)
    tp = os.path.join(out_dir(tic), "tce.json")
    if os.path.exists(tp):
        out["spoc_tce_matches"] = json.load(open(tp))["match"]
    # SIMBAD references
    try:
        q = ('SELECT r.bibcode, r.title, r."year" FROM ident i JOIN has_ref h ON h.oidref=i.oidref '
             f"JOIN ref r ON r.oidbib=h.oidbibref WHERE i.id='TIC {tic}'")
        r = requests.post("https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
                         data={"request": "doQuery", "lang": "adql", "format": "json", "query": q}, timeout=120).json()
        refs = [dict(zip([c_["name"] for c_ in r["metadata"]], row)) for row in r["data"]]
        out["simbad_refs"] = refs
        out["simbad_refs_mentioning_period"] = [x for x in refs if any(s in str(x.get("title")) for s in PERIOD_STR[tic])]
    except Exception as e:
        out["simbad_error"] = str(e)[:300]
    # arXiv full metadata search (title+abstract) by every useful name
    import xml.etree.ElementTree as ET
    hits = []
    qnames = [n for n in names if re.match(r"^(TOI-|KELT-|HD |HIP |TIC )", n)]
    for n in qnames:
        try:
            r = requests.get("https://export.arxiv.org/api/query", params={"search_query": f'all:"{n}"', "max_results": 50}, timeout=60)
            root = ET.fromstring(r.text)
            for e in root.findall("{http://www.w3.org/2005/Atom}entry"):
                ti = e.find("{http://www.w3.org/2005/Atom}title").text.strip()
                ab = e.find("{http://www.w3.org/2005/Atom}summary").text
                hits.append({"query": n, "id": e.find("{http://www.w3.org/2005/Atom}id").text, "title": " ".join(ti.split()),
                             "abstract_mentions_period": any(s in ab for s in PERIOD_STR[tic])})
        except Exception as ex_:
            hits.append({"query": n, "error": str(ex_)[:200]})
    out["arxiv"] = hits
    # ADS full text needs a token
    tok = os.environ.get("ADS_API_TOKEN") or os.environ.get("ADS_DEV_KEY")
    if tok:
        res = {}
        for n in qnames:
            for s in PERIOD_STR[tic]:
                q = f'full:"{n}" full:"{s}"'
                r = requests.get("https://api.adsabs.harvard.edu/v1/search/query", headers={"Authorization": f"Bearer {tok}"},
                                 params={"q": q, "fl": "bibcode,title", "rows": 50}, timeout=60)
                res[q] = r.json().get("response", {}).get("docs", [])
        out["ads_fulltext"] = res
    else:
        out["ads_fulltext"] = "NOT RUN: no ADS_API_TOKEN in the environment (ADS API returns 401 without one)"
    save(tic, "literature", out)


# ------------------------------------------------------------------ 2. difference-image centroids, depth map, apertures
def _diff_image(t, img, epochs, P, t0, dur):
    """Per-transit local (out - in) images, averaged over transits. Returns oot, diff, noise, n_transits."""
    D, V, O, n = [], [], [], 0
    for k in epochs:
        tc = t0 + k * P
        a = np.abs(t - tc)
        i_in = a < 0.4 * dur
        i_out = (a > 0.75 * dur) & (a < 0.75 * dur + max(dur, 3 / 24))
        if i_in.sum() < 3 or i_out.sum() < 6:
            continue
        # also need data on both sides to cancel a linear trend
        if not ((t[i_out] < tc).any() and (t[i_out] > tc).any()):
            continue
        oot, intr = np.nanmean(img[i_out], 0), np.nanmean(img[i_in], 0)
        s = np.nanstd(img[i_out], 0)
        D.append(oot - intr), O.append(oot), V.append(s**2 / i_in.sum() + s**2 / i_out.sum())
        n += 1
    if not n:
        return None
    return np.mean(O, 0), np.mean(D, 0), np.sqrt(np.sum(V, 0)) / n, n


def _centroid(im, r0=None, c0=None, half=1):
    im = np.nan_to_num(im)
    if r0 is None:
        r0, c0 = np.unravel_index(np.argmax(im), im.shape)
    r = slice(max(r0 - half, 0), min(r0 + half + 1, im.shape[0]))
    cc = slice(max(c0 - half, 0), min(c0 + half + 1, im.shape[1]))
    sub = np.clip(im[r, cc], 0, None)
    yy, xx = np.mgrid[r, cc]
    s = sub.sum()
    return (float(np.sum(xx * sub) / s), float(np.sum(yy * sub) / s)) if s > 0 else (np.nan, np.nan)


def _aperture_depths(t, img, masks, P, t0, dur, kn):
    import search
    from vet import box_depth
    out = {}
    m_known = search.known_mask(t, kn)
    for name, m in masks.items():
        if m.sum() == 0:
            continue
        f = np.nansum(img[:, m], 1)
        ok = np.isfinite(f) & (f > 0) & ~m_known
        tt, ff = t[ok], f[ok] / np.nanmedian(f[ok])
        fl = flatten(tt, ff, dur)
        g = np.isfinite(fl)
        tt, fl = tt[g], fl[g]
        e = np.full(len(fl), 1.4826 * np.median(np.abs(np.diff(fl))) / np.sqrt(2))
        dd, de, nin = box_depth(tt, fl, e, t0, P, dur)
        out[name] = {"n_pix": int(m.sum()), "depth_ppm": dd * 1e6, "err_ppm": de * 1e6, "n_in": nin}
    return out


def _plot_centroid(path, oot, diff, noise, depthmap, tgt, dcen, ocen, nbrs, title, masks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.4))
    panels = [(np.log10(np.clip(oot, 1, None)), "out-of-transit (log e-/s)", "viridis", None),
              (diff, "difference (out - in, e-/s)", "RdBu_r", "sym"),
              (diff / noise, "difference SNR", "RdBu_r", "sym"),
              (depthmap * 1e6, "per-pixel depth (ppm), pixels > 1% of peak", "RdBu_r", "depth")]
    for ax, (im, lab, cm, sc) in zip(axs, panels):
        kw = {}
        if sc == "sym":
            v = np.nanpercentile(np.abs(im), 99)
            kw = dict(vmin=-v, vmax=v)
        elif sc == "depth":
            v = np.nanpercentile(np.abs(im[np.isfinite(im)]), 95) if np.isfinite(im).any() else 1
            kw = dict(vmin=-v, vmax=v)
        h = ax.imshow(im, origin="lower", cmap=cm, **kw)
        plt.colorbar(h, ax=ax, fraction=0.046)
        for nx, ny, lab_ in nbrs:
            ax.plot(nx, ny, "o", mfc="none", mec="orange", ms=6, mew=1)
        ax.plot(*tgt, "+", color="k", ms=14, mew=2, label="target (Gaia/TIC)")
        if np.isfinite(dcen[0]):
            ax.plot(*dcen, "x", color="m", ms=11, mew=2, label="difference centroid")
        if "pipeline" in masks:
            yy, xx = np.where(masks["pipeline"])
            ax.plot(xx, yy, "s", mfc="none", mec="w", ms=4, mew=0.5)
        ax.set_title(lab, fontsize=9)
    axs[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def control_planet(tic):
    """The star's own known planet (on target by construction): used to calibrate the centroid method."""
    e = [x for x in db().entries(tic) if str(x["source"]).startswith("TOI") and np.isfinite(x["period"])][0]
    return {"name": e["name"], "P": float(e["period"]), "t0": float(e["t0"]), "dur_h": float(e["dur_h"])}


def step_centroid_control(tic):
    step_centroid(tic, control=True)


def step_centroid(tic, control=False):
    import lightkurve as lk
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from scipy.ndimage import binary_dilation
    import search
    c = CANDS[tic]
    P, t0, dur = c["P"], c["t0"], c["dur_h"] / 24
    d = prep(tic)
    secs = transit_sectors(d, c)
    st = c["rep"]["star"]
    kn = known(tic)
    tag = "centroid"
    if control:
        cp = control_planet(tic)
        P, t0, dur = cp["P"], cp["t0"], cp["dur_h"] / 24
        kn = [k for k in kn if not (np.isfinite(k["period"]) and abs(k["period"] / P - 1) < 0.01)]
        tag = "centroid_control"
    coord = SkyCoord(st["ra"] * u.deg, st["dec"] * u.deg)
    gpath = os.path.join(out_dir(tic), "gaia.json")
    nb_sky = json.load(open(gpath))["neighbours"] if os.path.exists(gpath) else []
    try:
        sr = lk.search_targetpixelfile(f"TIC {tic}", author="SPOC", exptime=120)
        spoc_secs = {int(str(sr.mission[i]).split()[-1]): i for i in range(len(sr))}
    except Exception:
        sr, spoc_secs = None, {}
    res = []
    for sec in secs:
        rec = {"sector": sec}
        try:
            if sec in spoc_secs:
                tpf = sr[spoc_secs[sec]].download(quality_bitmask="default")
                rec["source"] = "SPOC 2-min TPF"
                img = tpf.flux.value.astype(float)
            else:
                tc_ = lk.search_tesscut(f"{st['ra']} {st['dec']}", sector=sec)
                tpf = tc_[0].download(cutout_size=15)
                rec["source"] = "TESScut FFI"
                img = tpf.flux.value.astype(float)
                bkg = np.nanpercentile(img.reshape(len(img), -1), 20, axis=1)
                img = img - bkg[:, None, None]
            t = tpf.time.value
            q = (tpf.quality == 0) & np.isfinite(t) & np.isfinite(img.reshape(len(img), -1)).all(1)
            q &= ~search.known_mask(t, kn)
            t, img = t[q], img[q]
            ep = np.unique(np.round((t[np.abs(ph(t, t0, P)) < 0.4 * dur] - t0) / P)).astype(int)
            r = _diff_image(t, img, ep, P, t0, dur)
            if r is None:
                rec["error"] = "no transit with in-transit and out-of-transit data on both sides"
                res.append(rec)
                continue
            oot, diff, noise, ntr = r
            tx, ty = [float(v) for v in tpf.wcs.world_to_pixel(coord)]
            r0, c0 = int(round(ty)), int(round(tx))
            # difference-image peak searched within 3 px of the target (a far peak is reported separately)
            yy, xx = np.mgrid[0:diff.shape[0], 0:diff.shape[1]]
            near = np.hypot(yy - ty, xx - tx) <= 3
            snr = diff / noise
            pr, pc = np.unravel_index(np.nanargmax(np.where(near, snr, -np.inf)), snr.shape)
            dcx, dcy = _centroid(diff, pr, pc)
            ocx, ocy = _centroid(oot, r0, c0)
            rng = np.random.default_rng(1)
            mc = np.array([_centroid(diff + rng.normal(0, np.nan_to_num(noise)), pr, pc) for _ in range(200)])
            sig_px = float(np.nanstd(np.hypot(mc[:, 0] - dcx, mc[:, 1] - dcy))) + 1e-3
            # offsets on the sky (arcsec): difference centroid vs catalogue position, and vs out-of-transit centroid
            dsky = tpf.wcs.pixel_to_world(dcx, dcy)
            osky = tpf.wcs.pixel_to_world(ocx, ocy)
            dra = float(((dsky.ra - coord.ra) * np.cos(coord.dec.radian)).to(u.arcsec).value)
            ddec = float((dsky.dec - coord.dec).to(u.arcsec).value)
            dra_o = float(((dsky.ra - osky.ra) * np.cos(coord.dec.radian)).to(u.arcsec).value)
            ddec_o = float((dsky.dec - osky.dec).to(u.arcsec).value)
            pix_as = float(np.sqrt(np.abs(np.linalg.det(tpf.wcs.pixel_scale_matrix))) * 3600)
            depthmap = np.where(oot > 0.01 * np.nanmax(oot), diff / oot, np.nan)
            # apertures
            if rec["source"].startswith("SPOC"):
                pipe = tpf.pipeline_mask.copy()
            else:
                pipe = tpf.create_threshold_mask(threshold=3, reference_pixel="center")
            vals = np.where(pipe, oot, -np.inf).ravel()
            n_small = max(1, int(round(pipe.sum() / 3)))
            small = np.zeros_like(pipe)
            small.ravel()[np.argsort(vals)[::-1][:n_small]] = True
            large = binary_dilation(pipe, iterations=1)
            masks = {"small": small, "pipeline": pipe, "large": large}
            aps = _aperture_depths(t, img, masks, P, t0, dur, kn)
            # flux fraction of the target in each aperture is unknown without a PRF model: report where the
            # difference flux sits instead (fraction of total |diff| flux captured by each aperture)
            dpos = np.clip(diff, 0, None)
            for k, m in masks.items():
                if k in aps:
                    aps[k]["frac_diff_flux"] = float(dpos[m].sum() / dpos.sum()) if dpos.sum() > 0 else None
                    aps[k]["frac_oot_flux"] = float(oot[m].sum() / np.nansum(oot))
            nbrs = []
            for n in nb_sky:
                if n.get("able_to_mimic"):
                    x, y = tpf.wcs.world_to_pixel(SkyCoord(n["ra"] * u.deg, n["dec"] * u.deg))
                    if 0 <= x < diff.shape[1] and 0 <= y < diff.shape[0]:
                        nbrs.append((float(x), float(y), n["source_id"]))
            png = os.path.join(out_dir(tic), f"{tag}_S{sec}.png")
            _plot_centroid(png, oot, diff, noise, depthmap, (tx, ty), (dcx, dcy), (ocx, ocy), nbrs,
                           f"TIC {tic}  S{sec}  {rec['source']}  P={P:.5f} d  {ntr} transit(s)", masks)
            rec.update(n_transits=ntr, pixel_scale_arcsec=pix_as, target_px=[tx, ty], diff_centroid_px=[dcx, dcy],
                       oot_centroid_px=[ocx, ocy], diff_peak_snr=float(snr[pr, pc]), max_abs_snr_anywhere=float(np.nanmax(np.abs(snr))),
                       argmax_snr_px=[int(v) for v in np.unravel_index(np.nanargmax(snr), snr.shape)[::-1]],
                       offset_vs_target_arcsec=[dra, ddec], offset_vs_target_total=float(np.hypot(dra, ddec)),
                       offset_vs_oot_arcsec=[dra_o, ddec_o], sigma_arcsec=sig_px * pix_as,
                       depth_map_median_in_pipeline_ppm=float(np.nanmedian(depthmap[pipe]) * 1e6) if np.isfinite(depthmap[pipe]).any() else None,
                       apertures=aps, png=os.path.basename(png))
        except Exception as e:
            rec["error"] = repr(e)[:300]
        res.append(rec)
    # combine sectors with a usable difference image (peak SNR >= 3)
    good = [r for r in res if "offset_vs_target_arcsec" in r and r["diff_peak_snr"] >= 3]
    comb = {}
    if good:
        w = np.array([1 / r["sigma_arcsec"] ** 2 for r in good])
        for key in ("offset_vs_target_arcsec", "offset_vs_oot_arcsec"):
            v = np.array([r[key] for r in good])
            m = (w[:, None] * v).sum(0) / w.sum()
            comb[key] = m.tolist()
        comb["sigma_arcsec"] = float(1 / np.sqrt(w.sum()))
        comb["offset_vs_target_total"] = float(np.hypot(*comb["offset_vs_target_arcsec"]))
        comb["offset_vs_target_nsigma"] = comb["offset_vs_target_total"] / comb["sigma_arcsec"]
        comb["offset_vs_oot_total"] = float(np.hypot(*comb["offset_vs_oot_arcsec"]))
        comb["n_sectors"] = len(good)
    apc = {}
    for name in ("small", "pipeline", "large"):
        v = [(r["apertures"][name]["depth_ppm"], r["apertures"][name]["err_ppm"]) for r in res
             if "apertures" in r and name in r["apertures"] and np.isfinite(r["apertures"][name]["depth_ppm"])]
        if v:
            dd, ee = np.array(v).T
            w = 1 / ee**2
            apc[name] = {"depth_ppm": float((w * dd).sum() / w.sum()), "err_ppm": float(1 / np.sqrt(w.sum())), "n_sectors": len(v)}
    save(tic, tag, {"control_planet": control_planet(tic) if control else None, "P": P, "t0": t0, "dur_h": dur * 24, "sectors": res, "combined": comb, "aperture_depths": apc,
                           "note": "offsets in arcsec (dRA*cos(dec), dDec); sigma from 200 noise realisations of the difference image"})


# ------------------------------------------------------------------ 3. Gaia DR3
def step_gaia(tic, radius=120.0):
    from astroquery.gaia import Gaia
    from common import retry
    c = CANDS[tic]
    st = c["rep"]["star"]
    depth = c["depth_ppm"] * 1e-6
    q = f"""SELECT source_id, ra, dec, phot_g_mean_mag AS g, bp_rp, ruwe, parallax, parallax_over_error, pmra, pmdec,
            non_single_star, phot_variable_flag, ipd_frac_multi_peak, ipd_gof_harmonic_amplitude,
            DISTANCE(POINT({st['ra']},{st['dec']}), POINT(ra,dec))*3600 AS sep
            FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({st['ra']},{st['dec']},{radius / 3600})) ORDER BY sep"""
    r = retry(lambda: Gaia.launch_job(q).get_results(), "Gaia cone", log=log).to_pandas()
    gid = gaia_dr3_id(tic)
    tgt = r[r["source_id"] == gid].iloc[0] if gid is not None and (r["source_id"] == gid).any() else r.iloc[0]
    nbs = []
    for _, n in r.iterrows():
        if n["source_id"] == tgt["source_id"] or not np.isfinite(n["g"]):
            continue
        dG = float(n["g"] - tgt["g"])
        fr = 10 ** (-0.4 * dG)
        need = depth * (1 + fr) / fr  # eclipse depth the neighbour itself must have (all its flux in the aperture)
        nbs.append({"source_id": int(n["source_id"]), "ra": float(n["ra"]), "dec": float(n["dec"]), "sep_arcsec": float(n["sep"]),
                    "G": float(n["g"]), "dG": dG, "required_eclipse_depth": float(need), "able_to_mimic": bool(need <= 1.0),
                    "ruwe": float(n["ruwe"]) if np.isfinite(n["ruwe"]) else None,
                    "parallax": float(n["parallax"]) if np.isfinite(n["parallax"]) else None})
    able = [n for n in nbs if n["able_to_mimic"]]
    ebs = {}
    try:
        ebs = {k: v for k, v in db().gaia_eb([int(tgt["source_id"])] + [n["source_id"] for n in able]).items() if v}
    except Exception as e:
        ebs = {"error": str(e)[:200]}
    out = {"radius_arcsec": radius, "target": {"source_id": int(tgt["source_id"]), "G": float(tgt["g"]), "bp_rp": float(tgt["bp_rp"]),
                                               "ruwe": float(tgt["ruwe"]), "parallax": float(tgt["parallax"]),
                                               "non_single_star": int(tgt["non_single_star"]), "phot_variable_flag": str(tgt["phot_variable_flag"]),
                                               "ipd_frac_multi_peak": int(tgt["ipd_frac_multi_peak"]),
                                               "ipd_gof_harmonic_amplitude": float(tgt["ipd_gof_harmonic_amplitude"])},
           "n_sources_in_radius": int(len(r) - 1), "n_able_to_mimic": len(able), "depth_ppm_used": c["depth_ppm"],
           "max_dG_able": float(-2.5 * np.log10(depth / (1 - depth))), "gaia_dr3_eb": ebs, "neighbours": nbs}
    save(tic, "gaia", out)


# ------------------------------------------------------------------ 4. independent pipelines per sector
def _hlsp(uri, prov):
    import lcio
    r = requests.get(lcio.DL + uri, timeout=180)
    r.raise_for_status()
    return lcio._read(r.content, prov)


def step_pipelines(tic):
    import lcio
    import search
    from vet import box_depth
    c = CANDS[tic]
    P, t0, dur = c["P"], c["t0"], c["dur_h"] / 24
    d = prep(tic)
    kn = known(tic)
    spoc = {}
    for s in np.unique(d["s"]):
        k = d["s"] == s
        dd, de, n = box_depth(d["t"], d["f"], d["e"], t0, P, dur, sel=k)
        if np.isfinite(dd):
            spoc[int(s)] = {"depth_ppm": dd * 1e6, "err_ppm": de * 1e6, "n_in": n}
    prods = lcio.list_products([tic], "ffi")[tic]
    rows, stacks = [], {}
    for sec, prov, uri, exp in sorted(prods):
        rec = {"sector": int(sec), "pipeline": prov, "cadence_s": exp}
        try:
            res = _hlsp(uri, prov)
            if res is None:
                rec["error"] = "fewer than 50 good points"
                rows.append(rec)
                continue
            t, f, e, _ = res
            m = ~search.known_mask(t, kn)
            t, f, e = t[m], f[m], e[m]
            fl = flatten(t, f, dur)
            ok = np.isfinite(fl)
            t, fl, e = t[ok], fl[ok], e[ok]
            mad = 1.4826 * np.median(np.abs(fl - 1))
            ok = (fl < 1 + 3 * mad) & (fl > 1 - 20 * mad)
            t, fl, e = t[ok], fl[ok], e[ok]
            ntr = len({int(np.round((x - t0) / P)) for x in t[np.abs(ph(t, t0, P)) < 0.4 * dur]})
            if ntr == 0:
                continue  # no transit in this sector's data
            dd, de, nin = box_depth(t, fl, e, t0, P, dur)
            rec.update(n_transits=ntr, depth_ppm=dd * 1e6, err_ppm=de * 1e6, snr=dd / de if de > 0 else np.nan)
            sp = spoc.get(int(sec))
            if sp:
                rec["spoc2min_depth_ppm"], rec["spoc2min_err_ppm"] = sp["depth_ppm"], sp["err_ppm"]
                rec["diff_sigma"] = (rec["depth_ppm"] - sp["depth_ppm"]) / np.hypot(rec["err_ppm"], sp["err_ppm"])
            rec["recovered"] = bool(np.isfinite(dd) and dd / de >= 2 and (sp is None or abs(rec.get("diff_sigma", 0)) < 2))
            stacks.setdefault(prov, []).append((t, fl, e))
        except Exception as ex:
            rec["error"] = repr(ex)[:200]
        rows.append(rec)
    comb = {}
    for prov, parts in stacks.items():
        t = np.concatenate([p[0] for p in parts]); f = np.concatenate([p[1] for p in parts]); e = np.concatenate([p[2] for p in parts])
        dd, de, n = box_depth(t, f, e, t0, P, dur)
        comb[prov] = {"depth_ppm": dd * 1e6, "err_ppm": de * 1e6, "snr": dd / de, "n_sectors": len(parts)}
        # blind check: is P the strongest BLS peak within +-20% of P in this pipeline's data alone?
        try:
            from astropy.timeseries import BoxLeastSquares
            per = np.linspace(0.8 * P, 1.2 * P, 4000)
            bls = BoxLeastSquares(t, f, e).power(per, [0.5 * dur, dur], objective="snr")
            comb[prov]["bls_peak_period"] = float(per[np.argmax(bls.power)])
            comb[prov]["bls_peak_is_candidate"] = bool(abs(per[np.argmax(bls.power)] / P - 1) < 0.002)
        except Exception as ex:
            comb[prov]["bls_error"] = repr(ex)[:200]
    tsec = transit_sectors(d, c)
    per_sector = {s: [r["pipeline"] for r in rows if r["sector"] == s and r.get("recovered")] for s in tsec}
    save(tic, "pipelines", {"spoc2min_transit_sectors": tsec, "spoc2min_per_sector": spoc, "hlsp": rows, "combined": comb,
                            "recovered_per_spoc_sector": per_sector,
                            "criterion": "independent depth >= 2 sigma and within 2 sigma of the SPOC 2-min depth in the same sector"})



# ------------------------------------------------------------------ 5. TRICERATOPS with ExoFOP contrast curves
CONTRAST = {  # ExoFOP file id of the machine-readable curve closest to the TESS band (832 nm speckle)
    55092869: ("75471", "Gemini-N 'Alopeke 832 nm speckle, 2019-06-09"),
    306990399: ("962563", "Gemini-S Zorro 832 nm speckle, 2023-05-27"),
}


def contrast_file(tic):
    if tic not in CONTRAST:
        return None, None
    fid, desc = CONTRAST[tic]
    txt = requests.get(f"https://exofop.ipac.caltech.edu/tess/get_file.php?id={fid}", timeout=120).text
    rows = [l.split() for l in txt.splitlines() if l.strip() and not l.startswith("#")]
    rows = [r for r in rows if len(r) >= 4 and all(re.match(r"^-?[0-9.eE+-]+$", x) for x in r[:4])]
    p = os.path.join(out_dir(tic), f"contrast_{fid}.csv")
    with open(p, "w") as f:
        for r in rows:
            f.write(f"{float(r[2]):.4f},{float(r[3]):.4f}\n")  # annulus centre [arcsec], delta mag
    return p, desc


def step_tri(tic, n_runs=None):
    # TRI_N / TRI_TAG let several processes share the 20 runs (pooled afterwards from tri*.json)
    n_runs = n_runs or int(os.environ.get("TRI_N", 20))
    import tri
    c = CANDS[tic]
    d = prep(tic)
    cc, desc = contrast_file(tic)
    secs = transit_sectors(d, c)
    from common import retry
    # TessCut/MAST calls inside TRICERATOPS fail intermittently: retry the whole set-up, dropping the newest sector
    # if TRICERATOPS cannot place the star in it
    res, err = None, None
    for attempt in range(4):
        try:
            res = tri.run(tic, c["P"], c["t0"], c["dur_h"] / 24, c["depth_ppm"] * 1e-6, d["t"], d["f"], secs, n_runs=n_runs,
                          contrast_curve_file=cc, filt="TESS")
            break
        except IndexError as ex:
            err = ex
            secs = sorted(secs)[:-1] if len(secs) > 1 else secs
            log.warning(f"TIC {tic}: TRICERATOPS pix_coords mismatch, retrying with sectors {sorted(secs)[:4]}")
        except Exception as ex:
            err = ex
            log.warning(f"TIC {tic}: TRICERATOPS attempt {attempt + 1} failed: {ex!r}")
            import time
            time.sleep(60)
    if res is None:
        raise RuntimeError(f"TRICERATOPS failed 4 times: {err!r}")
    res["contrast_curve_desc"] = desc or "none: no machine-readable speckle/AO contrast curve on ExoFOP for this star"
    res["FPP_boosted_mean"] = tri.boosted(res["FPP_mean"])
    res["FPP_boosted_runs"] = [tri.boosted(r["FPP"]) for r in res["runs"]]
    res["boost_note"] = f"FPP/(FPP + B(1-FPP)), B={tri.BOOST_B:g} (Lissauer+2012, Kepler multis; indicative only)"
    save(tic, os.environ.get("TRI_TAG", "tri"), res)


# ------------------------------------------------------------------ 6. ephemeris with real errors + CTOI row
def _tc_fit(t, f, e, tc0, dur, depth, half):
    """Grid fit of one transit time with a trapezoid of fixed depth/duration; returns (tc, sigma) from delta-chi2 = 1."""
    grid = np.arange(tc0 - half, tc0 + half, 1 / 1440)
    sel = np.abs(t - tc0) < half + 1.5 * dur
    tt, ff, ee = t[sel], f[sel], e[sel]
    if (np.abs(tt - tc0) < 0.4 * dur).sum() < 5:
        return None
    ing = 0.15 * dur

    def model(tc):
        x = np.abs(tt - tc)
        m = np.clip((dur / 2 - x) / ing, 0, 1)
        return 1 - depth * m
    chi = np.array([np.sum(((ff - model(g)) / ee) ** 2) for g in grid])
    i = int(np.argmin(chi))
    if i in (0, len(grid) - 1):
        return None
    ok = chi <= chi[i] + 1
    lo, hi = grid[ok].min(), grid[ok].max()
    return float(grid[i]), float(max((hi - lo) / 2, 0.5 / 1440)), float(chi[i] / max(len(ff) - 1, 1))


def step_ctoi(tic):
    import pandas as pd
    c = CANDS[tic]
    P, t0, dur, depth = c["P"], c["t0"], c["dur_h"] / 24, c["depth_ppm"] * 1e-6
    d = prep(tic)
    t, f, e = d["t"], d["f"], d["e"]
    e = np.full(len(f), 1.4826 * np.median(np.abs(np.diff(f))) / np.sqrt(2))
    ep = np.unique(np.round((t[np.abs(ph(t, t0, P)) < 0.4 * dur] - t0) / P)).astype(int)
    rows = []
    for n in ep:
        r = _tc_fit(t, f, e, t0 + n * P, dur, depth, half=0.5 * dur)
        if r:
            rows.append({"epoch": int(n), "tc": r[0], "sig": r[1], "chi2r": r[2]})
    # older sectors without 2-min data: one stacked transit time per QLP sector (folded on the trial ephemeris)
    import lcio
    import search
    have = {int(x) for x in np.unique(d["s"])}
    for sec, prov, uri, exp in sorted(lcio.list_products([tic], "ffi")[tic]):
        if prov != "QLP" or sec in have:
            continue
        try:
            res = _hlsp(uri, prov)
            if res is None:
                continue
            th, fh, eh, _ = res
            m = ~search.known_mask(th, known(tic))
            th, fh = th[m], fh[m]
            fl = flatten(th, fh, dur)
            ok = np.isfinite(fl)
            th, fl = th[ok], fl[ok]
            n_mid = int(np.round((np.median(th) - t0) / P))
            tref = t0 + n_mid * P
            tf = tref + ph(th, tref, P)
            ef = np.full(len(fl), 1.4826 * np.median(np.abs(np.diff(fl))) / np.sqrt(2))
            r = _tc_fit(tf, fl, ef, tref, dur, depth, half=0.75 * dur)
            if r and np.abs(r[0] - tref) < 0.7 * dur:
                rows.append({"epoch": n_mid, "tc": r[0], "sig": r[1], "chi2r": r[2], "source": f"QLP S{sec} stacked"})
        except Exception as ex:
            log.warning(f"QLP S{sec} timing: {ex}")
    tt = pd.DataFrame(rows)
    out = {"n_timed": len(tt)}
    if len(tt) >= 2:
        nref = int(np.round(np.average(tt.epoch, weights=1 / tt.sig**2)))
        x = tt.epoch.values - nref
        w = 1 / tt.sig.values**2
        A = np.vstack([np.ones_like(x), x]).T
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        b = cov @ (A.T @ (w * tt.tc.values))
        resid = tt.tc.values - A @ b
        chi2r = float(np.sum(w * resid**2) / max(len(x) - 2, 1))
        cov *= max(chi2r, 1.0)  # inflate for TTV / underestimated errors
        out.update(T0_btjd=float(b[0]), T0_err=float(np.sqrt(cov[0, 0])), P=float(b[1]), P_err=float(np.sqrt(cov[1, 1])),
                   ref_epoch=nref, chi2r_linear=chi2r, oc_rms_min=float(np.std(resid) * 1440), transit_times=rows)
    tp = os.path.join(out_dir(tic), "tri.json")
    trr = json.load(open(tp)) if os.path.exists(tp) else {}
    out["FPP"] = trr.get("FPP_mean")
    r = c["rep"]
    if out.get("FPP") is not None and out["FPP"] < 0.05 and "P" in out:
        fit = r.get("fit", {}).get("prior", {})
        row = {"TIC ID": tic, "Transit Epoch (BJD)": round(out["T0_btjd"] + 2457000, 5), "Transit Epoch (BJD) err": round(out["T0_err"], 5),
               "Period (days)": round(out["P"], 6), "Period (days) Error": round(out["P_err"], 6),
               "Depth ppm": round(r["depth_ppm"]), "Depth ppm Error": round(r["depth_ppm"] / max(r.get("snr_box") or r["snr"], 1)),
               "Duration (hrs)": round(r["duration_h"], 2), "Duration (hrs) Error": round(0.1 * r["duration_h"], 2),
               "Planet Radius (R_Earth)": round(r["rp_rearth"], 2), "Planet Radius (R_Earth) Error": round(r["rp_err_rearth"] or 0, 2),
               "Insolation (Earth Flux)": round(r["insolation_earth"], 1), "Equilibrium Temp (K)": round(r["teq_k"]),
               "User Disposition": "PC",
               "Notes": (f"Additional signal on {c['name']}; TESS SPOC 2-min + independent HLSP recovery; "
                         f"TRICERATOPS FPP {trr['FPP_mean']:.3f}+-{trr['FPP_std']:.3f} (20 runs; {trr.get('contrast_curve_desc')}); "
                         f"multi-planet-boosted FPP {trr.get('FPP_boosted_mean', float('nan')):.4f}; b={fit.get('b', float('nan')):.2f}")}
        out["ctoi_row"] = row
    save(tic, "ctoi", out)



# ------------------------------------------------------------------ 2b. which star is the source? PSF fits to the difference image
def _gauss(shape, x0, y0, sig):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    g = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sig**2))
    return g / g.sum() if g.sum() > 0 else g


def step_srcfit(tic, control=False):
    """For each sector, fit the difference image with ONE Gaussian PSF placed at the target or at each Gaia neighbour
    able to mimic the depth (PSF width and a small WCS shift fitted on the out-of-transit image using every Gaia star
    in the stamp). chi2 summed over sectors; a neighbour is excluded when chi2(neighbour) - chi2(target) > 9."""
    import lightkurve as lk
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    import search
    c = CANDS[tic]
    P, t0, dur = c["P"], c["t0"], c["dur_h"] / 24
    d = prep(tic)
    secs = transit_sectors(d, c)
    st = c["rep"]["star"]
    kn = known(tic)
    if control:
        cp = control_planet(tic)
        P, t0, dur = cp["P"], cp["t0"], cp["dur_h"] / 24
        kn = [k for k in kn if not (np.isfinite(k["period"]) and abs(k["period"] / P - 1) < 0.01)]
    g = json.load(open(os.path.join(out_dir(tic), "gaia.json")))
    from astroquery.gaia import Gaia
    allstars = Gaia.launch_job(f"""SELECT source_id, ra, dec, phot_g_mean_mag AS g FROM gaiadr3.gaia_source
        WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({st['ra']},{st['dec']},{200 / 3600})) AND phot_g_mean_mag < {g['target']['G'] + 9}""").get_results().to_pandas()
    able = {n["source_id"]: n for n in g["neighbours"] if n["able_to_mimic"]}
    sr = lk.search_targetpixelfile(f"TIC {tic}", author="SPOC", exptime=120)
    spoc_secs = {int(str(sr.mission[i]).split()[-1]): i for i in range(len(sr))}
    chi = {}
    per_sector = []
    for sec in secs:
        if sec not in spoc_secs:
            continue
        try:
            tpf = sr[spoc_secs[sec]].download(quality_bitmask="default")
            img = tpf.flux.value.astype(float)
            t = tpf.time.value
            q = (tpf.quality == 0) & np.isfinite(t) & np.isfinite(img.reshape(len(img), -1)).all(1) & ~search.known_mask(t, kn)
            t, img = t[q], img[q]
            ep = np.unique(np.round((t[np.abs(ph(t, t0, P)) < 0.4 * dur] - t0) / P)).astype(int)
            r = _diff_image(t, img, ep, P, t0, dur)
            if r is None:
                continue
            oot, diff, noise, ntr = r
            xs, ys = tpf.wcs.world_to_pixel(SkyCoord(allstars["ra"].values * u.deg, allstars["dec"].values * u.deg))
            w = 10 ** (-0.4 * (allstars["g"].values - g["target"]["G"]))
            inside = (xs > -3) & (xs < oot.shape[1] + 2) & (ys > -3) & (ys < oot.shape[0] + 2)
            best = None
            for sig in np.arange(0.5, 1.61, 0.1):
                for dx in np.arange(-0.6, 0.61, 0.2):
                    for dy in np.arange(-0.6, 0.61, 0.2):
                        model = sum(wi * _gauss(oot.shape, xi + dx, yi + dy, sig) for xi, yi, wi in zip(xs[inside], ys[inside], w[inside]))
                        A = np.vstack([model.ravel(), np.ones(model.size)]).T
                        coef, *_ = np.linalg.lstsq(A, oot.ravel(), rcond=None)
                        res = np.sum((oot.ravel() - A @ coef) ** 2)
                        if best is None or res < best[0]:
                            best = (res, sig, dx, dy)
            _, sig, dx, dy = best
            tx, ty = [float(v) for v in tpf.wcs.world_to_pixel(SkyCoord(st["ra"] * u.deg, st["dec"] * u.deg))]
            yy, xx = np.mgrid[0:diff.shape[0], 0:diff.shape[1]]
            fitm = (np.hypot(xx - tx, yy - ty) <= 4) & np.isfinite(noise) & (noise > 0)
            hyp = {"target": (tx + dx, ty + dy)}
            for sid, n in able.items():
                x, y = tpf.wcs.world_to_pixel(SkyCoord(n["ra"] * u.deg, n["dec"] * u.deg))
                if -2 < x < diff.shape[1] + 1 and -2 < y < diff.shape[0] + 1:
                    hyp[str(sid)] = (float(x) + dx, float(y) + dy)
            rec = {"sector": sec, "n_transits": ntr, "psf_sigma_px": float(sig), "wcs_shift_px": [float(dx), float(dy)], "chi2": {}}
            for k, (x, y) in hyp.items():
                m = _gauss(diff.shape, x, y, sig)
                a = np.sum(m[fitm] * diff[fitm] / noise[fitm] ** 2) / np.sum(m[fitm] ** 2 / noise[fitm] ** 2)
                a = max(a, 0.0)
                rec["chi2"][k] = float(np.sum(((diff[fitm] - a * m[fitm]) / noise[fitm]) ** 2))
            rec["chi2_null"] = float(np.sum((diff[fitm] / noise[fitm]) ** 2))
            rec["n_pix"] = int(fitm.sum())
            per_sector.append(rec)
            for k, v in rec["chi2"].items():
                chi.setdefault(k, []).append((sec, v, rec["chi2"]["target"]))
        except Exception as ex:
            per_sector.append({"sector": sec, "error": repr(ex)[:200]})
    nsec = len([r for r in per_sector if "chi2" in r])
    tot_t = sum(r["chi2"]["target"] for r in per_sector if "chi2" in r)
    tot_null = sum(r["chi2_null"] for r in per_sector if "chi2" in r)
    summary = []
    for k, rows in chi.items():
        if k == "target":
            continue
        dchi = sum(v - vt for _, v, vt in rows)
        n = able[int(k)]
        summary.append({"source_id": int(k), "sep_arcsec": n["sep_arcsec"], "dG": n["dG"], "required_eclipse_depth": n["required_eclipse_depth"],
                        "n_sectors_in_stamp": len(rows), "dchi2_vs_target": float(dchi), "excluded_3sigma": bool(dchi > 9)})
    summary.sort(key=lambda x: x["dchi2_vs_target"])
    out = {"control_planet": control_planet(tic) if control else None, "n_sectors": nsec,
           "dchi2_null_minus_target": float(tot_null - tot_t), "neighbours": summary,
           "not_excluded": [x for x in summary if not x["excluded_3sigma"]],
           "neighbours_outside_all_stamps": [int(s_) for s_ in able if str(s_) not in chi], "sectors": per_sector}
    save(tic, "srcfit_control" if control else "srcfit", out)


def step_srcfit_control(tic):
    step_srcfit(tic, control=True)


if __name__ == "__main__":
    step = sys.argv[1]
    tics = [int(x) for x in sys.argv[2:]] or list(CANDS)
    for t in tics:
        globals()[f"step_{step}"](t)
