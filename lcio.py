"""Light-curve discovery + download into a compact per-star cache (cache/lc/<tic>_<kind>.npz).

kind = "spoc"  : SPOC 2-min PDCSAP (20-s FAST-LC only for sectors that lack 2-min)
kind = "ffi"   : per sector, first available of TESS-SPOC FFI > TGLC > QLP; tesscut aperture
                 photometry only when no HLSP exists for the star at all.
Each npz holds float64 time [BTJD], float32 flux (normalised per sector), flux_err, int16 sector,
plus per-sector metadata (source, cadence, momentum-dump times).
"""
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from astropy.io import fits

from common import LC_DIR, get_logger, retry

log = get_logger("lcio")
DL = "https://mast.stsci.edu/api/v0.1/Download/file?uri="
_session = requests.Session()
_session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32))
HLSP_ORDER = ["TESS-SPOC", "TGLC", "QLP"]


def cache_path(tic, kind):
    return os.path.join(LC_DIR, f"{int(tic)}_{kind}.npz")


# --------------------------------------------------------------------------- listing
def list_products(tics, kind, chunk=400):
    """{tic: [(sector, provenance, dataURI, exptime_s), ...]} for many stars with few MAST calls."""
    from astroquery.mast import Observations
    tics = [str(int(t)) for t in tics]
    out = {int(t): [] for t in tics}

    def one(ch):
        if kind == "spoc":
            return retry(lambda: Observations.query_criteria(obs_collection="TESS", dataproduct_type="timeseries",
                                                             target_name=ch), "MAST list", log=log)
        return retry(lambda: Observations.query_criteria(obs_collection="HLSP", provenance_name=HLSP_ORDER,
                                                         target_name=ch), "MAST HLSP list", log=log)

    chunks = [tics[i:i + chunk] for i in range(0, len(tics), chunk)]
    with ThreadPoolExecutor(8) as ex:
        for obs in ex.map(one, chunks):
            for r in obs:
                uri = str(r["dataURL"])
                if kind == "spoc" and not (uri.endswith("s_lc.fits") or uri.endswith("fast-lc.fits")):
                    continue
                if kind == "ffi" and not uri.endswith("lc.fits"):  # skip DV reports / multi-sector products
                    continue
                try:
                    tic = int(str(r["target_name"]).replace("TIC", "").strip())
                except ValueError:
                    continue
                if tic in out:
                    prov = "SPOC" if kind == "spoc" else str(r["provenance_name"])
                    out[tic].append((int(r["sequence_number"]), prov, uri, float(r["t_exptime"])))
    return out


def choose(products, kind):
    """One product per sector: SPOC 2-min over 20-s; for FFI, TESS-SPOC > TGLC > QLP."""
    best = {}
    for sec, prov, uri, exp in products:
        rank = (0 if exp > 60 else 1) if kind == "spoc" else HLSP_ORDER.index(prov)
        if sec not in best or rank < best[sec][0]:
            best[sec] = (rank, prov, uri, exp)
    return {s: v[1:] for s, v in sorted(best.items())}


# --------------------------------------------------------------------------- reading
def _read(content, prov):
    with fits.open(io.BytesIO(content), memmap=False) as f:
        d = f[1].data
        if prov in ("SPOC", "TESS-SPOC"):
            t, fl, fe, q = d["TIME"], d["PDCSAP_FLUX"], d["PDCSAP_FLUX_ERR"], d["QUALITY"]
            good = q == 0
            dumps = np.asarray(t[(q & 32) > 0])  # reaction-wheel desaturation
        elif prov == "QLP":
            col = "KSPSAP_FLUX" if "KSPSAP_FLUX" in d.columns.names else "DET_FLUX"  # renamed in newer QLP releases
            t, fl, fe, q = d["TIME"], d[col], d[col + "_ERR"], d["QUALITY"]
            good = q == 0
            dumps = np.asarray(t[(q & 32) > 0])
        elif prov == "TGLC":
            t, fl, q = d["time"], d["cal_aper_flux"], d["TESS_flags"]
            good = (q == 0) & (d["TGLC_flags"] == 0)
            fe = np.full(len(t), np.nan)
            dumps = np.asarray(t[(q & 32) > 0])
        else:
            raise ValueError(prov)
        t, fl, fe = np.asarray(t, float), np.asarray(fl, float), np.asarray(fe, float)
    m = good & np.isfinite(t) & np.isfinite(fl) & (fl > 0)
    t, fl, fe = t[m], fl[m], fe[m]
    if len(t) < 50:
        return None
    med = np.nanmedian(fl)
    fl, fe = fl / med, fe / med
    if not np.isfinite(fe).any():  # TGLC: no per-point errors -> robust point-to-point scatter
        fe = np.full(len(fl), 1.4826 * np.nanmedian(np.abs(np.diff(fl))) / np.sqrt(2))
    fe = np.where(np.isfinite(fe), fe, np.nanmedian(fe))
    return t, fl, fe, dumps


def fetch_star(tic, sectors, kind, force=False):
    """Download chosen products for one star and write the npz. Returns path or None."""
    path = cache_path(tic, kind)
    if os.path.exists(path) and not force:
        return path
    T, F, E, S, meta = [], [], [], [], {}
    for sec, (prov, uri, exp) in sectors.items():
        try:
            r = retry(lambda: _session.get(DL + uri, timeout=120), f"TIC {tic} s{sec}", n=3, wait=3, log=log)
            r.raise_for_status()
            res = _read(r.content, prov)
        except Exception as e:
            log.warning(f"TIC {tic} sector {sec} {prov}: {e}")
            meta[str(sec)] = {"source": prov, "error": str(e)[:200]}
            continue
        if res is None:
            continue
        t, fl, fe, dumps = res
        T.append(t), F.append(fl), E.append(fe), S.append(np.full(len(t), sec, np.int16))
        meta[str(sec)] = {"source": prov, "exptime": exp, "tmin": float(t.min()), "tmax": float(t.max()),
                          "dumps": [float(x) for x in dumps]}
    if not T:
        np.savez_compressed(path, time=np.array([]), flux=np.array([]), flux_err=np.array([]),
                            sector=np.array([], np.int16), meta=json.dumps(meta))
        return path
    np.savez_compressed(path, time=np.concatenate(T), flux=np.concatenate(F).astype(np.float32),
                        flux_err=np.concatenate(E).astype(np.float32), sector=np.concatenate(S),
                        meta=json.dumps(meta))
    return path


def tesscut_star(tic, ra, dec, sectors=None, size=11):
    """Fallback: simple-aperture photometry on TESScut FFI cutouts (only if no HLSP at all)."""
    import lightkurve as lk
    path = cache_path(tic, "ffi")
    T, F, E, S, meta = [], [], [], [], {}
    res = retry(lambda: lk.search_tesscut(f"{ra} {dec}"), f"tesscut search {tic}", log=log)
    for i in range(len(res)):
        try:
            tpf = retry(lambda: res[i].download(cutout_size=size), f"tesscut {tic}", log=log)
            ap = tpf.create_threshold_mask(threshold=3, reference_pixel="center")
            bk = ~tpf.create_threshold_mask(threshold=0.001, reference_pixel=None)
            lc = tpf.to_lightcurve(aperture_mask=ap)
            bkg = np.nanmedian(tpf.flux.value[:, bk], axis=1) * ap.sum()
            fl = lc.flux.value - bkg
            q = tpf.quality
            m = (q == 0) & np.isfinite(fl) & (fl > 0)
            t, fl = lc.time.value[m], fl[m] / np.nanmedian(fl[m])
            fe = np.full(len(fl), 1.4826 * np.nanmedian(np.abs(np.diff(fl))) / np.sqrt(2))
            sec = int(tpf.sector)
            T.append(t), F.append(fl), E.append(fe), S.append(np.full(len(t), sec, np.int16))
            meta[str(sec)] = {"source": "TESSCUT-SAP", "tmin": float(t.min()), "tmax": float(t.max()),
                              "dumps": [float(x) for x in lc.time.value[(q & 32) > 0]]}
        except Exception as e:
            log.warning(f"tesscut TIC {tic}: {e}")
    if T:
        np.savez_compressed(path, time=np.concatenate(T), flux=np.concatenate(F).astype(np.float32),
                            flux_err=np.concatenate(E).astype(np.float32), sector=np.concatenate(S),
                            meta=json.dumps(meta))
        return path
    return None


def load(tic, kind):
    z = np.load(cache_path(tic, kind), allow_pickle=False)
    return {"time": z["time"], "flux": z["flux"].astype(float), "flux_err": z["flux_err"].astype(float),
            "sector": z["sector"], "meta": json.loads(str(z["meta"]))}


def fetch_many(tic_to_sectors, kind, workers=12, on_done=None):
    """Parallel downloads (threads). on_done(tic, path) is called as each star finishes."""
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_star, tic, secs, kind): tic for tic, secs in tic_to_sectors.items()}
        for f in as_completed(futs):
            tic = futs[f]
            try:
                p = f.result()
            except Exception as e:
                log.warning(f"TIC {tic}: download failed: {e}")
                p = None
            if on_done:
                on_done(tic, p)
