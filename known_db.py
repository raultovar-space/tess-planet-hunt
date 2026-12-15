"""'Already known' database: TOIs, CTOIs, confirmed planets, TESS EBs (Prsa+2022),
Gaia DR3 eclipsing binaries (queried per source and cached).

    from known_db import KnownDB
    db = KnownDB.load()                 # refreshes caches older than 7 days, runs HARD CHECKS
    db.is_known(tic, period, t0)        # -> ("KNOWN" | "KNOWN_STAR" | "NEW", reason)

All epochs are handled internally in BTJD (BJD_TDB - 2457000).
"""
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

from common import KNOWN_DIR, get_logger, retry

log = get_logger("known_db")
MAX_AGE_S = 7 * 86400
MIN_ROWS = {"toi": 7000, "pscomppars": 5500, "ctoi": 1000, "tess_ebs_prsa2022": 4000}
ALIASES = (1.0, 0.5, 2.0, 1 / 3, 3.0)
# same-star rule (Hunt A): a signal is known if it matches ANY of the star's entries at any low-order alias
STAR_ALIASES = tuple(sorted({p / q for p in range(1, 6) for q in range(1, 6)}))
BLEND_RADIUS_ARCSEC = 126.0  # ~6 TESS pixels: a known signal on a neighbour shows up here too

URLS = {
    "toi": "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv",
    "ctoi": "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv",
}
PS_QUERY = ("select pl_name,hostname,tic_id,gaia_dr3_id,ra,dec,pl_orbper,pl_tranmid,pl_trandur,pl_rade,"
            "sy_tmag,disc_facility,tran_flag from pscomppars")


class KnownDBError(RuntimeError):
    pass


def _path(name):
    return os.path.join(KNOWN_DIR, f"{name}.csv")


def _fresh(name):
    p = _path(name)
    if name == "tess_ebs_prsa2022" and os.path.exists(p):  # fixed published catalog: the cached copy never goes stale
        return True
    return os.path.exists(p) and time.time() - os.path.getmtime(p) < MAX_AGE_S


def _save_checked(name, text):
    df = pd.read_csv(io.StringIO(text), low_memory=False)
    if len(df) < MIN_ROWS[name]:
        raise KnownDBError(f"{name}: downloaded only {len(df)} rows (need >= {MIN_ROWS[name]}); first bytes: {text[:200]!r}")
    tmp = _path(name) + ".tmp"
    open(tmp, "w").write(text)
    os.replace(tmp, _path(name))  # never overwrite a good cache with a bad download
    log.info(f"{name}: {len(df)} rows saved")


def _download_http(name):
    r = requests.get(URLS[name], timeout=300)
    r.raise_for_status()
    _save_checked(name, r.text)


def _download_ps():
    r = requests.get("https://exoplanetarchive.ipac.caltech.edu/TAP/sync",
                     params={"query": PS_QUERY, "format": "csv"}, timeout=600)
    r.raise_for_status()
    _save_checked("pscomppars", r.text)


def _download_ebs():
    from astroquery.vizier import Vizier
    t = Vizier(row_limit=-1, columns=["TIC", "RAJ2000", "DEJ2000", "BJD0", "Per", "Wp-pf", "Morph"]).get_catalogs(
        "J/ApJS/258/16/tess-ebs")[0]
    buf = io.StringIO()
    t.to_pandas().to_csv(buf, index=False)
    _save_checked("tess_ebs_prsa2022", buf.getvalue())


def refresh(force=False):
    jobs = {"toi": lambda: _download_http("toi"), "ctoi": lambda: _download_http("ctoi"),
            "pscomppars": _download_ps, "tess_ebs_prsa2022": _download_ebs}
    for name, fn in jobs.items():
        if not force and _fresh(name):
            continue
        try:
            retry(fn, f"download {name}", n=4, wait=20, log=log)
        except Exception as e:
            if os.path.exists(_path(name)):
                age = (time.time() - os.path.getmtime(_path(name))) / 86400
                log.error(f"{name}: refresh failed ({e}); using cached copy {age:.1f} d old")
            else:
                raise KnownDBError(f"{name}: download failed and no cache exists: {e}") from e


def _hms_to_deg(ra, dec):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(ra, dec, unit=(u.hourangle, u.deg))
    return c.ra.deg, c.dec.deg


def _btjd(x):
    x = pd.to_numeric(x, errors="coerce")
    return np.where(x > 2.4e6, x - 2457000.0, np.where(x > 5e4, x + 2400000.0 - 2457000.0, x))


class KnownDB:
    def __init__(self, entries):
        self.e = entries.reset_index(drop=True)
        self.by_tic = {int(k): g for k, g in self.e.groupby("tic")}
        ok = np.isfinite(self.e["ra"]) & np.isfinite(self.e["dec"])
        self._pos = self.e[ok]
        ra, dec = np.radians(self._pos["ra"].values), np.radians(self._pos["dec"].values)
        self._xyz = np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
        self._gaia_eb_cache = os.path.join(KNOWN_DIR, "gaia_dr3_eb_cache.json")

    # ------------------------------------------------------------------ build
    @classmethod
    def load(cls, force_refresh=False, run_checks=True):
        refresh(force_refresh)
        for name, n in MIN_ROWS.items():
            if not os.path.exists(_path(name)):
                raise KnownDBError(f"{name}: no cached table")
        toi = pd.read_csv(_path("toi"), low_memory=False)
        ctoi = pd.read_csv(_path("ctoi"), low_memory=False)
        ps = pd.read_csv(_path("pscomppars"), low_memory=False)
        eb = pd.read_csv(_path("tess_ebs_prsa2022"), low_memory=False)
        counts = {"toi": len(toi), "ctoi": len(ctoi), "pscomppars": len(ps), "tess_ebs_prsa2022": len(eb)}
        for name, n in MIN_ROWS.items():
            if counts[name] < n:
                raise KnownDBError(f"HARD CHECK FAILED: {name} has {counts[name]} rows (< {n})")

        ra, dec = _hms_to_deg(toi["RA"].values, toi["Dec"].values)
        parts = [
            pd.DataFrame({"tic": toi["TIC ID"], "name": "TOI-" + toi["TOI"].astype(str), "source": "TOI",
                          "disp": toi["TFOPWG Disposition"].fillna(toi["TESS Disposition"]).fillna(""),
                          "period": pd.to_numeric(toi["Period (days)"], errors="coerce"),
                          "per_err": pd.to_numeric(toi["Period (days) err"], errors="coerce"),
                          "t0": _btjd(toi["Epoch (BJD)"]), "t0_err": pd.to_numeric(toi["Epoch (BJD) err"], errors="coerce"),
                          "dur_h": pd.to_numeric(toi["Duration (hours)"], errors="coerce"),
                          "ra": ra, "dec": dec, "tmag": toi["TESS Mag"]}),
            pd.DataFrame({"tic": ctoi["TIC ID"], "name": "CTOI-" + ctoi["CTOI"].astype(str), "source": "CTOI",
                          "disp": ctoi["User Disposition"].fillna(""),
                          "period": pd.to_numeric(ctoi["Period (days)"], errors="coerce"),
                          "per_err": pd.to_numeric(ctoi["Period (days) Error"], errors="coerce"),
                          "t0_err": pd.to_numeric(ctoi["Transit Epoch (BJD) err"], errors="coerce"),
                          "t0": _btjd(ctoi["Transit Epoch (BJD)"]), "dur_h": pd.to_numeric(ctoi["Duration (hrs)"], errors="coerce"),
                          "ra": pd.to_numeric(ctoi["RA"], errors="coerce"), "dec": pd.to_numeric(ctoi["Dec"], errors="coerce"),
                          "tmag": ctoi["TESS Mag"]}),
            pd.DataFrame({"tic": pd.to_numeric(ps["tic_id"].astype(str).str.replace("TIC ", ""), errors="coerce"),
                          "name": ps["pl_name"], "source": "PS", "disp": "CONFIRMED",
                          "period": ps["pl_orbper"], "t0": _btjd(ps["pl_tranmid"]), "dur_h": ps["pl_trandur"],
                          "ra": ps["ra"], "dec": ps["dec"], "tmag": ps["sy_tmag"],
                          "disc_facility": ps["disc_facility"]}),
            pd.DataFrame({"tic": eb["TIC"], "name": "TESS-EB-" + eb["TIC"].astype(str), "source": "EB_PRSA2022",
                          "disp": "EB", "period": eb["Per"], "t0": _btjd(eb["BJD0"]),
                          "dur_h": pd.to_numeric(eb.get("Wp-pf"), errors="coerce") * eb["Per"] * 24,
                          "ra": eb["RAJ2000"], "dec": eb["DEJ2000"], "tmag": np.nan}),
        ]
        e = pd.concat(parts, ignore_index=True)
        ov_path = os.path.join(os.path.dirname(KNOWN_DIR), "..", "state", "known_overrides.json")
        if os.path.exists(ov_path):
            for name, o in json.load(open(ov_path)).items():
                if name.startswith("_"):
                    continue
                m = e["name"] == name
                e.loc[m, "period"] = o["period"]
                e.loc[m, "t0"] = o["t0_bjd"] - 2457000.0
                e.loc[m, "source"] = e.loc[m, "source"] + "+override"
                log.info(f"ephemeris override for {name}: P={o['period']} T0={o['t0_bjd']} ({o.get('source')})")
        e = e[np.isfinite(pd.to_numeric(e["tic"], errors="coerce"))]
        e["tic"] = e["tic"].astype(np.int64)
        db = cls(e)
        db.counts = counts
        log.info(f"known DB: {counts}; {len(e)} entries on {len(db.by_tic)} stars")
        if run_checks:
            db.sanity_checks()
        return db

    def sanity_checks(self):
        tests = [(390651552, "GJ 486 b"), (354518617, "TOI-2540.01")]
        for tic, label in tests:
            g = self.by_tic.get(tic)
            if g is None or not np.isfinite(g["period"]).any():
                raise KnownDBError(f"HARD CHECK FAILED: {label} (TIC {tic}) not in the known DB")
            row = g[np.isfinite(g["period"]) & np.isfinite(g["t0"])].iloc[0]
            status, why = self.is_known(tic, float(row["period"]), float(row["t0"]))
            if status != "KNOWN":
                raise KnownDBError(f"HARD CHECK FAILED: {label} (TIC {tic}) flagged {status}: {why}")
            log.info(f"sanity OK: {label} (TIC {tic}) -> KNOWN ({why})")
        # a random period on a known star must be KNOWN_STAR, not KNOWN
        s, _ = self.is_known(354518617, 7.77777, 1500.0)
        if s != "KNOWN_STAR":
            raise KnownDBError(f"HARD CHECK FAILED: unrelated signal on TOI-2540 returned {s}")

    # ------------------------------------------------------------------ query
    @staticmethod
    def _match(P, t0, dur_d, row, aliases=ALIASES):
        """Period (with aliases) within 1% AND epoch within 2 durations. Returns reason or None."""
        pe, te = row["period"], row["t0"]
        de = row["dur_h"] / 24 if np.isfinite(row["dur_h"]) and row["dur_h"] > 0 else None
        tol = 2 * max(d for d in (dur_d, de, 2 / 24) if d is not None)
        if not np.isfinite(pe) or pe <= 0:
            # single-transit entry: known if one of our transits lands on it
            if np.isfinite(te) and np.isfinite(t0):
                ph = (te - t0 + 0.5 * P) % P - 0.5 * P
                if abs(ph) < tol:
                    return f"single-transit entry {row['name']} at our ephemeris"
            return None
        for f in aliases:
            if abs(P - f * pe) / (f * pe) < 0.01:
                ps = min(P, f * pe)
                if not np.isfinite(te) or not np.isfinite(t0):
                    return f"period match to {row['name']} (x{f:.2g}; no epoch to compare)"
                ph = (t0 - te + 0.5 * ps) % ps - 0.5 * ps
                if abs(ph) < tol:
                    return f"P/t0 match to {row['name']} ({row['source']}, P={pe:.5f}, alias x{f:.2g})"
                # conservative: a 1% period match with a drifted epoch is still treated as known
                return f"period match to {row['name']} (x{f:.2g}) but epoch offset {ph * 24:.1f} h"
        return None

    def is_known(self, tic, period, t0, dur_h=None, ra=None, dec=None):
        """KNOWN / KNOWN_STAR / NEW for a signal (period [d], t0 [BTJD or BJD])."""
        t0 = float(_btjd(pd.Series([t0]))[0])
        dur_d = dur_h / 24 if dur_h else None
        tic = int(tic)
        g = self.by_tic.get(tic)
        if g is not None:
            for _, row in g.iterrows():
                why = self._match(period, t0, dur_d, row, STAR_ALIASES)
                if why:
                    return "KNOWN", why
        # blends: the same signal known on a neighbour
        if ra is not None and dec is not None and len(self._xyz):
            v = np.array([np.cos(np.radians(dec)) * np.cos(np.radians(ra)),
                          np.cos(np.radians(dec)) * np.sin(np.radians(ra)), np.sin(np.radians(dec))])
            sep = np.degrees(np.arccos(np.clip(self._xyz @ v, -1, 1))) * 3600
            for i in np.where(sep < BLEND_RADIUS_ARCSEC)[0]:
                row = self._pos.iloc[i]
                if int(row["tic"]) == tic:
                    continue
                why = self._match(period, t0, dur_d, row)
                if why:
                    return "KNOWN", f"blend: {why} on TIC {int(row['tic'])} at {sep[i]:.0f}\""
        if g is not None:
            return "KNOWN_STAR", "star has " + ", ".join(sorted(set(g["name"].astype(str))))[:300]
        return "NEW", "no entry for this star"

    def entries(self, tic):
        g = self.by_tic.get(int(tic))
        return [] if g is None else g.to_dict("records")

    # ------------------------------------------------------------ Gaia DR3 EBs
    def gaia_eb(self, source_ids):
        """Gaia DR3 vari_eclipsing_binary rows for the given source ids (cached per id)."""
        cache = json.load(open(self._gaia_eb_cache)) if os.path.exists(self._gaia_eb_cache) else {}
        todo = [int(s) for s in source_ids if str(int(s)) not in cache]
        if todo:
            from astroquery.gaia import Gaia
            for i in range(0, len(todo), 2000):
                chunk = todo[i:i + 2000]
                q = ("select source_id, frequency, global_ranking, model_type from gaiadr3.vari_eclipsing_binary "
                     f"where source_id in ({','.join(map(str, chunk))})")
                res = retry(lambda: Gaia.launch_job(q).get_results(), "Gaia EB query", log=log)
                found = {int(r["source_id"]): {"period": 1 / float(r["frequency"]) if r["frequency"] else None,
                                               "ranking": float(r["global_ranking"]), "model": str(r["model_type"])}
                         for r in res}
                for s in chunk:
                    cache[str(s)] = found.get(s)
            json.dump(cache, open(self._gaia_eb_cache, "w"))
        return {int(s): cache.get(str(int(s))) for s in source_ids}


if __name__ == "__main__":
    try:
        db = KnownDB.load(force_refresh="--force" in sys.argv)
    except KnownDBError as e:
        log.error(str(e))
        sys.exit(2)
    print("counts:", db.counts)
    for tic, P, t0 in [(390651552, 1.467119, 2458931.15935), (354518617, 12.7187255, 2458480.943804),
                       (354518617, 22.08, 2459223.1456), (354518617, 5.123, 2459000.0), (1, 3.0, 2459000.0)]:
        print(tic, P, db.is_known(tic, P, t0))
