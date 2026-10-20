"""TIC v8.2 stellar parameters, fetched in bulk and cached (cache/tic_params.csv)."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from common import CACHE, get_logger, retry

log = get_logger("stellar")
PATH = os.path.join(CACHE, "tic_params.csv")
COLS = ["ID", "ra", "dec", "Tmag", "Teff", "e_Teff", "logg", "rad", "e_rad", "mass", "e_mass", "rho", "e_rho",
        "plx", "e_plx", "d", "GAIA", "contratio", "lumclass", "objType", "disposition"]


def _query(ids):
    from astroquery.mast import Catalogs
    t = retry(lambda: Catalogs.query_criteria(catalog="Tic", ID=[int(i) for i in ids]), "TIC query", log=log)
    return t.to_pandas()[[c for c in COLS if c in t.colnames]]


def get(tics):
    tics = [int(t) for t in tics]
    have = pd.read_csv(PATH) if os.path.exists(PATH) else pd.DataFrame(columns=COLS)
    todo = sorted(set(tics) - set(have["ID"].astype(int)))
    if todo:
        chunks = [todo[i:i + 500] for i in range(0, len(todo), 500)]
        with ThreadPoolExecutor(6) as ex:
            new = list(ex.map(_query, chunks))
        have = pd.concat([have] + new, ignore_index=True).drop_duplicates("ID")
        have.to_csv(PATH, index=False)
        log.info(f"TIC params: +{len(todo)} stars (cache {len(have)})")
    have = have.set_index(have["ID"].astype(int))
    return have.loc[[t for t in tics if t in have.index]]


def star_dict(row):
    """Sane defaults for missing values (main-sequence relations from Teff)."""
    def f(k, default):
        v = row.get(k, np.nan)
        return float(v) if v is not None and np.isfinite(float(v)) else default
    R = f("rad", 1.0)
    # R~M only holds on the main sequence; for evolved stars without a TIC mass use log g if present,
    # else a generic subgiant mass with a wide error
    logg = f("logg", np.nan)
    if np.isfinite(f("mass", np.nan)):
        M = f("mass", R)
    elif np.isfinite(logg):
        M = 10 ** (logg - 4.438) * R**2
    elif R > 1.5:
        M = 1.3
    else:
        M = R
    rho = f("rho", M / R**3)  # solar units
    return {"R": R, "eR": f("e_rad", 0.1 * R), "M": M, "eM": f("e_mass", 0.15 * M if np.isfinite(f("mass", np.nan)) else 0.3 * M), "rho": rho,
            "erho": f("e_rho", 0.3 * rho), "Teff": f("Teff", 5500), "Tmag": f("Tmag", 12), "logg": f("logg", 4.4),
            "ra": f("ra", np.nan), "dec": f("dec", np.nan), "plx": f("plx", np.nan), "d": f("d", np.nan),
            "gaia": int(row["GAIA"]) if "GAIA" in row and pd.notna(row["GAIA"]) else None,
            "contratio": f("contratio", 0.0)}


def ld_quadratic(teff):
    """Rough TESS-band quadratic LD (Claret 2017, logg 4.5, [Fe/H]=0) interpolated in Teff."""
    T = np.array([3000, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000])
    u1 = np.array([0.20, 0.30, 0.45, 0.46, 0.42, 0.38, 0.33, 0.29, 0.25])
    u2 = np.array([0.40, 0.33, 0.20, 0.20, 0.22, 0.23, 0.24, 0.25, 0.26])
    return float(np.interp(teff, T, u1)), float(np.interp(teff, T, u2))
