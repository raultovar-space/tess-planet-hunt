"""Target lists for the hunts (cached in state/targets_*.json)."""
import json
import os

import numpy as np

from common import STATE_DIR, get_logger

log = get_logger("targets")


def hunt_a(db):
    p = os.path.join(STATE_DIR, "targets_A.json")
    if os.path.exists(p):
        return json.load(open(p))
    e = db.e
    toi = e[(e.source == "TOI") & e.disp.isin(["PC", "APC", "KP", "CP"]) & (e.tmag < 13)]
    ps = e[(e.source == "PS") & e.disc_facility.astype(str).str.contains("TESS") & (e.tmag < 13)]
    tics = sorted(set(toi.tic.astype(int)) | set(ps.tic.astype(int)))
    json.dump(tics, open(p, "w"))
    log.info(f"Hunt A: {len(tics)} targets")
    return tics


def hunt_b(db):
    """TIC M dwarfs: Teff<4000, R<0.6, 11<Tmag<15, plx>10 mas; not a TOI/CTOI host."""
    import pandas as pd
    from astroquery.mast import Catalogs

    from common import retry
    p = os.path.join(STATE_DIR, "targets_B.csv")
    if os.path.exists(p):
        return pd.read_csv(p)
    parts = []
    for d0 in range(-90, 90, 10):  # declination strips keep each MAST query small
        t = retry(lambda: Catalogs.query_criteria(catalog="Tic", Teff=[2000, 3999.99], rad=[0.05, 0.5999], Tmag=[11.0001, 14.9999],
                                                  plx=[10.0001, 2000], dec=[d0, d0 + 10], objType="STAR"),
                  f"TIC strip {d0}", log=log, n=4, wait=20)
        df = t.to_pandas()[["ID", "ra", "dec", "Tmag", "Teff", "rad", "mass", "plx", "e_plx", "d", "GAIA", "lumclass", "disposition"]]
        log.info(f"dec {d0:+d}..{d0 + 10:+d}: {len(df)} stars")
        parts.append(df)
    df = pd.concat(parts).drop_duplicates("ID")
    df = df[(df["disposition"].isna()) | (~df["disposition"].astype(str).isin(["ARTIFACT", "DUPLICATE", "SPLIT"]))]
    hosts = set(db.e[db.e.source.isin(["TOI", "CTOI"])].tic.astype(int))
    df["ID"] = df["ID"].astype(int)
    df = df[~df["ID"].isin(hosts)]
    df = df.sort_values("Tmag").reset_index(drop=True)  # brightest first: best chance of detecting small planets
    df.to_csv(p, index=False)
    log.info(f"Hunt B: {len(df)} targets after removing TOI/CTOI hosts")
    return df
