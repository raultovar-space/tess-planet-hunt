"""Positive control for the tri.run wrapper: TOI-2540.01 (dedicated validation gave FPP 0.024 without contrast curves)."""
import json, os, socket
socket.setdefaulttimeout(300)
import numpy as np
import lcio, search, stellar, tri
from known_db import KnownDB
if __name__ == "__main__":
    tic, P, t0, dur, depth = 354518617, 12.7187255, 2458480.943804 - 2457000, 3.158 / 24, 1227e-6
    db = KnownDB.load(run_checks=False)
    star = stellar.star_dict(stellar.get([tic]).loc[tic])
    lc = lcio.load(tic, "spoc")
    known2 = [{"period": 22.0819969, "t0": 2459223.145597 - 2457000, "dur_h": 3.07}]  # mask only .02
    d = search.prepare(lc, known2, star, dict(search.CFG_A, bin_d=0))
    ph = (d["t"] - t0 + 0.5 * P) % P - 0.5 * P
    secs = sorted({int(s) for s in np.unique(d["s"][np.abs(ph) < dur])})
    res = tri.run(tic, P, t0, dur, depth, d["t"], d["f"], secs, n_runs=3)
    json.dump(res, open("state/tri_control_TOI2540.json", "w"), default=float)
    print("CONTROL TOI-2540.01:", res["FPP_mean"], res["NFPP_mean"], res["dominant_fp"], "sectors", res["sectors"])
