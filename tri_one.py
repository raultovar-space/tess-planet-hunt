"""TRICERATOPS (step 10) for one vetted survivor, in its own process so it can use several numba threads.
python tri_one.py <key>"""
import json
import os
import socket
import sys

socket.setdefaulttimeout(300)  # a hung TessCut/Gaia/MAST request becomes an error instead of blocking for hours

import numpy as np

import lcio
import search
import tri
from common import STATE_DIR
from known_db import KnownDB

if __name__ == "__main__":
    key = sys.argv[1]
    rep = json.load(open(os.path.join(STATE_DIR, "vet", f"{key}.json")))
    out = os.path.join(STATE_DIR, "tri", f"{key}.json")
    db = KnownDB.load(run_checks=False)
    tic, h = rep["tic"], rep["hunt"]
    kind = "spoc" if h == "A" or (h == "C" and os.path.exists(os.path.join(STATE_DIR, "A", f"{tic}.json"))) else "ffi"
    lc = lcio.load(tic, kind)
    known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(tic)]
    d = search.prepare(lc, known, rep["star"], dict(search.CFG_A, bin_d=0))
    dur = rep["duration_h"] / 24
    P, t0 = rep["period"], rep["t0_btjd"]
    if h == "C":
        P_range = [min(rep["allowed_periods"]), max(rep["allowed_periods"])]
        secs = sorted({int(s) for s in np.unique(d["s"][np.abs(d["t"] - t0) < 1])})
    else:
        P_range = None
        ph = (d["t"] - t0 + 0.5 * P) % P - 0.5 * P
        secs = sorted({int(s) for s in np.unique(d["s"][np.abs(ph) < dur])})
    try:
        res = tri.run(tic, P, t0, dur, rep["depth_ppm"] * 1e-6, d["t"], d["f"], secs, P_range=P_range)
        if h == "A":
            res["FPP_boosted_mean"] = tri.boosted(res["FPP_mean"])
            res["boost_note"] = f"Lissauer+2012 multiplicity boost, B={tri.BOOST_B:g} (Kepler-derived; indicative only)"
    except Exception as ex:
        res = {"error": repr(ex)[:400]}
    json.dump(res, open(out, "w"), default=float)
    print(key, res.get("FPP_mean"), res.get("NFPP_mean"), res.get("error", ""))
