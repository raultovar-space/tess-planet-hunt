"""TRICERATOPS with a contrast curve for one vetted survivor: python tri_cc.py <key> <cc_csv> <out_json>"""
import json, os, socket, sys
socket.setdefaulttimeout(300)
import numpy as np
import lcio, search, tri
from known_db import KnownDB
if __name__ == "__main__":
    key, cc, out = sys.argv[1], sys.argv[2], sys.argv[3]
    rep = json.load(open(f"state/vet/{key}.json")); tic = rep["tic"]
    db = KnownDB.load(run_checks=False)
    lc = lcio.load(tic, "spoc")
    known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(tic)]
    d = search.prepare(lc, known, rep["star"], dict(search.CFG_A, bin_d=0))
    P, t0, dur = rep["period"], rep["t0_btjd"], rep["duration_h"] / 24
    ph = (d["t"] - t0 + 0.5 * P) % P - 0.5 * P
    secs = sorted({int(s) for s in np.unique(d["s"][np.abs(ph) < dur])})
    res = tri.run(tic, P, t0, dur, rep["depth_ppm"] * 1e-6, d["t"], d["f"], secs, contrast_curve_file=cc, filt="TESS")
    res["FPP_boosted_mean"] = tri.boosted(res["FPP_mean"])
    res["note"] = "Gemini-S/Zorro 832 nm speckle (2023-05-27) contrast curve, filt=TESS"
    json.dump(res, open(out, "w"), indent=1, default=float)
    print("FPP %.3g +- %.2g  NFPP %.3g +- %.2g  %s" % (res["FPP_mean"], res["FPP_std"], res["NFPP_mean"], res["NFPP_std"], res["dominant_fp"]))
