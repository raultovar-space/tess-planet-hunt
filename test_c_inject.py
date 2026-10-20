import json, numpy as np
import hunt_c, lcio
from known_db import KnownDB
_orig = lcio.load
if __name__ == "__main__":
    db = KnownDB.load(run_checks=False)
    tic = 100990000
    lc = _orig(tic, "spoc"); t = lc["time"]
    secs = sorted(set(lc["sector"].tolist()))
    # one event in the first year, one in the last; depth 1000 ppm, 5 h
    def mid(sec):
        tt = t[lc["sector"] == sec]; return tt.min() + 0.37 * (tt.max() - tt.min())
    t1, t2 = mid(secs[0]), mid(secs[-1])
    for depth, tcs, label in ((2000e-6, [t1], "single 2000 ppm"), (1000e-6, [t1, t2], "duo 1000 ppm")):
        f = lc["flux"].copy()
        for tc in tcs:
            f[np.abs(t - tc) < 2.5 / 24] -= depth
        lcio.load = lambda *_a, f=f: dict(lc, flux=f)
        hunt_c.lcio = lcio
        known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(tic)]
        res = hunt_c.run_star((tic, "spoc", known, [], None))
        acc = [(round(e["tc"], 2), round(e["depth"] * 1e6), round(e["snr"], 1)) for e in res["events"] if e["accepted"]]
        print(label, "injected at", [round(x, 2) for x in tcs], "-> accepted:", acc,
              "| duo:", {k: (v if k != "allowed_periods" else f"{len(v)} periods, min {min(v):.1f} d" if v else "none") for k, v in (res.get("duo") or {}).items()})
