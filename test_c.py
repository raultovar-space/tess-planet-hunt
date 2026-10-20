import glob, json, time
import hunt_c
from known_db import KnownDB
if __name__ == "__main__":
    db = KnownDB.load(run_checks=False)
    for p in glob.glob("state/recovery/*.json"):
        r = json.load(open(p))
        if r.get("status") != "ok" or len({hunt_c.tess_year(s) for s in r.get("sectors", [])}) < 2:
            continue
        known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(r["tic"])]
        t = time.time()
        res = hunt_c.run_star((r["tic"], "spoc", known, [], None))
        print(r["tic"], f"{time.time()-t:.1f}s", res["status"], res.get("years"), "events:",
              [(round(e["tc"], 2), round(e["dur_d"]*24, 1), round(e["depth"]*1e6), round(e["snr"], 1), e["accepted"], e["shape_reason"][:30], e["near_edge"]) for e in res.get("events", [])][:6], res.get("duo"))
