import glob, json
import lcio, stellar, search, vet
from known_db import KnownDB
if __name__ == "__main__":
    db = KnownDB.load(run_checks=False)
    for p in glob.glob("state/recovery/*.json"):
        r = json.load(open(p)); tic = r["tic"]
        star = stellar.star_dict(stellar.get([tic]).loc[tic]); lc = lcio.load(tic, "spoc")
        known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(tic)]
        for s in r["signals"]:
            if not s["accepted"]: continue
            rep = vet.vet_signal(tic, "A", s, lc, star, db, [], "spoc", search.CFG_A, do_centroid=False)
            print(tic, f"P={s.get('period_refined', s['period']):.4f}", rep["known_status"], "|", rep["steps"]["1_known"]["reason"][:90])
