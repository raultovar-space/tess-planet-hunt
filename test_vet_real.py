import glob, json, time, random, traceback
import lcio, stellar, search, vet
from known_db import KnownDB
if __name__ == "__main__":
    db = KnownDB.load(run_checks=False)
    sigs = []
    for p in glob.glob("state/A/*.json"):
        r = json.load(open(p))
        for i, s in enumerate(r.get("signals", [])):
            if s.get("accepted"):
                sigs.append((r["tic"], i, s))
    random.seed(3); pick = random.sample(sigs, 12)
    from collections import Counter
    kills = Counter()
    for tic, i, s in pick:
        t = time.time()
        try:
            star = stellar.star_dict(stellar.get([tic]).loc[tic]); lc = lcio.load(tic, "spoc")
            known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(tic)]
            rep = vet.vet_signal(tic, "A", s, lc, star, db, known, "spoc", search.CFG_A)
            kills[rep.get("kill_step")] += 1
            print(f"TIC {tic} P={s.get('period_refined', s['period']):.4f} {rep['known_status']:10s} kill={rep.get('kill_step')} {time.time()-t:.0f}s | {rep['failed'][:1]}"[:200])
        except Exception:
            kills["CRASH"] += 1
            print("CRASH", tic, traceback.format_exc()[-400:])
    print(dict(kills), f"of {len(sigs)} accepted signals in total")
