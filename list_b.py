"""List HLSP products (TESS-SPOC > TGLC > QLP per sector) for a Hunt B batch."""
import json, os, sys, time
import pandas as pd
import lcio
from common import STATE_DIR, get_logger
log = get_logger("listB")
if __name__ == "__main__":
    start, n = int(sys.argv[1]), int(sys.argv[2])
    df = pd.read_csv(os.path.join(STATE_DIR, "targets_B.csv")).iloc[start:start + n]
    t = time.time()
    prods = lcio.list_products(df["ID"].tolist(), "ffi", chunk=300)
    p = os.path.join(STATE_DIR, "products_B.json")
    allp = json.load(open(p)) if os.path.exists(p) else {}
    from collections import Counter
    c = Counter()
    for tic, pr in prods.items():
        ch = lcio.choose(pr, "ffi")
        allp[str(tic)] = {str(s): v for s, v in ch.items()}
        for s, v in ch.items():
            c[v[0]] += 1
    json.dump(allp, open(p, "w"))
    none = [t_ for t_, pr in prods.items() if not pr]
    json.dump(sorted(set(json.load(open(os.path.join(STATE_DIR, "no_hlsp_B.json"))) if os.path.exists(os.path.join(STATE_DIR, "no_hlsp_B.json")) else []) | set(none)),
              open(os.path.join(STATE_DIR, "no_hlsp_B.json"), "w"))
    log.info(f"listed {len(prods)} stars in {time.time()-t:.0f}s; sectors by source {dict(c)}; {len(none)} stars with no HLSP")
    json.dump(df["ID"].tolist(), open(os.path.join(STATE_DIR, "targets_B_batch.json"), "w")) if start == 0 else None
