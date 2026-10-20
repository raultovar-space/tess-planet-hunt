import json, os, sys
import numpy as np, pandas as pd
import lcio, search, stellar
from known_db import KnownDB
from vet import phase
if __name__ == "__main__":
    key, D = sys.argv[1], os.path.expanduser(sys.argv[2])
    rep = json.load(open(f"state/vet/{key}.json")); tic = rep["tic"]
    db = KnownDB.load(run_checks=False)
    lc = lcio.load(tic, "spoc")
    pd.DataFrame({"time_btjd": lc["time"], "flux_pdcsap_norm": lc["flux"], "flux_err": lc["flux_err"], "sector": lc["sector"]}).sort_values("time_btjd").to_csv(f"{D}/lightcurve_spoc2min_pdcsap.csv", index=False)
    known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(tic)]
    d = search.prepare(lc, known, rep["star"], dict(search.CFG_A, bin_d=0))
    pd.DataFrame({"time_btjd": d["t"], "flux_detrended": d["f"], "flux_err": d["e"], "sector": d["s"]}).to_csv(f"{D}/lightcurve_detrended_known_TOIs_masked.csv", index=False)
    P, t0, dur = rep["period"], rep["t0_btjd"], rep["duration_h"] / 24
    ph = phase(d["t"], t0, P); m = np.abs(ph) < 3 * dur
    pd.DataFrame({"hours_from_midtransit": ph[m] * 24, "flux_detrended": d["f"][m], "flux_err": d["e"][m]}).to_csv(f"{D}/lightcurve_folded.csv", index=False)
    p = stellar.get([tic]).loc[tic]; p.to_frame("value").to_csv(f"{D}/stellar_parameters_TIC.csv")
    pd.DataFrame(db.entries(tic)).to_csv(f"{D}/known_entries_on_this_star.csv", index=False)
    json.dump(lc["meta"], open(f"{D}/sector_metadata.json", "w"), indent=1)
    # predicted transit times (BJD) for the next 2 years, with 1-sigma timing error
    perr = json.load(open(f"state/A/{tic}.json"))["signals"][int(key.split('_')[-1])].get("period_err", 1e-4)
    n0 = int(np.ceil((2461316 - 2457000 - t0) / P))
    rows = [{"epoch": n, "tc_bjd": 2457000 + t0 + n * P, "sigma_min": n * perr * 1440} for n in range(n0, n0 + int(730 / P))]
    pd.DataFrame(rows).to_csv(f"{D}/predicted_transits_next_2yr.csv", index=False)
    print("exported; P", P, "T0_BJD", 2457000 + t0, "P_err", perr)
