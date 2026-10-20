import json, sys
import lcio, search, stellar, vet
from known_db import KnownDB
if __name__ == "__main__":
    key = sys.argv[1]; hunt, tic, i = key.split("_"); tic, i = int(tic), int(i)
    db = KnownDB.load(run_checks=False)
    sig = json.load(open(f"state/{hunt}/{tic}.json"))["signals"][i]
    star = stellar.star_dict(stellar.get([tic]).loc[tic]); lc = lcio.load(tic, "spoc")
    known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(tic)]
    rep = vet.vet_signal(tic, hunt, sig, lc, star, db, known, "spoc", search.CFG_A, do_centroid=False)
    old = json.load(open(f"state/vet/{key}.json"))
    print("star M", star["M"], "rho", round(star["rho"], 3))
    print("passed steps 1-9 (centroid not rerun):", not rep["failed"], rep["failed"])
    d = rep["steps"]["4_density"]
    print("density: transit rho %.3f±%.3f vs TIC %.3f±%.3f -> %.2f sigma (old run: %.2f sigma)" % (
        d["rho_transit_solar"], d["rho_transit_err"], d["rho_tic_solar"], d["rho_tic_err"], d["sigma"], old["steps"]["4_density"]["sigma"]))
    print("Rp %.2f±%.2f R_E, Teq %.0f K, S %.1f S_E (old: Rp %.2f, Teq %.0f)" % (rep["rp_rearth"], rep["rp_err_rearth"], rep["teq_k"], rep["insolation_earth"], old["rp_rearth"], old["teq_k"]))
    if not rep["failed"]:
        rep["steps"]["6_centroid"] = old["steps"]["6_centroid"]; rep["steps"]["7_gaia"] = old["steps"]["7_gaia"]
        rep.update(key=key, star=star, passed_all=True, kill_step=None, revetted="corrected stellar mass 2026-10-02")
        json.dump(rep, open(f"state/vet/{key}.json", "w"), default=float)
        print("vet file updated")
