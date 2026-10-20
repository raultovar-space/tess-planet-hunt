import json, socket, sys
socket.setdefaulttimeout(300)
import lcio, search, stellar, vet
from known_db import KnownDB
if __name__ == "__main__":
    key = sys.argv[1]; hunt, tic, i = key.split("_"); tic, i = int(tic), int(i)
    db = KnownDB.load(run_checks=False)
    sig = json.load(open(f"state/{hunt}/{tic}.json"))["signals"][i]
    star = stellar.star_dict(stellar.get([tic]).loc[tic]); lc = lcio.load(tic, "spoc")
    known = [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(tic)]
    rep = vet.vet_signal(tic, hunt, sig, lc, star, db, known, "spoc", search.CFG_A, do_centroid=True)
    rep.update(key=key, star=star)
    json.dump(rep, open(f"state/vet/{key}.json", "w"), default=float)
    s = rep["steps"]
    print("P %.5f depth %d ppm Rp %.2f+-%.2f snr_box %.1f passed %s %s" % (rep["period"], rep["depth_ppm"], rep["rp_rearth"], rep["rp_err_rearth"], rep["snr_box"], rep["passed_all"], rep["failed"]))
    print("odd/even %.1f sigma, secondary SNR %.1f, rho %.2f sigma, n_tr %d, max frac %.2f" % (s["3_oddeven_secondary"]["odd_even_sigma"], s["3_oddeven_secondary"]["secondary_snr"], s["4_density"]["sigma"], s["9_per_transit"]["n_measured"], s["9_per_transit"]["max_snr_fraction"]))
    c = s.get("6_centroid", {}); print("centroid", {k: c.get(k) for k in ("offset_px", "sigma_px", "inconclusive", "reason")}, "| gaia", s.get("7_gaia", {}).get("flags"))
