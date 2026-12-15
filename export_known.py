"""Write live/known_planets.json: compact [[period_d, radius_Re], ...] from the NASA pscomppars table."""
import csv, json, math
out = []
with open("cache/known/pscomppars.csv", newline="") as f:
    for r in csv.DictReader(l for l in f if not l.startswith("#")):
        try: p, rad = float(r["pl_orbper"]), float(r["pl_rade"])
        except ValueError: continue
        if math.isfinite(p) and math.isfinite(rad) and p > 0 and rad > 0: out.append([float(f"{p:.4g}"), float(f"{rad:.4g}")])
json.dump(out, open("live/known_planets.json", "w"), separators=(",", ":"))
print(len(out), "planets")
