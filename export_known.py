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

# live/card.png: 1200x630 social preview (og:image) - known planets grey, our surviving candidates on top
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
cands = [c for c in json.load(open("live/data.json"))["candidates"] if c.get("rp") and c["status"] not in ("rejected", "failed")]
fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor="#0b0f1e")
ax = fig.add_axes([0.07, 0.12, 0.5, 0.72], facecolor="#0b0f1e")
ax.scatter(*zip(*out), s=3, c="#5b6380", alpha=0.5, lw=0)
ax.scatter([c["period"] for c in cands], [c["rp"] for c in cands], s=40, c="#ffcc66", edgecolor="white", lw=0.5, zorder=3)
ax.set(xscale="log", yscale="log", xlim=(0.2, 1000), ylim=(0.4, 30), xlabel="orbital period [days]", ylabel="radius [Earth radii]")
for s in ax.spines.values(): s.set_color("#3a4160")
ax.tick_params(colors="#aab", labelsize=11); ax.xaxis.label.set_color("#ccd"); ax.yaxis.label.set_color("#ccd")
fig.text(0.61, 0.70, "Planet Candidate\nAtlas", color="white", fontsize=32, weight="bold", va="top")
fig.text(0.61, 0.40, f"{len(cands)} TESS planet candidates (gold)\nvs {len(out):,} known planets (grey)\n\nOpen pipeline - anyone can donate compute\nCandidates, not confirmed planets",
         color="#ccd", fontsize=13, va="top", linespacing=1.5)
fig.savefig("live/card.png", facecolor=fig.get_facecolor())
print("card", len(cands))
