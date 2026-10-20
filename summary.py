"""Novelty checks (fresh is_known + SIMBAD aliases + arXiv/ADS) and results/summary.md.

python summary.py [--desktop]
"""
import glob
import json
import os
import re
import shutil
import sys
import time
import urllib.parse
from collections import Counter

import numpy as np
import pandas as pd
import requests

import report
from common import RESULTS, STATE_DIR, get_logger
from vet import STEP_NAMES

log = get_logger("summary")


def simbad_aliases(tic):
    try:
        r = requests.get("https://simbad.cds.unistra.fr/simbad/sim-id",
                         params={"Ident": f"TIC {tic}", "output.format": "ASCII"}, timeout=60).text
    except Exception as ex:
        return None, f"SIMBAD failed: {ex}"
    if "Identifiers" not in r:
        return [], "not in SIMBAD"
    block = r.split("Identifiers")[1].split("Bibcodes")[0]
    ids = [x.strip() for x in re.split(r"\s{2,}", block.split(":", 1)[1]) if x.strip() and not x.strip().startswith("(")]
    nbib = re.search(r"Bibcodes\s+\S+\s+\(\)\s+\((\d+)\)", r)
    return ids, f"{nbib.group(1) if nbib else '?'} bibcodes in SIMBAD"


def arxiv_hits(names):
    hits = []
    for n in names:
        q = f'all:"{n}"'
        try:
            x = requests.get("http://export.arxiv.org/api/query", params={"search_query": q, "max_results": 20}, timeout=60).text
        except Exception as ex:
            hits.append({"name": n, "error": str(ex)})
            continue
        for e in x.split("<entry>")[1:]:
            title = re.search(r"<title>(.*?)</title>", e, re.S).group(1).split()
            hits.append({"name": n, "title": " ".join(title), "id": re.search(r"<id>(.*?)</id>", e).group(1)})
        time.sleep(3)  # arXiv API etiquette
    return hits


def ads_hits(names):
    tok = os.environ.get("ADS_API_TOKEN") or (open(os.path.expanduser("~/.ads/dev_key")).read().strip()
                                               if os.path.exists(os.path.expanduser("~/.ads/dev_key")) else None)
    if not tok:
        return None
    q = " OR ".join(f'full:"{n}"' for n in names[:15])
    r = requests.get("https://api.adsabs.harvard.edu/v1/search/query", params={"q": q, "fl": "bibcode,title", "rows": 50},
                     headers={"Authorization": f"Bearer {tok}"}, timeout=60)
    return [{"bibcode": d["bibcode"], "title": d.get("title", [""])[0]} for d in r.json().get("response", {}).get("docs", [])]


def novelty(df, force=True):
    from known_db import KnownDB
    db = KnownDB.load(force_refresh=force)  # fresh download + hard checks
    out = []
    sel = df[df["passes_all"]].head(15)
    if sel.empty:
        sel = df.head(5)
    for _, r in sel.iterrows():
        s, why = db.is_known(r["TIC"], r["P_days"] if np.isfinite(r["P_days"]) else 1e6, r["T0_BTJD"], r["duration_h"], r["ra"], r["dec"])
        ids, simbad_note = simbad_aliases(int(r["TIC"]))
        names = [f"TIC {int(r['TIC'])}", f"TIC{int(r['TIC'])}"] + [i for i in (ids or []) if not i.startswith("TIC")][:12]
        ax = arxiv_hits(names)
        ad = ads_hits(names)
        out.append({"key": r["key"], "TIC": int(r["TIC"]), "fresh_is_known": s, "fresh_reason": why,
                    "simbad_ids": ids, "simbad_note": simbad_note, "arxiv_hits": [h for h in ax if "title" in h],
                    "ads_hits": ad, "ads_note": None if ad is not None else "no ADS token (set ADS_API_TOKEN) - ADS full-text search not run"})
        log.info(f"novelty {r['key']}: {s}; arXiv hits {len(out[-1]['arxiv_hits'])}")
    json.dump(out, open(os.path.join(RESULTS, "novelty_checks.json"), "w"), indent=1, default=str)
    return out


def main(hunt=None):
    df = report.main(hunt)
    counts = {}
    hunts = [hunt] if hunt else ["A", "B", "C"]
    for h in hunts:
        files = glob.glob(os.path.join(STATE_DIR, h, "*.json"))
        st = Counter(json.load(open(p)).get("status") for p in files)
        counts[h] = {"stars_searched": len(files), "status": dict(st)}
    targets = {"A": len(json.load(open(os.path.join(STATE_DIR, "targets_A.json")))),
               "B": len(pd.read_csv(os.path.join(STATE_DIR, "targets_B.csv")))}
    sig = Counter()
    for h in [x for x in ("A", "B") if x in hunts]:
        for p in glob.glob(os.path.join(STATE_DIR, h, "*.json")):
            r = json.load(open(p))
            for s in r.get("signals", []):
                sig[(h, "sde>=9")] += 1
                sig[(h, "sde>=9 & >=3 transits")] += s.get("accepted", False)
    for p in (glob.glob(os.path.join(STATE_DIR, "C", "*.json")) if "C" in hunts else []):
        r = json.load(open(p))
        sig[("C", "events accepted")] += r.get("n_accepted", 0) or 0
        sig[("C", "duotransits")] += bool(r.get("duo", {}).get("consistent")) if r.get("duo") else 0
    kills = df.groupby(["hunt", "kill_step"]).size() if not df.empty else pd.Series(dtype=int)
    nov = novelty(df) if not df.empty else []

    L = [f"# New planet hunt — summary{' (Hunt ' + hunt + ')' if hunt else ' (all hunts)'}", "", f"_Generated {time.strftime('%Y-%m-%d %H:%M')}_", ""]
    L += ["## Stars searched", "", "| Hunt | Targets | Searched | Notes |", "|---|---|---|---|"]
    if "A" in counts:
        L.append(f"| A: extra planets in known systems | {targets['A']} | {counts['A']['stars_searched']} | SPOC 2-min, known transits masked; {counts['A']['status']} |")
    if "B" in counts:
        L.append(f"| B: nearby M dwarfs (FFI) | 2,000 (batch 1 of {targets['B']}) | {counts['B']['stars_searched']} | TESS-SPOC > TGLC > QLP; {counts['B']['status']} |")
    if "C" in counts:
        L.append(f"| C: single/duo transits | multi-year A+B stars | {counts['C']['stars_searched']} | {counts['C']['status']} |")
    L += ["", "## Signals", "", "| Hunt | Stage | N |", "|---|---|---|"] + [f"| {h} | {k} | {v} |" for (h, k), v in sorted(sig.items())]
    L += ["", "## Kills by vetting step", "", "| Hunt | First failed step | N |", "|---|---|---|"]
    L += [f"| {h} | {k} | {v} |" for (h, k), v in kills.items()]
    if not df.empty:
        L.append(f"| all | survived everything | {int(df['passes_all'].sum())} |")
    L += ["", "## Final list (top 15)", ""]
    if df.empty:
        L.append("No signal survived the search cuts.")
    else:
        cols = ["rank", "TIC", "hunt", "status", "P_days", "depth_ppm", "Rp_Rearth", "SNR", "SDE", "n_transits", "passes_all", "kill_step", "FPP", "NFPP"]
        L.append(df[cols].head(15).to_markdown(index=False, floatfmt=".4g"))
    L += ["", "## Novelty checks (fresh known-DB download + SIMBAD + arXiv/ADS)", ""]
    for n in nov:
        L.append(f"- **TIC {n['TIC']}** ({n['key']}): fresh is_known → **{n['fresh_is_known']}** ({n['fresh_reason'][:150]}); "
                 f"SIMBAD: {n['simbad_note']}, aliases: {', '.join((n['simbad_ids'] or [])[:6])}; "
                 f"arXiv hits: {len(n['arxiv_hits'])}" + (": " + "; ".join(h['title'][:80] for h in n['arxiv_hits'][:3]) if n['arxiv_hits'] else "")
                 + (f"; ADS hits: {len(n['ads_hits'])}" if n["ads_hits"] is not None else f"; {n['ads_note']}"))
    L += ["", "_Nothing here is claimed as a planet: 'passes_all' means it survived vetting steps 1-9 only._"]
    name = f"summary_{hunt}.md" if hunt else "summary.md"
    open(os.path.join(RESULTS, name), "w").write("\n".join(L) + "\n")
    log.info("summary body written")
    return df, L


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("A", "B", "C") else None)
