"""Run one shard of a hunt end to end: download -> search -> vet (-> TRICERATOPS).

    python hunt_shard.py B --shard 3 --nshards 40 [--workers 4] [--no-tri]

Anyone can run a shard (laptop, cloud VM, GitHub Actions). Shard k takes targets[k::nshards], so shards never
overlap. Everything is checkpointed under state/ (state/<hunt>/<tic>.json, state/vet/, state/tri/), so a killed
shard resumes where it stopped. Send back the state/ folder (or the Actions artifact) to merge results.
"""
import argparse
import json
import os
import subprocess
import sys

from common import ROOT, STATE_DIR, get_logger

KIND = {"A": "spoc", "B": "ffi"}


def shard_targets(hunt, shard, nshards):
    tics = json.load(open(os.path.join(STATE_DIR, f"targets_{hunt}.json")))
    return [int(t) for t in tics[shard::nshards]]


def step(args):
    subprocess.run([sys.executable, "-W", "ignore"] + args, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hunt", choices=["A", "B"])
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--no-tri", action="store_true", help="skip TRICERATOPS (slowest step)")
    a = ap.parse_args()
    assert 0 <= a.shard < a.nshards, "need 0 <= shard < nshards"

    import lcio
    log = get_logger(f"shard{a.hunt}{a.shard}")
    kind = KIND[a.hunt]
    tics = shard_targets(a.hunt, a.shard, a.nshards)
    prods = json.load(open(os.path.join(STATE_DIR, f"products_{a.hunt}.json")))
    todo = {t: {int(s): tuple(v) for s, v in prods.get(str(t), {}).items()} for t in tics
            if prods.get(str(t)) and not os.path.exists(lcio.cache_path(t, kind))}
    log.info(f"shard {a.shard}/{a.nshards}: {len(tics)} targets, {len(todo)} to download")
    lcio.fetch_many(todo, kind, workers=8)

    have = [t for t in tics if os.path.exists(lcio.cache_path(t, kind))]
    log.info(f"{len(have)} targets have light curves")
    if have:
        step(["run_search.py", a.hunt, "--workers", str(a.workers), "--tics", ",".join(map(str, have))])
        step(["vet_all.py", "--hunt", a.hunt, "--workers", str(a.workers)] + (["--no-tri"] if a.no_tri else []))
    log.info("shard done")


if __name__ == "__main__":
    main()
