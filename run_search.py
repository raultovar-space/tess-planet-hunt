"""Parallel, resumable search.

python run_search.py A [--limit N] [--workers 7] [--no-mask --tag recovery]   (Hunt A: SPOC 2-min)
python run_search.py B [--limit N]                                             (Hunt B: FFI HLSPs)
Checkpoint: state/<tag>/<tic>.json (one file per star; existing files are skipped).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # one thread per worker: CPU limit (~80%) is set by the worker count

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from common import STATE_DIR, RateLogger, get_logger

STAR_TIMEOUT_S = 1200


class StarTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise StarTimeout()


def _worker(args):
    tic, kind, known, star, cfg, out_path = args
    import signal
    import lcio
    import search
    signal.signal(signal.SIGPROF, _alarm)
    signal.setitimer(signal.ITIMER_PROF, STAR_TIMEOUT_S)  # CPU time: battery pauses (SIGSTOP) don't count
    try:
        lc = lcio.load(tic, kind)
        res = search.search_star(tic, lc, known, star, cfg)
    except StarTimeout:
        res = {"tic": tic, "status": "timeout_cpu", "error": f"skipped after {STAR_TIMEOUT_S} s of CPU", "signals": []}
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "skipped.log"), "a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} search TIC {tic}: timeout {STAR_TIMEOUT_S} s\n")
    except Exception as e:  # never lose the whole run for one star
        res = {"tic": tic, "status": "error", "error": repr(e)[:500], "signals": []}
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
    tmp = out_path + ".tmp"
    json.dump(res, open(tmp, "w"), default=float)
    os.replace(tmp, out_path)
    return tic, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hunt", choices=["A", "B"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-mask", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--tics", default=None, help="comma-separated TIC list")
    a = ap.parse_args()

    import lcio
    import search
    import stellar
    from known_db import KnownDB

    tag = a.tag or a.hunt
    log = get_logger(f"search{tag}")
    kind = {"A": "spoc", "B": "ffi"}[a.hunt]
    cfg = dict(search.CFG_A if a.hunt == "A" else search.CFG_B)
    outdir = os.path.join(STATE_DIR, tag)
    os.makedirs(outdir, exist_ok=True)
    db = KnownDB.load(run_checks=False)
    tics = [int(x) for x in a.tics.split(",")] if a.tics else json.load(open(os.path.join(STATE_DIR, f"targets_{a.hunt}.json")))
    tics = [t for t in tics if os.path.exists(lcio.cache_path(t, kind))]
    todo = [t for t in tics if not os.path.exists(os.path.join(outdir, f"{t}.json"))]
    if a.limit:
        todo = todo[:a.limit]
    params = stellar.get(todo)
    log.info(f"{len(todo)} stars to search ({len(tics)} with light curves); cfg={cfg}")
    jobs = []
    for t in todo:
        star = stellar.star_dict(params.loc[t]) if t in params.index else stellar.star_dict({})
        known = [] if a.no_mask else [{k: e[k] for k in ("period", "t0", "dur_h", "per_err", "t0_err")} for e in db.entries(t)]
        jobs.append((t, kind, known, star, cfg, os.path.join(outdir, f"{t}.json")))
    rl = RateLogger(log, len(jobs), f"search {tag}", every=25)
    n_sig = 0
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for f in as_completed(futs):
            tic, res = f.result()
            acc = [s for s in res.get("signals", []) if s.get("accepted")]
            n_sig += len(acc)
            for s in acc:
                log.info(f"TIC {tic}: P={s['period']:.4f} d SDE={s['sde']:.1f} SNR={s['snr']:.1f} ntr={s['n_transits']} depth={s['depth']*1e6:.0f} ppm")
            rl.tick()
    log.info(f"done: {len(jobs)} stars in {(time.time() - t0) / 3600:.2f} h, {n_sig} signals passing SDE/ntr cuts")


if __name__ == "__main__":
    main()
