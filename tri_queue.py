"""TRICERATOPS for vetted survivors on a fresh machine (e.g. GitHub Actions): fetch the light curve, then tri_one.py.

python tri_queue.py A_300381700_0 [KEY ...]
Reads the vetting report from queue/tri/<key>.json (or state/vet/), writes state/tri/<key>.json.
"""
import os
import shutil
import subprocess
import sys

import lcio
from common import ROOT, STATE_DIR, get_logger

log = get_logger("tri_queue")


def prepare(key):
    hunt, tic = key.split("_")[0], int(key.split("_")[1])
    dst = os.path.join(STATE_DIR, "vet", f"{key}.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        shutil.copy(os.path.join(ROOT, "queue", "tri", f"{key}.json"), dst)
    kind = "spoc" if hunt == "A" else "ffi"
    if not os.path.exists(lcio.cache_path(tic, kind)):
        prods = lcio.list_products([tic], kind)[tic]
        lcio.fetch_star(tic, lcio.choose(prods, kind), kind)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        try:
            prepare(key)
        except Exception as e:  # one bad star must not stop the queue
            log.error(f"{key}: light curve fetch failed: {e!r}")
            continue
        subprocess.run([sys.executable, "-W", "ignore", "tri_one.py", key], cwd=ROOT, timeout=3 * 3600, check=False)
