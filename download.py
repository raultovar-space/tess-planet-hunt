"""Resumable bulk download: python download.py A|B  (cache/lc/<tic>_<kind>.npz is the checkpoint)."""
import json
import os
import sys

import lcio
from common import STATE_DIR, RateLogger, get_logger

hunt = sys.argv[1]
kind = {"A": "spoc", "B": "ffi"}[hunt]
log = get_logger(f"download{hunt}")
prods = json.load(open(os.path.join(STATE_DIR, f"products_{hunt}.json")))
todo = {int(t): {int(s): tuple(v) for s, v in secs.items()} for t, secs in prods.items()
        if secs and not os.path.exists(lcio.cache_path(t, kind))}
log.info(f"{len(todo)} stars to download ({sum(len(v) for v in todo.values())} sectors)")
rl = RateLogger(log, len(todo), f"download {hunt}", every=50)
lcio.fetch_many(todo, kind, workers=8, on_done=lambda tic, p: rl.tick())
log.info("download done")
