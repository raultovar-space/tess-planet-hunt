"""Shared paths, logging and retry helpers."""
import logging
import os
import time
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "cache")
KNOWN_DIR = os.path.join(CACHE, "known")
LC_DIR = os.path.join(CACHE, "lc")          # compact per-star light curves (npz)
STATE_DIR = os.path.join(ROOT, "state")     # per-star checkpoints
RESULTS = os.path.join(ROOT, "results")
for d in (CACHE, KNOWN_DIR, LC_DIR, STATE_DIR, RESULTS):
    os.makedirs(d, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(os.path.join(ROOT, "pipeline.log")), logging.StreamHandler()])
for noisy in ("urllib3", "matplotlib", "numba"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name):
    return logging.getLogger(name)


def retry(fn, what="", n=3, wait=5, log=None, exceptions=(Exception,)):
    """Call fn() up to n times; re-raise the last error."""
    err = None
    for i in range(n):
        try:
            return fn()
        except exceptions as e:  # noqa: PERF203
            err = e
            if log:
                log.warning(f"{what}: attempt {i + 1}/{n} failed: {e}")
            time.sleep(wait * (i + 1))
    raise err


class RateLogger:
    """Log items/hour and ETA every `every` completed items."""

    def __init__(self, log, total, label, every=20):
        self.log, self.total, self.label, self.every = log, total, label, every
        self.t0, self.done = time.time(), 0

    def tick(self, n=1):
        self.done += n
        if self.done % self.every == 0 or self.done == self.total:
            dt = time.time() - self.t0
            rate = self.done / dt * 3600 if dt > 0 else 0
            eta = (self.total - self.done) / rate if rate > 0 else float("inf")
            self.log.info(f"[{self.label}] {self.done}/{self.total} stars, {rate:.0f} stars/h, ETA {eta:.1f} h")
