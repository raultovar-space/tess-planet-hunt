"""Injection-recovery: a synthetic 2-sector light curve with a 3.7 d, 2000 ppm box transit must be recovered.

Offline (no MAST): exercises detrending, BLS pre-screen and TLS exactly as the hunts do.
python tests/test_injection.py   (or pytest)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import search  # noqa: E402

P, T0, DEPTH, DUR = 3.7, 1001.3, 2000e-6, 2.0 / 24


def synthetic_lc(seed=1):
    rng = np.random.default_rng(seed)
    t = np.concatenate([np.arange(1000, 1026, 10 / 1440), np.arange(1028, 1054, 10 / 1440)])
    f = 1 + rng.normal(0, 500e-6, len(t)) + 300e-6 * np.sin(2 * np.pi * t / 5.3)  # noise + slow variability
    f[np.abs((t - T0 + 0.5 * P) % P - 0.5 * P) < DUR / 2] -= DEPTH
    sector = np.where(t < 1027, 1, 2).astype(np.int16)
    return {"time": t, "flux": f, "flux_err": np.full(len(t), 500e-6), "sector": sector, "meta": {}}


def test_recovers_injected_transit():
    star = {"R": 0.5, "M": 0.5, "Teff": 3500, "rho": 4.0}
    res = search.search_star(1, synthetic_lc(), [], star, dict(search.CFG_B))
    acc = [s for s in res["signals"] if s.get("accepted")]
    assert acc, f"no accepted signal: {res.get('iterations')}"
    best = acc[0]
    assert abs(best["period"] - P) / P < 0.01, best["period"]
    assert 0.5 * DEPTH < best["depth"] < 1.5 * DEPTH, best["depth"]


if __name__ == "__main__":
    test_recovers_injected_transit()
    print("ok")
