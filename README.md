# TESS Planet Hunt · Planet Candidate Atlas

[![tests](https://github.com/raultovar-space/tess-planet-hunt/actions/workflows/ci.yml/badge.svg)](https://github.com/raultovar-space/tess-planet-hunt/actions/workflows/ci.yml)
[![atlas](https://img.shields.io/badge/live-Planet%20Candidate%20Atlas-6c5ce7)](https://raultovar-space.github.io/tess-planet-hunt/)

An open, resumable pipeline that searches NASA **TESS** light curves for new transiting exoplanets, vets every
signal, and computes statistical false-positive probabilities for the survivors. One independent researcher, a
laptop, and AI coding assistance (Claude Code); now open so **anyone can donate compute**.

**Live atlas:** <https://raultovar-space.github.io/tess-planet-hunt/>: every candidate, its folded light curve,
vetting status, a period–radius diagram against all known planets, and a sky map. Deep links like
`#TIC300381700` open one candidate.

> Everything here is a **planet candidate**, not a confirmed planet. Candidates need professional follow-up
> (ground photometry, imaging, spectroscopy) before anyone may call them planets.

## Status (Dec 2026)

| Hunt | Targets | Searched | Notes |
|---|---|---|---|
| A: additional planets around known TESS hosts (SPOC 2-min) | 4,953 | 4,377 | 3,100 signals → 67 tracked candidates after 10-step vetting |
| B: nearby M dwarfs that host no known TOI (FFI) | 2,000 | 789 (rest running on GitHub Actions) | 1 survivor so far: TIC 211437182, a 0.415 d, ~1.6 R⊕ ultra-short-period signal on a 0.59 R☉ M dwarf ~197 ly away, no prior TOI; false-positive test pending |
| C: single/duo transits (long periods) | 3,393 stars seen in ≥2 TESS years | 3,393 | 680 events → 103 single events pass vetting; 1 duotransit with both events passing (TOI-4185, P = 36.6–1,758 d aliases, ~3.8 R⊕, FPP 0.19 / NFPP 0.10: needs follow-up) |

Highlight: a 3.145 d, ~4.6 R⊕ signal **interior to the giant-planet candidate TOI-7387.01** (TIC 300381700), in the
hot-Neptune desert: FPP 0.013, on target, independently recovered. A research note is in preparation.
The pipeline also rejects its own signals: e.g. the KELT-11 and TOI-2170 signals were traced to systematics, and in
Hunt C 82 "transits" were vetoed because 3+ unrelated stars dipped at the same moment (spacecraft systematics).

## Contribute compute

Every hunt is split into shards that never overlap. Pick a shard nobody has claimed (open an issue saying
"claiming B shard 7/40") and run:

```bash
git clone https://github.com/raultovar-space/tess-planet-hunt && cd tess-planet-hunt
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python hunt_shard.py B --shard 7 --nshards 40          # add --no-tri on slow machines
```

It downloads the light curves from MAST, searches, vets, and runs TRICERATOPS on survivors. It is resumable:
stop it any time and run the same command again. When done, zip `state/B state/vet state/tri` and attach it to
your issue. Maintainers can also run the whole hunt on GitHub-hosted runners:

```bash
gh workflow run hunt.yml -f hunt=B -f nshards=20
gh run download <run-id> -D shards && rsync -a --ignore-existing shards/*/ state/   # merge
python export_live.py                                                                # refresh the atlas
```

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| Known-object database | `known_db.py` | TOIs, CTOIs, confirmed planets (NASA Exoplanet Archive), TESS eclipsing binaries (Prša+2022) and Gaia DR3 EBs. Rejects signals matching a known period or a 1/3–3× alias. |
| Targets | `targets.py`, `stellar.py` | Builds hunt target lists and fetches TIC v8.2 stellar parameters in bulk. |
| Light curves | `lcio.py`, `download.py` | SPOC 2-min PDCSAP from MAST; for FFI targets the first available of TESS-SPOC, TGLC, QLP, else tesscut aperture photometry. Cached as compact `.npz`. |
| Periodic search | `search.py`, `run_search.py` | Masks known transits, wotan biweight detrending, BLS pre-screen, iterative Transit Least Squares. Parallel and checkpointed per star. |
| Sharded runs | `hunt_shard.py`, `.github/workflows/hunt.yml` | Download → search → vet → TRICERATOPS for one slice of a hunt, on any machine or on GitHub Actions. |
| Single / duo transits | `hunt_c.py` | Box matched filter for long-period planets seen once per TESS year; lists the periods still allowed by the data. |
| Vetting | `vet.py`, `vet_all.py` | Ten-step chain: known-object match, SNR, systematics, odd/even and secondary eclipse, stellar density, radius, centroid, Gaia neighbours, starspots, per-transit consistency. |
| Statistical validation | `tri*.py` | TRICERATOPS FPP/NFPP (10 runs, mean ± std), optionally with speckle contrast curves. |
| Deep vetting | `deepvet.py`, `deepcheck*.py` | TCE cross-match, literature (SIMBAD, arXiv, ADS), centroids, Gaia, other pipelines, per-sector and injection checks, CTOI export. |
| Atlas | `export_live.py`, `export_known.py`, `live/` | Static web atlas (no build step, no external libraries), published by `.github/workflows/pages.yml`. |
| Orchestration | `orchestrator.py` | Runs every stage overnight with resume-on-restart, a watchdog (health, disk, battery), and a morning report. |

Tests: `python test_dedupe.py` and `python tests/test_injection.py` (a synthetic planet must be recovered); both run
in CI on every push.

## Run everything locally

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
nohup .venv/bin/python orchestrator.py > logs/orchestrator.out 2>&1 &
```

Set `ADS_API_TOKEN` to enable ADS full-text novelty checks. Caches and per-star checkpoints stay local
(`cache/`, `state/`, `results/` are git-ignored); only the target lists are versioned.

## Cite

Reproduce: [`notebooks/reproduce_toi7387.ipynb`](notebooks/reproduce_toi7387.ipynb) re-detects the TOI-7387 inner candidate from public TESS data.

See `CITATION.cff`. Data: NASA TESS mission via MAST; NASA Exoplanet Archive; ExoFOP-TESS.

## License

MIT
