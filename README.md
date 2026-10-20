# TESS Planet Hunt

An unattended, resumable pipeline that searches NASA TESS light curves for new transiting exoplanets, vets every signal, and computes statistical false-positive probabilities for the survivors.

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| Known-object database | `known_db.py` | TOIs, CTOIs, confirmed planets (NASA Exoplanet Archive), TESS eclipsing binaries (Prša+2022) and Gaia DR3 EBs. Rejects signals matching a known period or a 1/3–3× alias. |
| Targets | `targets.py`, `stellar.py` | Builds hunt target lists and fetches TIC v8.2 stellar parameters in bulk. |
| Light curves | `lcio.py`, `download.py` | SPOC 2-min PDCSAP from MAST; for FFI targets the first available of TESS-SPOC, TGLC, QLP, else tesscut aperture photometry. Cached as compact `.npz`. |
| Periodic search | `search.py`, `run_search.py` | Masks known transits, wotan biweight detrending, BLS pre-screen, iterative Transit Least Squares. Parallel and checkpointed per star. |
| Single / duo transits | `hunt_c.py` | Box matched filter for long-period planets seen once per TESS year; lists the periods still allowed by the data. |
| Vetting | `vet.py`, `vet_all.py` | Ten-step chain: known-object match, SNR, systematics, odd/even and secondary eclipse, stellar density, radius, centroid, Gaia neighbours, starspots, per-transit consistency. |
| Statistical validation | `tri*.py` | TRICERATOPS FPP/NFPP (10 runs, mean ± std), optionally with speckle contrast curves. |
| Deep vetting | `deepvet.py` | TCE cross-match, literature (SIMBAD, arXiv, ADS), centroids, Gaia, other pipelines, CTOI export. |
| Reporting | `report.py`, `summary.py`, `export_cand.py` | Ranked candidate table, vetting sheets (PNG + JSON), novelty checks, CTOI submission files. |
| Orchestration | `orchestrator.py` | Runs every stage overnight with resume-on-restart, a watchdog (health, disk), and a morning report. |

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
nohup .venv/bin/python orchestrator.py > logs/orchestrator.out 2>&1 &
```

Or run stages yourself, e.g. `python run_search.py A --limit 50`, then `python vet_all.py`.
Set `ADS_API_TOKEN` to enable ADS full-text novelty checks. Deep vetting reads its candidate list from `candidates.json` (not tracked).

Data, caches, checkpoints and results stay local (`cache/`, `state/`, `results/` are git-ignored). Candidate results are not published here.

## Built with

Python, NumPy/SciPy, Astropy, astroquery, lightkurve, Transit Least Squares, wotan, batman, celerite2, TRICERATOPS. Developed with Claude Code.

## License

MIT
