"""Overnight orchestrator: runs the whole order of work unattended, resumably.

    nohup .venv/bin/python orchestrator.py > logs/orchestrator.out 2>&1 &

Stages (state/orchestrator.json remembers which are done, so a restart resumes):
  A_download -> A_search -> A_vet -> A_summary -> B_prepare -> B_search -> B_vet -> B_summary
  -> C_search -> C_vet -> C_summary -> final
Watchdog thread: every 30 min health/disk check; every 60 min progress.log + morning_report.md;
immediate vetting sheet + progress line for anything that passes vetting steps 1-9.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
PY = os.path.join(ROOT, ".venv", "bin", "python")
LOGS = os.path.join(ROOT, "logs")
STATE = os.path.join(ROOT, "state")
RES = os.path.join(ROOT, "results")
for d in (LOGS, RES):
    os.makedirs(d, exist_ok=True)
STAGE_FILE = os.path.join(STATE, "orchestrator.json")
PROGRESS = os.path.join(RES, "progress.log")
N_A, N_B = 4953, 2000
STAGES = ["A_download", "A_search", "A_vet", "A_summary", "B_prepare", "B_search", "B_vet", "B_summary",
          "C_search", "C_vet", "C_summary", "final"]
problems = []
# survivors alerted by an earlier run: redrawing all their sheets after a restart would block the battery guard for an hour
alerted = {os.path.basename(p)[6:-4] for p in glob.glob(os.path.join(RES, "ALERT_*.txt"))}
_lock = threading.Lock()
WORKERS_FILE = os.path.join(STATE, "workers.txt")
CPU_SAMPLES = []  # (time, total CPU %) sampled every 2 min
ENV = dict(os.environ, **{v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")})
_current = {"proc": None}


POWER = {"paused": False}


def battery():
    """(percent, on_ac) from pmset."""
    import re
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    m = re.search(r"(\d+)%", out)
    return (int(m.group(1)) if m else 100), ("AC Power" in out)


def _signal_jobs(sig):
    import signal as _s
    p = _current["proc"]
    if p is not None and p.poll() is None:
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            pass
    for pat in ("run_search.py", "hunt_c.py", "vet_all.py", "step4_triceratops.py"):
        for pid in subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True).stdout.split():
            try:
                os.killpg(os.getpgid(int(pid)), sig)
            except Exception:
                pass


def charger_watts():
    import re
    out = subprocess.run(["pmset", "-g", "ac"], capture_output=True, text=True).stdout
    m = re.search(r"Wattage = (\d+)W", out)
    return int(m.group(1)) if m else 0


def power_governor():
    """Weak charger (< 30 W) cannot sustain the load: pause all compute below 25% battery, resume at >= 45%.
    With a real charger (>= 30 W) never pause, and resume immediately if paused."""
    import signal as _s
    pct, ac = battery()
    watts = charger_watts()
    if ac and watts >= 30:
        if POWER["paused"]:
            _signal_jobs(_s.SIGCONT)
            POWER["paused"] = False
            olog(f"{watts} W charger detected (battery {pct}%) - compute RESUMED")
    thr = json.load(open(os.path.join(STATE, "power.json"))) if os.path.exists(os.path.join(STATE, "power.json")) else {}
    lo, hi = thr.get("pause_below", 25), thr.get("resume_at", 45)
    if ac and watts >= 30:
        pass
    elif not POWER["paused"] and pct < lo:
        _signal_jobs(_s.SIGSTOP)
        POWER["paused"] = True
        problem(f"battery {pct}% ({'AC' if ac else 'battery'}) - compute PAUSED until >= {hi}% (charger is only {watts} W)")
    elif POWER["paused"] and pct >= hi:
        _signal_jobs(_s.SIGCONT)
        POWER["paused"] = False
        olog(f"battery {pct}% - compute RESUMED")
    with open(os.path.join(LOGS, "power.log"), "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M')} battery {pct}% ac={ac} charger={watts}W paused={POWER['paused']}\n")


def workers():
    try:
        return int(open(WORKERS_FILE).read().strip())
    except Exception:
        return 6


def cpu_sampler():
    """Whole-machine CPU % (100 - idle) from `top`, every 2 minutes."""
    import re
    while True:
        try:
            out = subprocess.run(["top", "-l", "2", "-n", "0", "-s", "2"], capture_output=True, text=True, timeout=30).stdout
            idle = re.findall(r"CPU usage:.*?([\d.]+)% idle", out)
            if idle:
                with _lock:
                    CPU_SAMPLES.append((time.time(), 100 - float(idle[-1])))
                    del CPU_SAMPLES[:-60]
        except Exception:
            pass
        time.sleep(120)


def cpu_hour_avg():
    with _lock:
        v = [c for t, c in CPU_SAMPLES if time.time() - t < 3600]
    return sum(v) / len(v) if v else float("nan")


def now():
    return time.strftime("%Y-%m-%d %H:%M")


def olog(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(os.path.join(LOGS, "orchestrator.log"), "a") as fh:
        fh.write(line + "\n")


def problem(msg):
    with _lock:
        problems.append(f"{time.strftime('%H:%M')} {msg}")
    olog("PROBLEM: " + msg)


def state():
    return json.load(open(STAGE_FILE)) if os.path.exists(STAGE_FILE) else {"done": {}, "started": now()}


def mark(stage):
    s = state()
    s["done"][stage] = now()
    json.dump(s, open(STAGE_FILE, "w"), indent=1)
    olog(f"=== stage {stage} done")


def running(pattern):
    """True if a *python* process runs `pattern` (ignores shells that merely mention it)."""
    out = subprocess.run(["ps", "-Ao", "command"], capture_output=True, text=True).stdout.splitlines()
    return any(pattern in l and l.split()[0].endswith(("python", "python3", "python3.11")) for l in out)


def run(args, logname, tries=3):
    """Run a pipeline step (nohup-style, own log); retry on non-zero exit (everything is resumable)."""
    for i in range(tries):
        olog(f"run: {' '.join(args)} (attempt {i + 1}/{tries}) -> logs/{logname}")
        with open(os.path.join(LOGS, logname), "a") as fh:
            p = subprocess.Popen(["nice", "-n", "10", PY, "-W", "ignore"] + args, stdout=fh, stderr=subprocess.STDOUT,
                                 cwd=ROOT, env=ENV, start_new_session=True)
            _current["proc"] = p
            rc = p.wait()
            _current["proc"] = None
        if rc == 0:
            return True
        problem(f"{args[0]} exited {rc} (attempt {i + 1}); see logs/{logname}")
        time.sleep(30)
    problem(f"{' '.join(args)} failed {tries} times - skipping this step")
    return False


def wait_for(pattern, what):
    while running(pattern):
        time.sleep(60)
    olog(f"{what} no longer running")


# ------------------------------------------------------------------ bookkeeping
def n_json(d):
    return len(glob.glob(os.path.join(STATE, d, "*.json")))


def search_counts(h):
    sig = acc = err = 0
    for p in glob.glob(os.path.join(STATE, h, "*.json")):
        try:
            r = json.load(open(p))
        except Exception:
            continue
        if r.get("status") in ("error", "timeout"):
            err += 1
        for s in r.get("signals", []):
            sig += 1
            acc += bool(s.get("accepted"))
    return sig, acc, err


def vet_reports():
    out = []
    for p in glob.glob(os.path.join(STATE, "vet", "*.json")):
        try:
            r = json.load(open(p))
            if r.get("known_status") == "KNOWN" and not r.get("kill_step"):
                r["kill_step"], r["passed_all"] = "1_known", False
            out.append(r)
        except Exception:
            pass
    return out


def eta(h, total):
    files = glob.glob(os.path.join(STATE, h, "*.json"))
    if not files:
        return "n/a"
    t = time.time()
    recent = [f for f in files if t - os.path.getmtime(f) < 3600]
    if not recent:
        return "stalled?" if len(files) < total else "done"
    left = total - len(files)
    if left <= 0:
        return "done"
    return time.strftime("%H:%M", time.localtime(t + left / len(recent) * 3600))


def stage_of(rep):
    if rep.get("passed_all"):
        tp = os.path.join(STATE, "tri", f"{rep['key']}.json")
        return "passed steps 1-9" + ("; TRICERATOPS done" if os.path.exists(tp) else "; TRICERATOPS pending")
    passed = [k for k, v in rep.get("steps", {}).items() if v.get("passed")]
    return f"failed at {rep.get('kill_step')} (passed {len(passed)} steps)"


def best(reps):
    def key(r):
        return (bool(r.get("passed_all")), len([1 for v in r.get("steps", {}).values() if v.get("passed")]),
                float(r.get("snr_box") or r.get("snr") or 0))
    alive = [r for r in reps if r.get("known_status") != "KNOWN" and "steps" in r]
    return max(alive, key=key) if alive else None


def progress_update():
    st = state()
    nA = n_json("A")
    nB = n_json("B")
    c_status = "done" if "C_search" in st["done"] else ("running" if running("hunt_c.py") else "not started")
    sA, aA, eA = search_counts("A")
    sB, aB, eB = search_counts("B")
    reps = vet_reports()
    surv = sum(bool(r.get("passed_all")) for r in reps)
    verr = sum(r.get("kill_step") in ("error", "timeout") for r in reps)
    nC = 0
    for p in glob.glob(os.path.join(STATE, "C", "*.json")):
        try:
            nC += json.load(open(p)).get("n_accepted", 0) or 0
        except Exception:
            pass
    b = best(reps)
    if b:
        bl = (f"TIC {b['tic']}, P = {b.get('period', float('nan')):.4f} d, Rp = {b.get('rp_rearth', float('nan')):.2f} R_earth, "
              f"SNR {float(b.get('snr_box') or b.get('snr') or 0):.1f}, {stage_of(b)}")
    else:
        bl = "none vetted yet"
    with _lock:
        pr = "; ".join(problems[-5:]) or "none"
    txt = (f"[{now()}] Hunt A: {nA}/{N_A:,} searched | ETA {eta('A', 4372)}\n"
           f"       Hunt B: {nB}/{N_B:,} | Hunt C: {c_status}\n"
           f"       Signals found so far: {aA + aB + nC} | Survived vetting: {surv} | Errors/skipped: {eA + eB + verr}\n"
           f"       Best so far: {bl}\n"
           f"       Problems: {pr}\n"
           f"       CPU (avg last hour): {cpu_hour_avg():.0f}% with {workers()} workers | battery {battery()[0]}%, compute {'PAUSED' if POWER['paused'] else 'running'}\n")
    with open(PROGRESS, "a") as fh:
        fh.write(txt)
    olog("progress written")
    return txt


def morning_report():
    import pandas as pd
    st = state()
    reps = vet_reports()
    L = [f"# Morning report — new planet hunt", "", f"_Updated {now()} (regenerated every hour; final version at the end of the run)_", ""]
    L += ["## What finished", ""]
    for s_ in STAGES:
        L.append(f"- {s_}: {'✅ ' + st['done'][s_] if s_ in st['done'] else '⏳ not yet'}")
    L += ["", "## Stars searched", "", "| Hunt | Searched | Target | Status counts |", "|---|---|---|---|"]
    for h, tot in (("A", f"{N_A} (4,372 with 2-min data)"), ("B", "2,000 (batch 1)"), ("C", "multi-year A+B stars")):
        from collections import Counter
        c = Counter()
        for p in glob.glob(os.path.join(STATE, h, "*.json")):
            try:
                c[json.load(open(p)).get("status")] += 1
            except Exception:
                pass
        L.append(f"| {h} | {sum(c.values())} | {tot} | {dict(c)} |")
    L += ["", "## Signals killed at each vetting step (first failure)", ""]
    from dedupe import duplicates
    dup = duplicates(os.path.join(STATE, "vet"))
    if reps:
        df = pd.DataFrame([{"hunt": r.get("hunt"), "kill": "duplicate" if r.get("key") in dup else (r.get("kill_step") or "survived all")}
                           for r in reps])
        tab = df.groupby(["kill", "hunt"]).size().unstack(fill_value=0)
        L.append(tab.to_markdown())
    else:
        L.append("No signals vetted yet.")
    L += ["", "## Top 5 survivors", ""]
    surv = sorted([r for r in reps if r.get("passed_all") and r.get("key") not in dup],
                  key=lambda r: -float(r.get("snr_box") or r.get("snr") or 0))[:5]
    if not surv:
        L.append("None has passed all vetting steps 1-9 yet. Best so far: " +
                 (f"TIC {best(reps)['tic']} ({stage_of(best(reps))})" if best(reps) else "n/a"))
    for r in surv:
        tp = os.path.join(STATE, "tri", f"{r['key']}.json")
        tr = json.load(open(tp)) if os.path.exists(tp) else {}
        sheet = glob.glob(os.path.join(RES, "vetting_sheets", f"TIC{r['tic']}_{r['key']}.png"))
        L.append(f"- **TIC {r['tic']}** (Hunt {r['hunt']}, {r.get('known_status')}): P = {r.get('period', float('nan')):.5f} d, "
                 f"depth {r.get('depth_ppm', float('nan')):.0f} ppm, Rp = {r.get('rp_rearth', float('nan')):.2f} R⊕, SNR {float(r.get('snr_box') or r.get('snr') or 0):.1f}; "
                 f"FPP {tr.get('FPP_mean', 'pending')} NFPP {tr.get('NFPP_mean', 'pending')}; sheet: "
                 + (os.path.relpath(sheet[0], ROOT) if sheet else "pending"))
    trows = []
    for p in glob.glob(os.path.join(STATE, "tri", "*.json")):
        try:
            t = json.load(open(p))
        except Exception:
            continue
        if "FPP_mean" not in t:
            continue
        k = os.path.basename(p)[:-5]
        r = next((x for x in reps if x.get("key") == k), {})
        ok = t["FPP_mean"] < 0.015 and t["NFPP_mean"] < 0.001
        trows.append((t["FPP_mean"], f"| {k} | {r.get('tic')} | {r.get('period', float('nan')):.4f} | {r.get('rp_rearth', float('nan')):.2f} | "
                                     f"{float(r.get('snr_box') or 0):.1f} | {t['FPP_mean']:.3g} ± {t['FPP_std']:.2g} | {t['NFPP_mean']:.3g} ± {t['NFPP_std']:.2g} | "
                                     f"{t['dominant_fp']} | {t.get('FPP_boosted_mean', float('nan')):.3g} | "
                                     f"{'FPP<0.015 & NFPP<0.001 (needs imaging check)' if ok else 'not validated'} |"))
    L += ["", "## TRICERATOPS results so far (10 runs each; best FPP first)", ""]
    if trows:
        L += ["| key | TIC | P (d) | Rp (R⊕) | SNR | FPP | NFPP | dominant FP | FPP boosted (B=25, indicative) | thresholds |",
              "|---|---|---|---|---|---|---|---|---|---|"] + [x[1] for x in sorted(trows)]
    else:
        L.append("None finished yet.")
    hl = os.path.join(RES, "morning_highlights.md")
    if os.path.exists(hl):
        L += ["", open(hl).read().strip()]
    L += ["", "## Still running", ""]
    for pat, lab in (("download.py", "download"), ("run_search.py", "search"), ("vet_all.py", "vetting/TRICERATOPS"),
                     ("hunt_c.py", "Hunt C"), ("summary.py", "summary")):
        if running(pat):
            L.append(f"- {lab} running")
    nxt = [s_ for s_ in STAGES if s_ not in st["done"]]
    L.append(f"- next stages: {', '.join(nxt) if nxt else 'none - all done'}")
    L.append(f"- Hunt A ETA {eta('A', 4372)}; Hunt B ETA {eta('B', 2000)}")
    with _lock:
        if problems:
            L += ["", "## Problems logged", ""] + [f"- {p}" for p in problems[-20:]]
    L += ["", "_Nothing here is claimed as a planet; 'survived' means it passed vetting steps 1-9 only._"]
    open(os.path.join(RES, "morning_report.md"), "w").write("\n".join(L) + "\n")


def check_alerts():
    """Anything that passed steps 1-9: progress line immediately + vetting sheet."""
    for r in vet_reports():
        if r.get("passed_all") and r["key"] not in alerted:
            alerted.add(r["key"])
            with open(PROGRESS, "a") as fh:
                fh.write(f"[{now()}] ALERT: {r['key']} (TIC {r['tic']}, P = {r.get('period', float('nan')):.4f} d, "
                         f"Rp = {r.get('rp_rearth', float('nan')):.2f} R_earth) passed vetting steps 1-9; TRICERATOPS queued\n")
            open(os.path.join(RES, f"ALERT_{r['key']}.txt"), "a").write(f"{now()} passed steps 1-9\n")
            try:
                import report
                df = report.load_candidates(r["hunt"])
                row = df[df["key"] == r["key"]].iloc[0]
                report.sheet(row, r)
                olog(f"vetting sheet made for {r['key']}")
            except Exception as ex:
                problem(f"sheet for {r['key']} failed: {ex}")


def disk_check():
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < 20:
        problem(f"disk low ({free:.1f} GB) - deleting cached TPFs of vetted stars")
        vetted = {str(r["tic"]) for r in vet_reports()}
        n = 0
        for base in (os.path.expanduser("~/.lightkurve/cache"), os.path.expanduser("~/.lightkurve-cache")):
            for p in glob.glob(os.path.join(base, "**", "*tp.fits"), recursive=True) + \
                     glob.glob(os.path.join(base, "**", "*astrocut*.fits"), recursive=True):
                if any(t in os.path.basename(p) for t in vetted) or "astrocut" in p:
                    os.remove(p)
                    n += 1
        olog(f"deleted {n} cached TPF/cutout files; free now {shutil.disk_usage(ROOT).free / 1e9:.1f} GB")
    return free


def watchdog():
    last_prog = 0
    last_disk = 0
    while True:
        try:
            if time.time() - last_disk > 1800:
                disk_check()
                last_disk = time.time()
            power_governor()
            check_alerts()
            if time.time() - last_prog > 3600:
                avg = cpu_hour_avg()
                if avg == avg and avg > 85 and workers() > 5 and time.time() - last_prog < 1e9 and last_prog:
                    open(WORKERS_FILE, "w").write("5")
                    problem(f"CPU avg {avg:.0f}% > 85% - dropping to 5 workers (restarting current job; it resumes)")
                    p = _current["proc"]
                    if p is not None and p.poll() is None:
                        import signal as _sig
                        os.killpg(p.pid, _sig.SIGTERM)
                progress_update()
                morning_report()
                last_prog = time.time()
        except Exception as ex:
            problem(f"watchdog: {ex}")
        time.sleep(60 if POWER["paused"] else 300)


# ------------------------------------------------------------------ stages
def all_searched(h, kind):
    import lcio
    tl = json.load(open(os.path.join(STATE, f"targets_{h}.json")))
    have = [t for t in tl if os.path.exists(lcio.cache_path(t, kind))]
    done = {int(os.path.basename(p)[:-5]) for p in glob.glob(os.path.join(STATE, h, "*.json"))}
    return len([t for t in have if t not in done]) == 0


def stage_A_download():
    if running("download.py A"):
        wait_for("download.py A", "Hunt A download")
    # re-run once: fills in anything that failed or was interrupted (cached stars are skipped)
    run(["download.py", "A"], "download_A.log")


def retry_wall_timeouts(h):
    """Stars killed by the old wall-clock alarm (e.g. during a battery pause) get one more try."""
    n = 0
    for p in glob.glob(os.path.join(STATE, h, "*.json")):
        try:
            if json.load(open(p)).get("status") == "timeout":
                os.remove(p)
                n += 1
        except Exception:
            pass
    if n:
        olog(f"Hunt {h}: {n} wall-clock timeouts queued for one retry")


def stage_search(h, kind):
    if running(f"run_search.py {h}"):
        wait_for(f"run_search.py {h}", f"existing Hunt {h} search")
    retry_wall_timeouts(h)
    for i in range(4):
        if all_searched(h, kind):
            break
        run(["run_search.py", h, "--workers", str(workers())], f"search_{h}.log", tries=1)
    if not all_searched(h, kind):
        problem(f"Hunt {h}: some stars still unsearched after 4 passes")


def stage_vet(h):
    if running("vet_all.py"):
        wait_for("vet_all.py", "existing vetting job")
    run(["vet_all.py", "--hunt", h, "--workers", str(workers())], f"vet_{h}.log")
    n = 0
    for p in glob.glob(os.path.join(STATE, "vet", f"{h}_*.json")):
        try:
            if json.load(open(p)).get("kill_step") == "error":
                os.remove(p)
                n += 1
        except Exception:
            pass
    if n:
        olog(f"Hunt {h}: re-vetting {n} signals that errored")
        run(["vet_all.py", "--hunt", h, "--workers", str(workers())], f"vet_{h}.log")


def stage_B_prepare():
    import lcio
    import pandas as pd
    batch = json.load(open(os.path.join(STATE, "targets_B_batch.json")))
    json.dump(batch, open(os.path.join(STATE, "targets_B.json"), "w"))
    # re-list the 2 stars that picked up a DV report instead of a light curve
    fix = [int(l.split()[1]) for l in open(os.path.join(STATE, "refetch_B.txt")) if l.strip()]
    if fix:
        prods = lcio.list_products(fix, "ffi")
        allp = json.load(open(os.path.join(STATE, "products_B.json")))
        for t in fix:
            allp[str(t)] = {str(s): v for s, v in lcio.choose(prods[t], "ffi").items()}
            if os.path.exists(lcio.cache_path(t, "ffi")):
                os.remove(lcio.cache_path(t, "ffi"))
        json.dump(allp, open(os.path.join(STATE, "products_B.json"), "w"))
    run(["download.py", "B"], "download_B.log")
    # TESScut aperture photometry only for stars with no HLSP at all
    tb = pd.read_csv(os.path.join(STATE, "targets_B.csv")).set_index("ID")
    no = [t for t in json.load(open(os.path.join(STATE, "no_hlsp_B.json"))) if t in set(batch)]
    for t in no:
        if os.path.exists(lcio.cache_path(t, "ffi")):
            continue
        try:
            p = lcio.tesscut_star(t, tb.loc[t, "ra"], tb.loc[t, "dec"])
            olog(f"tesscut TIC {t}: {'ok' if p else 'no data'}")
        except Exception as ex:
            problem(f"tesscut TIC {t} skipped: {ex}")


def main():
    olog("orchestrator start")
    if not os.path.exists(WORKERS_FILE):
        open(WORKERS_FILE, "w").write("6")
    POWER["paused"] = battery()[0] < 45 and any(
        "T" in subprocess.run(["ps", "-o", "stat=", "-p", pid], capture_output=True, text=True).stdout
        for pid in subprocess.run(["pgrep", "-f", "run_search.py"], capture_output=True, text=True).stdout.split())
    threading.Thread(target=cpu_sampler, daemon=True).start()
    time.sleep(5)
    threading.Thread(target=watchdog, daemon=True).start()
    steps = {
        "A_download": stage_A_download,
        "A_search": lambda: stage_search("A", "spoc"),
        "A_vet": lambda: stage_vet("A"),
        "A_summary": lambda: run(["summary.py", "A"], "summary_A.log"),
        "B_prepare": stage_B_prepare,
        "B_search": lambda: stage_search("B", "ffi"),
        "B_vet": lambda: stage_vet("B"),
        "B_summary": lambda: run(["summary.py", "B"], "summary_B.log"),
        "C_search": lambda: run(["hunt_c.py", "--workers", str(workers())], "hunt_C.log"),
        "C_vet": lambda: stage_vet("C"),
        "C_summary": lambda: run(["summary.py", "C"], "summary_C.log"),
        "final": lambda: run(["summary.py"], "summary_all.log"),
    }
    for s_ in STAGES:
        if s_ in state()["done"]:
            continue
        olog(f"=== stage {s_} start")
        try:
            steps[s_]()
        except Exception:
            problem(f"stage {s_} crashed: {traceback.format_exc()[-300:]}")
        mark(s_)
        check_alerts()
        morning_report()
    progress_update()
    morning_report()
    olog("orchestrator finished all stages")


if __name__ == "__main__":
    main()
