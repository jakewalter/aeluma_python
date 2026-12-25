#!/usr/bin/env python
"""
Master driver for the all_ant multi-FDSN Antarctic catalog: one command per year range, resumable,
runs the same way on the lab workstation and on a cloud instance (EarthScope GeoLab).

Per month (in order):
  pipeline   scripts/run_year_all_ant.py --alt-origins: download (EarthScope + international FDSN),
             AELUMA Stage 1 (flag 6) + fixed-velocity re-refinement, Stage B back-projection, LP, stack,
             templates -> results/monthly/YYYYMM/verified_catalog_YYYYMM.csv
  features   scripts/20_hf_event_features.py --monthly: waveform audit + per-station spectral features for
             every HF event and a set of quiet noise windows -> results/hf_features/YYYY/parts/
  cleanup    (only with --delete-raw) remove the month's miniSEED files once both steps above are done;
             the small Stage-1 text products (triadsraw, SourceLocs, StationXML) are kept

Per year (after its months):
  pena       scripts/11_compare_pena_catalog.py (tag YYYY_prod) if the Pena Castro et al. catalog is present
  confidence scripts/21_hf_confidence_and_clusters.py: rule tiers (confirmed / probable / weak+),
             TPR/FPR calibration, Gaussian-mixture feature clusters, fig14 + fig15
  overlap    scripts/22_pena_overlap.py (fig16) if the Pena catalog covers the year
  figures    scripts/17_make_2016_hf_lp_figure.py with ALLANT_YEAR=YYYY (fig11)
  export     results/final/all_ant_catalog_YYYY.csv: HF + LP catalog with confidence tier, provenance and
             cluster columns, plus a README-style column dictionary

Every step is skipped when its output already exists (pipeline: month completion flag; features: part file;
year steps rerun quickly and are always redone unless --steps leaves them out). Logs go to
results/logs/YYYY/<step>_<YYYYMM>.log.

Examples
  python all_ant/run_all_ant.py --years 2016 --months 2 3 --workers 12 --dry-run
  python all_ant/run_all_ant.py --years 2010-2012 --workers 16 --delete-raw
  python all_ant/run_all_ant.py --years 2016 --steps confidence overlap figures export
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allant_config as C  # noqa: E402

MONTH_STEPS = ["pipeline", "features", "cleanup"]
YEAR_STEPS = ["pena", "confidence", "overlap", "figures", "export"]
ALL_STEPS = MONTH_STEPS + YEAR_STEPS
PENA_YEARS = (2000, 2020)          # span of the Pena Castro et al. catalog
NOISE_PER_MONTH = 25               # ~300 noise windows per year for the FPR calibration


def parse_years(tokens):
    years = []
    for t in tokens:
        if "-" in t:
            a, b = t.split("-")
            years += list(range(int(a), int(b) + 1))
        else:
            years.append(int(t))
    return years


def script(name):
    return os.path.join(C.SCRIPTS_DIR, name)


class Runner:
    def __init__(self, args):
        self.args = args
        self.env = dict(os.environ, ALLANT_DATA_ROOT=args.data_root, PYTHONUNBUFFERED="1")
        self.failed = []
        self.n_worked = 0

    def run(self, step, tag, cmd, year):
        log_dir = os.path.join(C.RESULTS_DIR, "logs", str(year))
        log = os.path.join(log_dir, f"{step}_{tag}.log")
        print(f"\n=== [{step} {tag}] {' '.join(cmd)}", flush=True)
        if self.args.dry_run:
            return True
        os.makedirs(log_dir, exist_ok=True)
        t0 = time.time()
        env = dict(self.env, ALLANT_YEAR=str(year))
        with open(log, "a") as fh:
            fh.write(f"\n##### {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd)}\n")
            fh.flush()
            p = subprocess.Popen(cmd, cwd=C.REPO_ROOT, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                fh.write(line)
                if not self.args.quiet:
                    sys.stdout.write(line)
            rc = p.wait()
        dt = (time.time() - t0) / 60
        status = "ok" if rc == 0 else f"FAILED (exit {rc})"
        print(f"=== [{step} {tag}] {status} in {dt:.1f} min  (log: {log})", flush=True)
        if rc != 0:
            self.failed.append(f"{step} {tag}")
        return rc == 0


# ---------------------------------------------------------------------------------------------- months
def month_done(ym):
    d = os.path.join(C.MONTHLY_DIR, ym)
    return os.path.exists(os.path.join(d, ".month_verified_complete")) and \
        os.path.exists(os.path.join(d, f"verified_catalog_{ym}.csv"))


def features_done(year, ym):
    return os.path.exists(os.path.join(C.RESULTS_DIR, "hf_features", str(year), "parts", f"hf_audit_{ym}.csv"))


def raw_present(data_root, ym):
    return bool(glob.glob(os.path.join(data_root, ym, "mseed_20hz", "*", "*.mseed")))


def delete_raw(data_root, ym, dry):
    """Remove miniSEED waveforms of a month; keep Stage-1 text products and StationXML."""
    files = glob.glob(os.path.join(data_root, ym, "mseed_*hz", "*", "*.mseed"))
    size = sum(os.path.getsize(f) for f in files) / 1e9
    print(f"=== [cleanup {ym}] removing {len(files)} miniSEED files ({size:.1f} GB)", flush=True)
    if not dry:
        for f in files:
            os.remove(f)
        open(os.path.join(data_root, ym, ".raw_deleted"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))


def refresh_earthscope_token(dry):
    """EarthScope access tokens expire after hours; the pipeline reads the token file at each month's
    download, so refresh it first when the EarthScope CLI is installed (best effort)."""
    es = shutil.which("es")
    if not es or dry:
        return
    # get-access-token refreshes the stored token when it is near expiry; its output (the token) is discarded
    r = subprocess.run([es, "user", "get-access-token"], capture_output=True, text=True)
    print(f"--- EarthScope token refresh: {'ok' if r.returncode == 0 else 'failed (' + r.stderr.strip()[:120] + ')'}",
          flush=True)


def legacy_month(ym):
    """January 2016 of the original benchmark lives in results/ (not reprocessed) when present."""
    return ym == "201601" and os.path.exists(os.path.join(C.RESULTS_DIR, "verified_catalog_201601.csv")) \
        and not os.path.isdir(os.path.join(C.MONTHLY_DIR, ym))


def month_complete(year, ym, steps):
    if legacy_month(ym):
        return True
    return ("pipeline" not in steps or month_done(ym)) and ("features" not in steps or features_done(year, ym))


def do_month(year, m, steps):
    """Run the month's steps; returns True if any real work was done (for --max-months)."""
    a = R.args
    ym = f"{year}{m:02d}"
    if legacy_month(ym):
        print(f"--- {ym}: legacy benchmark month (results/verified_catalog_201601.csv); skipped", flush=True)
        return False
    if a.max_months is not None and R.n_worked >= a.max_months and not month_complete(year, ym, steps):
        print(f"--- {ym}: pending (--max-months {a.max_months} reached; rerun to continue)", flush=True)
        return False
    worked = False
    # Cloud servers lose /tmp on restart: a month whose pipeline finished but whose features did not, and whose
    # raw data is gone, is redone from the download (features need the waveforms).
    if ("features" in steps and "pipeline" in steps and not a.dry_run and month_done(ym)
            and not features_done(year, ym) and not raw_present(a.data_root, ym)):
        print(f"--- [{ym}] pipeline done but features missing and raw data gone: redoing the month", flush=True)
        os.remove(os.path.join(C.MONTHLY_DIR, ym, ".month_verified_complete"))
    if "pipeline" in steps:
        if month_done(ym) and not a.force:
            print(f"--- [pipeline {ym}] already complete", flush=True)
        else:
            refresh_earthscope_token(a.dry_run)
            cmd = [sys.executable, script("run_year_all_ant.py"), "--year", str(year), "--months", str(m),
                   "--data-root", a.data_root, "--workers", str(a.workers), "--alt-origins"]
            if a.include_ingv:
                cmd.append("--include-ingv")
            worked = True
            if not R.run("pipeline", ym, cmd, year):
                return worked
    if "features" in steps:
        if features_done(year, ym) and not a.force:
            print(f"--- [features {ym}] already done", flush=True)
        elif not a.dry_run and not month_done(ym):
            print(f"--- [features {ym}] pipeline not complete: skipped", flush=True)
            return worked
        elif not a.dry_run and not raw_present(a.data_root, ym):
            print(f"!!! [features {ym}] raw waveforms are gone ({a.data_root}/{ym}); features need them. "
                  "Rerun the pipeline step with --force to re-download.", flush=True)
            R.failed.append(f"features {ym} (no raw data)")
            return worked
        else:
            cmd = [sys.executable, script("20_hf_event_features.py"), "--year", str(year), "--months", str(m),
                   "--monthly", "--n-noise", str(NOISE_PER_MONTH), "--workers", str(a.workers)]
            if a.force:
                cmd.append("--overwrite")
            worked = True
            if not R.run("features", ym, cmd, year):
                return worked
    if "cleanup" in steps and a.delete_raw:
        if a.dry_run or (month_done(ym) and features_done(year, ym)):
            delete_raw(a.data_root, ym, a.dry_run)
        else:
            print(f"--- [cleanup {ym}] kept raw data: pipeline/features not both complete", flush=True)
    return worked


# ---------------------------------------------------------------------------------------------- years
def pena_covers(year):
    return C.have_pena() and PENA_YEARS[0] <= year <= PENA_YEARS[1]


def export_catalog(year):
    """Final per-year catalog: every verified entry, HF rows annotated with tier / provenance / cluster."""
    import numpy as np
    import pandas as pd
    cum = os.path.join(C.RESULTS_DIR, f"verified_catalog_{year}_cumulative.csv")
    if not os.path.exists(cum):
        print(f"!!! [export {year}] no cumulative catalog ({cum})", flush=True)
        R.failed.append(f"export {year}")
        return
    cat = pd.read_csv(cum)
    cat["band"] = np.where(cat.category == "Regional_Antarctic_HF", "HF", "LP")
    cat["tier"] = np.where(cat.band == "HF", "untiered", "")
    cat["provenance"] = ""
    cat["cluster"] = -1
    f = os.path.join(C.RESULTS_DIR, "hf_features", str(year), f"hf_events_{year}.csv")
    if os.path.exists(f):
        T = pd.read_csv(f)
        T = T[T.group == "event"]
        tier = np.where(T.pass_confirmed, "confirmed",
                        np.where(T.pass_probable, "probable", np.where(T["pass_weak+"], "weak", "candidate")))
        key = list(zip(T.ts.astype(int), T.lat.round(3)))
        look = {k: (t, p, c) for k, t, p, c in zip(key, tier, T.get("prov", ""), T.get("cluster", -1))}
        hf = cat.band == "HF"
        vals = [look.get((int(t), round(la, 3))) for t, la in zip(cat.ts[hf], cat.lat[hf])]
        cat.loc[hf, "tier"] = [v[0] if v else "untiered" for v in vals]
        cat.loc[hf, "provenance"] = [v[1] if v else "" for v in vals]
        cat.loc[hf, "cluster"] = [int(v[2]) if v and pd.notna(v[2]) else -1 for v in vals]
    out_dir = os.path.join(C.RESULTS_DIR, "final")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"all_ant_catalog_{year}.csv")
    cat.to_csv(out, index=False)
    n = cat.groupby(["band", "tier"]).size()
    print(f"=== [export {year}] {len(cat)} entries -> {out}\n{n.to_string()}", flush=True)


def do_year(year, steps):
    a = R.args
    py = sys.executable
    if "pena" in steps:
        if pena_covers(year):
            R.run("pena", str(year), [py, script("11_compare_pena_catalog.py"), "--months", str(year),
                                      "--tag", f"{year}_prod"], year)
        else:
            print(f"--- [pena {year}] Pena catalog absent or year outside {PENA_YEARS}: skipped", flush=True)
    if "confidence" in steps:
        feat = os.path.join(C.RESULTS_DIR, "hf_features", str(year))
        if a.dry_run or glob.glob(os.path.join(feat, "parts", "hf_audit_*.csv")) or \
                os.path.exists(os.path.join(feat, f"hf_audit_{year}.csv")):
            R.run("confidence", str(year), [py, script("21_hf_confidence_and_clusters.py"), "--year", str(year)], year)
        else:
            print(f"--- [confidence {year}] no feature files yet: skipped", flush=True)
    if "overlap" in steps:
        if pena_covers(year):
            R.run("overlap", str(year), [py, script("22_pena_overlap.py"), "--year", str(year)], year)
        else:
            print(f"--- [overlap {year}] Pena catalog absent or year outside {PENA_YEARS}: skipped", flush=True)
    if "figures" in steps:
        R.run("figures", str(year), [py, script("17_make_2016_hf_lp_figure.py")], year)
    if "export" in steps:
        print(f"\n=== [export {year}]", flush=True)
        if not a.dry_run:
            export_catalog(year)


def print_status(years, months, data_root):
    print(f"results: {C.RESULTS_DIR}\n")
    print("month   pipeline features raw-data   HF   LP")
    for y in years:
        for m in months:
            ym = f"{y}{m:02d}"
            if legacy_month(ym):
                print(f"{ym}  legacy")
                continue
            n_hf = n_lp = ""
            v = os.path.join(C.MONTHLY_DIR, ym, f"verified_catalog_{ym}.csv")
            if month_done(ym) and os.path.getsize(v) > 5:
                import pandas as pd
                c = pd.read_csv(v)
                n_hf = int((c.category == "Regional_Antarctic_HF").sum())
                n_lp = len(c) - n_hf
            print(f"{ym}  {'done' if month_done(ym) else '-':8s} {'done' if features_done(y, ym) else '-':8s} "
                  f"{'yes' if raw_present(data_root, ym) else '-':8s} {n_hf!s:>4} {n_lp!s:>4}")
        f = os.path.join(C.RESULTS_DIR, "final", f"all_ant_catalog_{y}.csv")
        print(f"{y} export: {'yes' if os.path.exists(f) else 'not yet'}\n")


def preflight(args):
    print(f"repo         {C.REPO_ROOT}\ndata root    {args.data_root}\nresults      {C.RESULTS_DIR}\n"
          f"figures      {C.FIG_DIR}\nPena catalog {C.PENA_CSV} ({'found' if C.have_pena() else 'missing: skipped steps'})")
    ok = True
    try:
        import beam.core.backprojection  # noqa: F401
        print(f"beam         {os.path.dirname(os.path.dirname(beam.core.backprojection.__file__))}")
    except ImportError as e:
        print(f"!!! beam not importable ({e}): pip install it or set BEAM_DIR")
        ok = False
    if not os.path.exists(C.EARTHSCOPE_TOKEN_PATH):
        print(f"!!! EarthScope token missing ({C.EARTHSCOPE_TOKEN_PATH}): run `es login` (earthscope-cli) "
              "or set EARTHSCOPE_TOKEN; EarthScope downloads will be anonymous/limited")
    if not os.path.exists(C.MASTER_TPL_NPZ):
        print(f"!!! master templates missing ({C.MASTER_TPL_NPZ})")
        ok = False
    os.makedirs(args.data_root, exist_ok=True)
    free = shutil.disk_usage(args.data_root).free / 1e9
    per_year = 5.0 if args.delete_raw else 60.0
    print(f"free disk    {free:.0f} GB at data root (~{per_year:.0f} GB per processed year"
          f"{' with --delete-raw' if args.delete_raw else '; use --delete-raw to keep ~5 GB'})")
    return ok


def main():
    global R
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", nargs="+", required=True, help="e.g. 2016, or 2010-2015 2018")
    ap.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
    ap.add_argument("--steps", nargs="+", default=ALL_STEPS, choices=ALL_STEPS)
    ap.add_argument("--data-root", default=C.DATA_ROOT)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--include-ingv", action="store_true", help="also download 100 Hz INGV (slow)")
    ap.add_argument("--delete-raw", action="store_true",
                    help="delete each month's miniSEED once its pipeline + features are done")
    ap.add_argument("--force", action="store_true", help="redo month steps even if their outputs exist")
    ap.add_argument("--max-months", type=int, default=None,
                    help="process at most this many pending months, then stop (bounded runs on cloud servers)")
    ap.add_argument("--status", action="store_true", help="show which months are done and exit")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--quiet", action="store_true", help="log subprocess output to files only")
    args = ap.parse_args()
    args.data_root = os.path.abspath(os.path.expanduser(args.data_root))
    R = Runner(args)
    if args.status:
        print_status(parse_years(args.years), args.months, args.data_root)
        return
    if not preflight(args) and not args.dry_run:
        sys.exit("preflight failed")
    years = parse_years(args.years)
    t0 = time.time()
    for y in years:
        print(f"\n################ {y} ################", flush=True)
        msteps = [s for s in args.steps if s in MONTH_STEPS]
        if msteps:
            for m in args.months:
                if do_month(y, m, msteps):
                    R.n_worked += 1
        ysteps = [s for s in args.steps if s in YEAR_STEPS]
        pending = [m for m in args.months if msteps and not month_complete(y, f"{y}{m:02d}", msteps)]
        if ysteps and pending and not args.dry_run:
            print(f"--- [{y}] year-level steps deferred: months {pending} not complete yet", flush=True)
        elif ysteps:
            do_year(y, ysteps)
    print(f"\nDone {years} in {(time.time() - t0) / 3600:.2f} h.", flush=True)
    if R.failed:
        print("Failed steps:\n  " + "\n  ".join(R.failed), flush=True)
        sys.exit(1)


R = None
if __name__ == "__main__":
    main()
