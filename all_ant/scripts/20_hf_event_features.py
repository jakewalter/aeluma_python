#!/usr/bin/env python3
"""
Step 20: Waveform measurements for every Regional_Antarctic_HF event of a year, plus quiet-time noise windows.

Per event
  * step-12 audit: 1-4 Hz envelope peak-time moveout on stations <= 1000 km -> confirmed / weak / questionable
  * per-station features on the nearest stations (<= 400 km, up to 6 with data, BHZ 20 Hz), measured in a
    signal window (P - 2 s to S + 30 s, from our origin and the event-station distance) against a pre-P
    noise window of the same length:
      band_<f>   noise-corrected amplitude in 8 log-spaced bands, 0.5-9 Hz (sqrt of energy difference)
      snr_max    largest band amplitude SNR
      fi         frequency index log10(A 4-8 Hz / A 1-2 Hz)
      lf         log10(A 0.5-1 Hz / A 1-4 Hz)
      centroid   spectral centroid (Hz) of the noise-corrected spectrum, 1-9 Hz
      slope      log-log spectral slope over bands with SNR >= 2
      dur        seconds the 2-8 Hz envelope (1 s smoothing) is above 2x its noise median, P-2 s to P+200 s
      rise       (peak time - first exceedance) / (last exceedance - first exceedance)
      ps         log10(max P-window envelope / max S-window envelope), stations >= 30 km
      kurt       kurtosis of the 2-8 Hz trace in the signal window
Noise windows: catalog event locations at quiet times (no Stage-1 detection within 500 km or Pena event within +-10 min, no
USGS M>=4.5 in the preceding hour), measured the same way.

Outputs: results/hf_features/<year>/hf_audit_<year>.csv (one row per event / noise window)
         results/hf_features/<year>/hf_station_features_<year>.csv (one row per event-station)
Usage:   python 20_hf_event_features.py --year 2016 [--months 2 ... 12] [--n-noise 300] [--workers 12]
"""

import argparse
import os
import sys
import runpy
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from scipy.signal import hilbert
from scipy.stats import kurtosis

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import allant_config as C  # noqa: E402  (central paths; see all_ant/allant_config.py)
BASE_DIR = C.ALLANT_DIR
AUD = runpy.run_path(os.path.join(BASE_DIR, "scripts", "12_audit_strong_path.py"), run_name="audit")
RESULTS_DIR = C.RESULTS_DIR
MONTHLY_DIR = os.path.join(RESULTS_DIR, "monthly")
DATA_ROOT = C.DATA_ROOT
PENA_CSV = C.PENA_CSV
load_window, bandpass_np = AUD["load_window"], AUD["bandpass_np"]

FS = 20.0
PRE, POST = 90.0, 240.0
MAX_KM, N_STA = 400.0, 6
VP, VS = 6.2, 3.6
BANDS = [(0.5, 0.75), (0.75, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0), (6.0, 9.0)]
BAND_NAMES = [f"band_{lo:g}_{hi:g}" for lo, hi in BANDS]


def gc_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = (np.radians(np.asarray(v, float)) for v in (la1, lo1, la2, lo2))
    c = np.sin(la1) * np.sin(la2) + np.cos(la1) * np.cos(la2) * np.cos(lo1 - lo2)
    return 6371.0 * np.arccos(np.clip(c, -1.0, 1.0))


def band_energy(x, fs):
    n = len(x)
    if n < 32:
        return None, None, None
    w = np.hanning(n)
    spec = np.abs(np.fft.rfft((x - x.mean()) * w)) ** 2 / (np.sum(w ** 2) * fs)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    return f, spec, np.array([spec[(f >= lo) & (f < hi)].mean() if np.any((f >= lo) & (f < hi)) else np.nan
                              for lo, hi in BANDS])


def station_features(x, d):
    """Spectral and envelope features of one 20 Hz trace starting PRE s before the origin."""
    x = np.asarray(x, float)
    x = x - np.median(x)
    tp, ts = PRE + max(d / VP - 2.0, 0.0), PRE + d / VS
    s0, s1 = int(tp * FS), int(min(len(x), (ts + 30.0) * FS))
    L = s1 - s0
    n1 = s0 - int(5 * FS)
    n0 = max(0, n1 - L)
    if L < int(10 * FS) or n1 - n0 < int(10 * FS):
        return None
    fs_, ss, Es = band_energy(x[s0:s1], FS)
    fn_, sn, En = band_energy(x[n0:n1], FS)
    if Es is None or En is None or not np.all(np.isfinite(En)) or np.any(En <= 0):
        return None
    snr = np.sqrt(Es / En)
    A = np.sqrt(np.clip(Es - En, 0, None))
    out = {f"{k}": float(v) for k, v in zip(BAND_NAMES, A)}
    out["snr_max"] = float(np.nanmax(snr))
    for k, v in zip(BAND_NAMES, snr):
        out["snr_" + k[5:]] = float(v)

    def bmean(lo, hi):
        m = [A[i] for i, (a, b) in enumerate(BANDS) if a >= lo and b <= hi]
        return float(np.mean(m)) if m else np.nan

    hi_, lo_, lf_, mid_ = bmean(4, 9), bmean(1, 2), bmean(0.5, 1), bmean(1, 4)
    out["fi"] = float(np.log10(hi_ / lo_)) if hi_ > 0 and lo_ > 0 else np.nan
    out["lf"] = float(np.log10(lf_ / mid_)) if lf_ > 0 and mid_ > 0 else np.nan
    # spectral centroid of noise-corrected spectrum (interpolate noise PSD to the signal grid)
    snoise = np.interp(fs_, fn_, sn)
    a = np.sqrt(np.clip(ss - snoise * 1.0, 0, None))
    m = (fs_ >= 1.0) & (fs_ <= 9.0)
    out["centroid"] = float(np.sum(fs_[m] * a[m]) / np.sum(a[m])) if np.sum(a[m]) > 0 else np.nan
    good = (snr >= 2.0) & (A > 0)
    if good.sum() >= 3:
        fc = np.array([np.sqrt(lo * hi) for lo, hi in BANDS])[good]
        out["slope"] = float(np.polyfit(np.log10(fc), np.log10(A[good]), 1)[0])
    else:
        out["slope"] = np.nan
    # envelope features (2-8 Hz)
    try:
        y = bandpass_np(x, FS, 2.0, 8.0, order=4)
    except Exception:
        return out
    env = np.convolve(np.abs(hilbert(y)), np.ones(int(FS)) / FS, mode="same")
    nmed = float(np.median(env[n0:n1]))
    if nmed <= 0:
        return out
    e0, e1 = int(max(0, tp - 2) * FS), int(min(len(env), (tp + 200) * FS))
    above = env[e0:e1] > 2.0 * nmed
    out["dur"] = float(above.sum() / FS)
    if above.any():
        idx = np.flatnonzero(above)
        i_on, i_end = int(idx[0]), int(idx[-1])
        i_pk = int(np.argmax(env[e0:e1]))
        out["rise"] = float(np.clip((i_pk - i_on) / max(i_end - i_on, 1), 0.0, 1.0))
    else:
        out["rise"] = np.nan
    if d >= 30.0:
        pw = env[int((tp - 2) * FS):int((tp + 0.5 * (ts - tp) + 1) * FS)]
        sw = env[int((ts - 3) * FS):int(min(len(env), (ts + 15) * FS))]
        out["ps"] = float(np.log10(pw.max() / sw.max())) if len(pw) and len(sw) and sw.max() > 0 else np.nan
    else:
        out["ps"] = np.nan
    out["kurt"] = float(kurtosis(y[s0:s1]))
    return out


def worker(task):
    ev, sc, dir_20hz = task
    aud, _ = AUD["measure"]({"ts": ev["ts"], "lat": ev["lat"], "lon": ev["lon"], "dt": ev["dt"]}, sc, dir_20hz)
    arow = dict(ev_id=ev["ev_id"], group=ev["group"], **{f"aud_{k}": v for k, v in aud.items()})
    t0 = UTCDateTime(int(ev["ts"]))
    stas = sorted((float(gc_km(ev["lat"], ev["lon"], la, lo)), ns) for ns, (la, lo) in sc.items())
    srows = []
    for d, ns in stas:
        if d > MAX_KM or len(srows) >= N_STA:
            break
        net, sta = ns.split(".")
        x = load_window(dir_20hz, t0 - PRE, PRE + POST, net, sta, "BHZ", FS)
        if x is None or not np.any(x):
            continue
        try:
            f = station_features(x, d)
        except Exception:
            f = None
        if f is None:
            continue
        srows.append(dict(ev_id=ev["ev_id"], group=ev["group"], sta=ns, dist_km=d, **f))
    arow["n_feat_sta"] = len(srows)
    return arow, srows


def load_events(year, months, n_noise, seed=0):
    rng = np.random.default_rng(seed)
    if os.path.exists(PENA_CSV):     # optional: only used to keep noise windows off catalogued events
        pena = pd.read_csv(PENA_CSV, comment="#")
        pena["ts"] = pd.to_datetime(pena["time"], errors="coerce").dt.as_unit("ns").astype("int64") // 10**9
    else:
        pena = pd.DataFrame({"ts": np.array([], dtype="int64")})
    ev, noise_src = [], []
    for m in months:
        ym = f"{year}{m:02d}"
        md = os.path.join(MONTHLY_DIR, ym)
        v = pd.read_csv(os.path.join(md, f"verified_catalog_{ym}.csv"))
        v = v[v.category == "Regional_Antarctic_HF"].reset_index(drop=True)
        s1 = pd.read_csv(os.path.join(md, f"stage1_flag6_{ym}.csv"))
        usgs = pd.read_csv(os.path.join(md, f"usgs_{ym}_m4.csv"))
        if "ts" not in usgs.columns:
            usgs["ts"] = pd.to_datetime(usgs["time"]).dt.as_unit("ns").astype("int64") // 10**9
        for i, r in v.iterrows():
            ev.append(dict(ev_id=f"{ym}_{i:04d}", group="event", ym=ym, ts=int(r.ts), dt=r["dt"], lat=r.lat, lon=r.lon,
                           method=r.method, n_sta=r.n_sta, metric_val=r.metric_val, notes=r.notes))
        noise_src.append((ym, v, s1, usgs))
    n_per = int(np.ceil(n_noise / len(months)))
    for ym, v, s1, usgs in noise_src:
        pick = rng.choice(len(v), min(n_per, len(v)), replace=False) if len(v) else []
        for k, i in enumerate(pick):
            r = v.iloc[i]
            for sh in rng.permutation([5, 7, 9, -5, -7, -9]):
                t = int(r.ts) + int(sh) * 3600
                j = np.abs(s1.ts.values - t) <= 600
                if (j.any() and (gc_km(r.lat, r.lon, s1.lat.values[j], s1.lon.values[j]) <= 500).any()) \
                        or (np.abs(pena.ts.values - t) <= 600).any():
                    continue
                if ((usgs.mag >= 4.5) & (usgs.ts <= t) & (usgs.ts >= t - 3600)).any():
                    continue
                if t // 86400 * 86400 < pd.Timestamp(f"{ym}01").value // 10**9 or \
                        t >= (pd.Timestamp(f"{ym}01") + pd.offsets.MonthBegin(1)).value // 10**9:
                    continue  # stay inside the month whose data folder we read
                ev.append(dict(ev_id=f"{ym}_n{k:03d}", group="noise", ym=ym, ts=t,
                               dt=str(UTCDateTime(t))[:19].replace("T", " "), lat=r.lat, lon=r.lon))
                break
    return pd.DataFrame(ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2016)
    ap.add_argument("--months", type=int, nargs="+", default=list(range(2, 13)))
    ap.add_argument("--n-noise", type=int, default=300)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--monthly", action="store_true",
                    help="write one part file per month to hf_features/<year>/parts/ (skips months already done; "
                         "--n-noise is then per month). Script 21 merges the parts.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out_dir = os.path.join(RESULTS_DIR, "hf_features", str(args.year))
    os.makedirs(out_dir, exist_ok=True)
    if args.monthly:
        part_dir = os.path.join(out_dir, "parts")
        os.makedirs(part_dir, exist_ok=True)
        for m in args.months:
            ym = f"{args.year}{m:02d}"
            pa = os.path.join(part_dir, f"hf_audit_{ym}.csv")
            if os.path.exists(pa) and not args.overwrite:
                print(f"[{ym}] features already done -> {pa}", flush=True)
                continue
            run(args.year, [m], args.n_noise, args.workers, pa,
                os.path.join(part_dir, f"hf_station_features_{ym}.csv"))
        return
    run(args.year, args.months, args.n_noise, args.workers, os.path.join(out_dir, f"hf_audit_{args.year}.csv"),
        os.path.join(out_dir, f"hf_station_features_{args.year}.csv"))


def run(year, months, n_noise, workers, audit_csv, station_csv):
    E = load_events(year, months, n_noise)
    if E.empty:
        print(f"no HF events in {months} of {year}: writing empty feature files", flush=True)
        pd.DataFrame().to_csv(station_csv, index=False)
        pd.DataFrame(columns=["ev_id", "group", "ym"]).to_csv(audit_csv, index=False)
        return
    print(f"{(E.group == 'event').sum()} HF events, {(E.group == 'noise').sum()} noise windows", flush=True)
    tasks = []
    for ym, g in E.groupby("ym"):
        sc, dir_20hz = AUD["month_ctx"](ym)
        tasks += [(r._asdict(), sc, dir_20hz) for r in g.itertuples(index=False)]
    arows, srows = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (a, s) in enumerate(ex.map(worker, tasks, chunksize=4)):
            arows.append(a)
            srows += s
            if (k + 1) % 250 == 0:
                print(f"  {k + 1}/{len(tasks)}", flush=True)
    A = E.merge(pd.DataFrame(arows), on=["ev_id", "group"], how="left")
    # station features first: the audit file is the "month done" marker
    pd.DataFrame(srows).to_csv(station_csv, index=False)
    A.to_csv(audit_csv, index=False)
    print(A.groupby("group").aud_class.value_counts().unstack(fill_value=0))
    print(f"station-feature rows: {len(srows)}")


if __name__ == "__main__":
    main()
