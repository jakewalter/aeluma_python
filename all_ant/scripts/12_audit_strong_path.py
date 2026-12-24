#!/usr/bin/env python3
"""
Step 12: Independent waveform audit of strong-path HF events (pipeline v1.1).

Strong-path events already passed near-station SNR + P/S back-projection, so re-running that
oracle would be circular. This audit uses evidence the gates did not use:

  * Moveout: per station (<= 1000 km from our BP location, up to 20 nearest with data), the time
    of the smoothed 1-4 Hz envelope peak is regressed on distance. A local source gives a clean
    linear moveout at crustal / ice velocities; noise bursts and teleseisms give flat or random
    peak times.
  * Controls: (a) standard-path events from the same months (known-good reference) and
    (b) noise windows at the same locations at quiet times (no Stage-1 detection within +-10 min).

Classification (per event):
  confirmed     n_det >= 5, moveout R^2 >= 0.6 and velocity in [1.5, 5.0] km/s
  weak          n_det >= 3 and (R^2 >= 0.4 or velocity in range) but not confirmed
  questionable  otherwise
The thresholds are judged against the control groups printed at the end.

Outputs: all_ant/results/audit_strong_path/<tag>/
  audit_strong_path_<tag>.csv, record-section figures (PNG+PDF+caption).
"""

import argparse
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import UTCDateTime
from scipy.signal import hilbert

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import allant_config as C  # noqa: E402  (central paths; see all_ant/allant_config.py)
BASE_DIR = C.ALLANT_DIR
RESULTS_DIR = C.RESULTS_DIR
MONTHLY_DIR = os.path.join(RESULTS_DIR, "monthly")
DATA_ROOT = C.DATA_ROOT
import figstyle as fs  # noqa: E402

# Reuse the production pipeline's loaders so the audit reads data exactly as the pipeline does.
_src = open(os.path.join(BASE_DIR, "scripts", "run_year_all_ant.py")).read().split("\ndef main")[0]
_ns = {"__name__": "ry", "__file__": os.path.join(BASE_DIR, "scripts", "run_year_all_ant.py")}
exec(compile(_src, "run_year_all_ant.py", "exec"), _ns)
load_window, bandpass_np, dist_km = _ns["load_window"], _ns["bandpass_np"], _ns["dist_km"]
fs.apply()

PRE, POST, FS_HZ = 60.0, 420.0, 20.0
MAX_KM, MAX_STA = 1000.0, 20


def envelope(x):
    env = np.abs(hilbert(bandpass_np(x, FS_HZ, 1.0, 4.0, order=4)))
    k = int(2.0 * FS_HZ)
    return np.convolve(env, np.ones(k) / k, mode="same")


def measure(ev, sta_coords, dir_20hz, keep_traces=False):
    t0 = UTCDateTime(int(ev["ts"]))
    stas = sorted((dist_km(ev["lat"], ev["lon"], la, lo), ns) for ns, (la, lo) in sta_coords.items())
    stas = [s for s in stas if s[0] <= MAX_KM]
    rows, traces = [], []
    for d, ns in stas:
        if len(rows) >= MAX_STA:
            break
        net, sta = ns.split(".")
        x = load_window(dir_20hz, t0 - PRE, PRE + POST, net, sta, "BHZ", FS_HZ)
        if x is None or not np.any(x):
            continue
        try:
            env = envelope(np.asarray(x, float))
        except Exception:
            continue
        noise = float(np.median(env[int(5 * FS_HZ):int((PRE - 10) * FS_HZ)]))
        if noise <= 1e-12:
            continue
        # search the S/Lg-to-surface-wave window expected for this distance (6.8 .. 1.3 km/s, padded)
        a = int((PRE + max(0.0, d / 6.8 - 20.0)) * FS_HZ)
        b = int(min(PRE + POST - 5, PRE + d / 1.3 + 40.0) * FS_HZ)
        if b - a < int(10 * FS_HZ):
            continue
        k = a + int(np.argmax(env[a:b]))
        snr = float(env[k] / noise)
        rows.append((d, ns, (k / FS_HZ) - PRE, snr))
        if keep_traces:
            traces.append((d, ns, env / noise))
    det = [r for r in rows if r[3] >= 3.0]
    out = {"n_sta": len(rows), "n_det": len(det), "v_fit": np.nan, "r2": np.nan, "t0_fit": np.nan,
           "med_snr": float(np.median([r[3] for r in rows])) if rows else np.nan}
    if len(det) >= 3:
        dd = np.array([r[0] for r in det]); tt = np.array([r[2] for r in det])
        if np.ptp(dd) > 50:
            A = np.vstack([dd, np.ones_like(dd)]).T
            (slope, icpt), *_ = np.linalg.lstsq(A, tt, rcond=None)
            pred = A @ np.array([slope, icpt])
            ss = np.sum((tt - tt.mean()) ** 2)
            out["r2"] = float(1 - np.sum((tt - pred) ** 2) / ss) if ss > 0 else np.nan
            out["v_fit"] = float(1.0 / slope) if slope > 1e-4 else np.inf
            out["t0_fit"] = float(icpt)
    v, r2 = out["v_fit"], out["r2"]
    in_v = np.isfinite(v) and 1.5 <= v <= 5.0
    if out["n_det"] >= 5 and np.isfinite(r2) and r2 >= 0.6 and in_v:
        cls = "confirmed"
    elif out["n_det"] >= 3 and ((np.isfinite(r2) and r2 >= 0.4) or in_v):
        cls = "weak"
    else:
        cls = "questionable"
    out["class"] = cls
    return out, (traces if keep_traces else None)


def month_ctx(ym):
    m = pd.read_csv(os.path.join(MONTHLY_DIR, ym, f"stations_{ym}_master.csv"))
    sc = {r.net_sta: (float(r.lat), float(r.lon)) for r in m.itertuples()}
    return sc, os.path.join(DATA_ROOT, ym, "mseed_20hz")


def record_section(ax, traces, ev, res):
    for d, ns, e in traces:
        t = np.arange(len(e)) / FS_HZ - PRE
        y = np.clip(e, 0, 30) / 30.0 * 70.0
        ax.plot(t, d + y, lw=0.35, color="0.15")
    if np.isfinite(res["v_fit"]) and res["v_fit"] > 0:
        dd = np.linspace(0, MAX_KM, 10)
        ax.plot(res["t0_fit"] + dd / res["v_fit"], dd, color="#D55E00", lw=0.8, ls="--")
    ax.set_xlim(-PRE, POST)
    ax.set_ylim(-20, MAX_KM + 80)
    col = {"confirmed": "#009E73", "weak": "#E69F00", "questionable": "#D55E00"}[res["class"]]
    ax.text(0.02, 0.98, f"{ev['dt'][5:16]}\n{ev['lat']:.1f}, {ev['lon']:.1f}", transform=ax.transAxes,
            fontsize=5.2, va="top", ha="left", bbox=dict(fc="white", ec="none", pad=0.6))
    vtxt = f"{res['v_fit']:.1f}" if np.isfinite(res["v_fit"]) else "–"
    r2txt = f"{res['r2']:.2f}" if np.isfinite(res["r2"]) else "–"
    ax.text(0.98, 0.02, f"v={vtxt}  $R^2$={r2txt}\nn={res['n_det']}/{res['n_sta']}", transform=ax.transAxes,
            fontsize=5.2, va="bottom", ha="right", color=col, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.tick_params(labelsize=5.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", nargs="+", default=["201604", "201608", "201609"])
    ap.add_argument("--tag", default="2016_apr_aug_sep")
    ap.add_argument("--n-control", type=int, default=30)
    args = ap.parse_args()
    out_dir = os.path.join(RESULTS_DIR, "audit_strong_path", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    rows, figs = [], []
    strong_all, std_all, s1_all = [], [], []
    for ym in args.months:
        h = pd.read_csv(os.path.join(MONTHLY_DIR, ym, f"stage2_hf_verified_{ym}.csv")).assign(ym=ym)
        s1 = pd.read_csv(os.path.join(MONTHLY_DIR, ym, f"stage1_flag6_{ym}.csv"))
        strong_all.append(h[h["path"] == "strong"])
        std_all.append(h[h["path"] != "strong"])
        s1_all.append(s1[["ts"]].assign(ym=ym))
    strong = pd.concat(strong_all, ignore_index=True)
    std = pd.concat(std_all, ignore_index=True)
    s1ts = np.sort(pd.concat(s1_all)["ts"].values)

    # controls: standard events matched loosely on near-SNR, and quiet windows at strong-event locations
    std_ctrl = std.sample(min(args.n_control, len(std)), random_state=1)
    noise = []
    for _, ev in strong.sample(args.n_control, replace=True, random_state=2).iterrows():
        ym = ev["ym"]
        t_start = int(pd.Timestamp(f"{ym[:4]}-{ym[4:]}-02").timestamp())
        for _ in range(200):
            t = t_start + int(rng.integers(0, 26 * 86400))
            i = np.searchsorted(s1ts, t)
            near = [abs(s1ts[j] - t) for j in (i - 1, i) if 0 <= j < len(s1ts)]
            if not near or min(near) > 600:
                noise.append({"dt": pd.Timestamp(t, unit="s").strftime("%Y-%m-%d %H:%M:%S"), "ts": t,
                              "lat": ev["lat"], "lon": ev["lon"], "ym": ym})
                break
    groups = [("strong", strong, True), ("standard_ctrl", std_ctrl, False),
              ("noise_ctrl", pd.DataFrame(noise), False)]

    ctx = {ym: month_ctx(ym) for ym in args.months}
    for gname, df, keep in groups:
        for _, ev in df.iterrows():
            sc, d20 = ctx[ev["ym"]]
            res, tr = measure(ev, sc, d20, keep_traces=keep)
            rows.append({"group": gname, "dt": ev["dt"], "ts": int(ev["ts"]), "lat": ev["lat"], "lon": ev["lon"],
                         **{k: ev.get(k, np.nan) for k in ("snr_near", "snr_far", "decay_ratio", "bp_err_km", "vel_km_s", "n_uniq_tri")},
                         **res})
            if keep:
                figs.append((ev, res, tr))
            print(f"[{gname:13s}] {ev['dt']}  n={res['n_det']:2d}/{res['n_sta']:2d}  "
                  f"v={res['v_fit']:.2f}  R2={res['r2']:.2f}  -> {res['class']}", flush=True)

    rdf = pd.DataFrame(rows)
    rdf.to_csv(os.path.join(out_dir, f"audit_strong_path_{args.tag}.csv"), index=False)
    print("\nClass counts by group:")
    print(pd.crosstab(rdf["group"], rdf["class"]).to_string())
    print("\nMedians by group:")
    print(rdf.groupby("group")[["n_det", "r2", "v_fit", "med_snr"]].median().round(2).to_string())

    # record-section figure(s): 12 panels per page
    figs.sort(key=lambda f: f[0]["ts"])
    for page in range(0, len(figs), 12):
        chunk = figs[page:page + 12]
        nrow = int(np.ceil(len(chunk) / 4))
        fig, axs = plt.subplots(nrow, 4, figsize=(fs.WIDTH, 1.75 * nrow + 0.3), sharex=True, sharey=True,
                                squeeze=False)
        for ax in axs.flat[len(chunk):]:
            ax.set_visible(False)
        for ax, (ev, res, tr) in zip(axs.flat, chunk):
            record_section(ax, tr, ev, res)
        for ax in axs[-1, :]:
            ax.set_xlabel("Time after origin (s)")
        for ax in axs[:, 0]:
            ax.set_ylabel("Distance (km)")
        fig.subplots_adjust(wspace=0.08, hspace=0.12)
        name = os.path.join(out_dir, f"record_sections_strong_{args.tag}_p{page // 12 + 1}")
        cap = ("Record sections of strong-path HF events (pipeline v1.1): smoothed 1-4 Hz envelopes "
               "normalized by pre-event noise (clipped at 30x), plotted at epicentral distance from our "
               "back-projection location. Dashed line: least-squares moveout of envelope-peak times at "
               "stations with peak SNR >= 3; lower-right text gives its velocity (km/s), R^2, and detecting / "
               "used stations, coloured by audit class (green confirmed, amber weak, vermilion questionable).")
        fs.save(fig, name, caption=cap)


if __name__ == "__main__":
    main()
