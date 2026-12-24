#!/usr/bin/env python3
"""
Step 11: Compare all_ant verified detections with the Pena Castro et al. (SRL) Antarctic
catalog (all_ant/Antarctic_cat.csv) for any set of processed months.

Policy (2026-12): Erebus / Ross Island local seismicity (< 60 km from Erebus) is left to Pena.
The goal here is (1) regional/magnitude recall of Pena events, and (2) making sure we do not miss
any *large* Pena events: every Pena event with M >= --big-mag that we fail to verify is listed
with a diagnosis of the stage at which it was lost.

Matching: a Pena event is matched to one of our events if |dt| <= --dt-s and epicentral distance
<= max(--dist-km, 3 * our location error) (our error parsed from the catalog notes, if present).

Outputs in all_ant/results/pena_compare/<tag>/:
  pena_matched_<tag>.csv          every Pena event in the window with match flags + region
  pena_big_missed_<tag>.csv       large Pena events we missed, with stage-of-loss diagnosis
  pena_recall_summary_<tag>.csv   recall by region x magnitude bin
"""

import argparse
import glob
import os
import sys
import re

import numpy as np
import pandas as pd
from pyproj import Geod

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import allant_config as C  # noqa: E402  (central paths; see all_ant/allant_config.py)
BASE_DIR = C.ALLANT_DIR
RESULTS_DIR = C.RESULTS_DIR
MONTHLY_DIR = os.path.join(RESULTS_DIR, "monthly")
PENA_CSV = C.PENA_CSV
GEOD = Geod(ellps="WGS84")
EREBUS = (-77.53, 167.15)
MAG_BINS = [-9, 1.0, 1.5, 2.0, 2.5, 3.0, 9]
MAG_LBL = ["<1", "1-1.5", "1.5-2", "2-2.5", "2.5-3", ">=3"]


def region(lat, lon):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    d = np.hypot((lat - EREBUS[0]) * 111.2, (lon - EREBUS[1]) * 111.2 * np.cos(np.radians(77.5)))
    return np.where(d < 60, "Erebus", np.where(lon < -60, "WestAnt",
                    np.where(lon > 100, "Ross/TAM/VL", "EastAnt/other")))


def dist_km(lat1, lon1, lat2, lon2):
    _, _, d = GEOD.inv(np.broadcast_to(lon1, np.shape(lon2)), np.broadcast_to(lat1, np.shape(lat2)), lon2, lat2)
    return np.asarray(d) / 1e3


def load_month(ym):
    """Verified catalog + raw Stage-1 + Stage-2 HF table for one month (Jan 2016 lives in results/)."""
    mdir = os.path.join(MONTHLY_DIR, ym)
    ver = os.path.join(mdir, f"verified_catalog_{ym}.csv")
    if not os.path.exists(ver):
        ver = os.path.join(RESULTS_DIR, f"verified_catalog_{ym}.csv")
    s1 = os.path.join(mdir, f"stage1_flag6_{ym}.csv")
    if not os.path.exists(s1):
        s1 = os.path.join(RESULTS_DIR, f"stage1_flag6_catalog_{ym}.csv")

    def rd(p):
        return pd.read_csv(p) if p and os.path.exists(p) and os.path.getsize(p) > 5 else pd.DataFrame()
    return rd(ver), rd(s1)


def our_err_km(notes):
    m = re.search(r"err=([\d.]+)km", str(notes))
    return float(m.group(1)) if m else np.nan


def match(pena, ours, dt_s, base_km):
    """Return index of best-matching row in `ours` for each Pena event (or -1), and distance."""
    if len(ours) == 0:
        return np.full(len(pena), -1), np.full(len(pena), np.nan)
    ts = ours["ts"].values.astype(float)
    tol = np.maximum(base_km, 3.0 * np.nan_to_num(ours.get("err_km", pd.Series(np.nan, index=ours.index)).values, nan=0.0))
    best, bestd = [], []
    order = np.argsort(ts)
    ts_s = ts[order]
    for t, la, lo in zip(pena["ts"].values, pena["latitude"].values, pena["longitude"].values):
        i0, i1 = np.searchsorted(ts_s, t - dt_s), np.searchsorted(ts_s, t + dt_s, side="right")
        idx = order[i0:i1]
        if len(idx) == 0:
            best.append(-1); bestd.append(np.nan); continue
        d = dist_km(la, lo, ours["lat"].values[idx], ours["lon"].values[idx])
        ok = d <= tol[idx]
        if ok.any():
            k = idx[ok][np.argmin(d[ok])]
            best.append(int(k)); bestd.append(float(d[ok].min()))
        else:
            best.append(-1); bestd.append(float(d.min()))
    return np.array(best), np.array(bestd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", nargs="+", required=True, help="YYYYMM ... (or YYYY for all processed months of a year)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--dt-s", type=float, default=60.0)
    ap.add_argument("--dist-km", type=float, default=250.0)
    ap.add_argument("--s1-dist-km", type=float, default=400.0, help="looser tolerance for raw Stage-1 hits")
    ap.add_argument("--big-mag", type=float, default=2.5)
    args = ap.parse_args()

    months = []
    for m in args.months:
        if len(m) == 4:
            months += sorted({os.path.basename(p) for p in glob.glob(os.path.join(MONTHLY_DIR, f"{m}??"))}
                             | ({f"{m}01"} if os.path.exists(os.path.join(RESULTS_DIR, f"verified_catalog_{m}01.csv")) else set()))
        else:
            months.append(m)
    tag = args.tag or (months[0] if len(months) == 1 else f"{months[0]}_{months[-1]}")
    out_dir = os.path.join(RESULTS_DIR, "pena_compare", tag)
    os.makedirs(out_dir, exist_ok=True)

    pena = pd.read_csv(PENA_CSV, comment="#")
    pena["t"] = pd.to_datetime(pena["time"], errors="coerce")
    pena = pena.dropna(subset=["t"])
    pena["ts"] = pena["t"].dt.as_unit("ns").astype("int64") // 10**9
    pena["ym"] = pena["t"].dt.strftime("%Y%m")
    pena = pena[pena["ym"].isin(months)].reset_index(drop=True)
    pena["region"] = region(pena["latitude"], pena["longitude"])

    vers, s1s = [], []
    for ym in months:
        v, s1 = load_month(ym)
        if len(v):
            vers.append(v)
        if len(s1):
            if "lat" not in s1.columns:
                s1 = s1.rename(columns={"Lat": "lat", "Lon": "lon"})
            s1s.append(s1[["ts", "lat", "lon"]].assign(err_km=np.nan))
    ver = pd.concat(vers, ignore_index=True) if vers else pd.DataFrame(columns=["ts", "lat", "lon", "category", "notes"])
    s1 = pd.concat(s1s, ignore_index=True) if s1s else pd.DataFrame(columns=["ts", "lat", "lon", "err_km"])
    ver["err_km"] = [our_err_km(n) for n in ver.get("notes", pd.Series([""] * len(ver)))]
    hf = ver[ver["category"] == "Regional_Antarctic_HF"].reset_index(drop=True)
    lp = ver[ver["category"] != "Regional_Antarctic_HF"].reset_index(drop=True)

    i_hf, d_hf = match(pena, hf, args.dt_s, args.dist_km)
    # LP/template origin times are beam-arrival based -> wider time window, location only coarse
    i_lp, _ = match(pena, lp, 240.0, 600.0)
    i_s1, d_s1 = match(pena, s1, args.dt_s, args.s1_dist_km)
    pena["hit_hf"] = i_hf >= 0
    pena["hit_lp"] = i_lp >= 0
    pena["hit_any"] = pena["hit_hf"] | pena["hit_lp"]
    pena["hit_stage1"] = i_s1 >= 0
    pena["hf_dist_km"] = np.round(d_hf, 1)
    pena["s1_nearest_km"] = np.round(d_s1, 1)
    pena["mag_bin"] = pd.cut(pena["Magnitude"], MAG_BINS, labels=MAG_LBL, right=False)
    pena.drop(columns=["t"]).to_csv(os.path.join(out_dir, f"pena_matched_{tag}.csv"), index=False)

    summ = pena.groupby(["region", "mag_bin"], observed=True).agg(
        n=("hit_any", "size"), hit=("hit_any", "sum"), stage1=("hit_stage1", "sum")).reset_index()
    summ["recall_pct"] = (100 * summ["hit"] / summ["n"]).round(1)
    summ.to_csv(os.path.join(out_dir, f"pena_recall_summary_{tag}.csv"), index=False)

    big = pena[(pena["Magnitude"] >= args.big_mag) & ~pena["hit_any"]].copy()
    big["lost_at"] = np.where(big["hit_stage1"], "verification (Stage 2 gates/veto/dedup)", "Stage 1 (no flag-6 detection)")
    big = big.sort_values("Magnitude", ascending=False)
    big.drop(columns=["t"], errors="ignore").to_csv(os.path.join(out_dir, f"pena_big_missed_{tag}.csv"), index=False)

    nb = (pena["Magnitude"] >= args.big_mag).sum()
    print(f"[{tag}] months={len(months)}  Pena events={len(pena)}  our verified={len(ver)} (HF {len(hf)})")
    print(f"  matched any: {pena['hit_any'].sum()}  (HF {pena['hit_hf'].sum()}, LP/TM {pena['hit_lp'].sum()}); "
          f"raw Stage-1 within {args.s1_dist_km:.0f} km: {pena['hit_stage1'].sum()}")
    print(f"  Pena M>={args.big_mag}: {nb}, matched {nb - len(big)}, missed {len(big)}")
    if len(big):
        print(big.groupby(["region", "lost_at"]).size().to_string())
    piv = summ.pivot(index="mag_bin", columns="region", values="recall_pct")
    print("  recall % (region x mag):\n" + piv.to_string())
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
