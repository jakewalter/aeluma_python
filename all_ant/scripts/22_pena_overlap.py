#!/usr/bin/env python3
"""
Step 22: Overlap accounting between our HF catalog and the Pena Castro et al. catalog for one year.

  * Pena events by region and magnitude; ours by region and confidence tier (step 21; January has no tier)
  * footprint: our events within FOOT_KM of any Pena epicentre of the year (only these can be matched)
  * matching both directions over a grid of time / distance tolerances, with a chance level from the same
    matching after shifting our origin times by +-1 h and +-2 h
  * one-to-one pairs (greedy by time difference) at the default tolerance
  * time-only matches (any distance) to separate "not detected" from "detected but located elsewhere"

Outputs: results/pena_compare/overlap_<year>/ (tables) and figures/fig16_pena_overlap_<year>
Usage:   python 22_pena_overlap.py --year 2016 [--dt 60 --dist 250]
"""

import argparse
import os
import runpy
import sys
import warnings
import importlib.util

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import cartopy.crs as ccrs

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import allant_config as C  # noqa: E402  (central paths; see all_ant/allant_config.py)
BASE_DIR = C.ALLANT_DIR
S11 = runpy.run_path(os.path.join(BASE_DIR, "scripts", "11_compare_pena_catalog.py"), run_name="s11")
_spec = importlib.util.spec_from_file_location("s09", os.path.join(BASE_DIR, "scripts", "09_make_2016_year_figures.py"))
S09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S09)
import figstyle as fs  # noqa: E402
fs.apply()

RESULTS_DIR = C.RESULTS_DIR
FIG_DIR = C.FIG_DIR
PENA_CSV = C.PENA_CSV
dist_km, region = S11["dist_km"], S11["region"]
FOOT_KM = 100.0
DTS = [15, 30, 60, 120]
DISTS = [50, 100, 250, 500]
SHIFTS = [-7200, -3600, 3600, 7200]
MAG_BINS = [(-9, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 9)]
MAG_LABELS = ["<1", "1-1.5", "1.5-2", "2-2.5", "≥2.5"]


def load(year):
    P = pd.read_csv(PENA_CSV, comment="#")
    P["t"] = pd.to_datetime(P.time, errors="coerce")
    P = P[P.t.dt.year == year].reset_index(drop=True)
    P["ts"] = P.t.dt.as_unit("ns").astype("int64") / 1e9
    P["region"] = region(P.latitude, P.longitude)
    P = P.rename(columns={"latitude": "lat", "longitude": "lon", "Magnitude": "mag"})
    cat = pd.read_csv(os.path.join(RESULTS_DIR, f"verified_catalog_{year}_cumulative.csv"))
    O = cat[cat.category == "Regional_Antarctic_HF"].reset_index(drop=True)
    O["region"] = region(O.lat, O.lon)
    O["tier"] = "no tier (Jan)"
    f = os.path.join(RESULTS_DIR, "hf_features", str(year), f"hf_events_{year}.csv")
    if os.path.exists(f):
        T = pd.read_csv(f)
        T = T[T.group == "event"]
        tier = np.where(T.pass_confirmed, "confirmed", np.where(T.pass_probable, "probable", "candidate"))
        key = dict(zip(zip(T.ts.astype(int), T.lat.round(3)), tier))
        O["tier"] = [key.get((int(t), round(la, 3)), "no tier (Jan)") for t, la in zip(O.ts, O.lat)]
    return P, O


def any_match(A, B, dt, dkm, shift=0.0):
    """For each row of A: is there a row of B within dt seconds and dkm km (B times shifted by `shift`)."""
    bt = B.ts.values + shift
    out = np.zeros(len(A), bool)
    near = np.full(len(A), np.nan)
    for i, (t, la, lo) in enumerate(zip(A.ts.values, A.lat.values, A.lon.values)):
        j = np.where(np.abs(bt - t) <= dt)[0]
        if len(j):
            d = dist_km(la, lo, B.lat.values[j], B.lon.values[j])
            near[i] = d.min()
            out[i] = (d <= dkm).any()
    return out, near


def one_to_one(P, O, dt, dkm):
    pairs = []
    for i, (t, la, lo) in enumerate(zip(P.ts.values, P.lat.values, P.lon.values)):
        j = np.where(np.abs(O.ts.values - t) <= dt)[0]
        if len(j):
            d = dist_km(la, lo, O.lat.values[j], O.lon.values[j])
            for jj, dd in zip(j, d):
                if dd <= dkm:
                    pairs.append((abs(O.ts.values[jj] - t), i, jj, dd, O.ts.values[jj] - t))
    pairs.sort()
    usedP, usedO, keep = set(), set(), []
    for adt, i, j, dd, sdt in pairs:
        if i in usedP or j in usedO:
            continue
        usedP.add(i); usedO.add(j)
        keep.append((i, j, dd, sdt))
    return pd.DataFrame(keep, columns=["p", "o", "dist_km", "dt_s"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2016)
    ap.add_argument("--dt", type=float, default=60.0)
    ap.add_argument("--dist", type=float, default=250.0)
    args = ap.parse_args()
    out_dir = os.path.join(RESULTS_DIR, "pena_compare", f"overlap_{args.year}")
    os.makedirs(out_dir, exist_ok=True)
    P, O = load(args.year)
    pd.set_option("display.width", 200)

    # footprint
    O["in_foot"] = [(dist_km(la, lo, P.lat.values, P.lon.values) <= FOOT_KM).any() for la, lo in zip(O.lat, O.lon)]
    # default matching + chance level
    P["hit"], P["near_any_km"] = any_match(P, O, args.dt, args.dist)
    O["hit"], _ = any_match(O, P, args.dt, args.dist)
    P["hit_time_only"] = np.isfinite(P.near_any_km)
    chance_P = np.mean([any_match(P, O, args.dt, args.dist, shift=s)[0].mean() for s in SHIFTS])
    chance_O = np.mean([any_match(O, P, args.dt, args.dist, shift=-s)[0].mean() for s in SHIFTS])
    pairs = one_to_one(P, O, args.dt, args.dist)

    # tolerance grid
    grid = []
    for dt in DTS:
        for dk in DISTS:
            hp = any_match(P, O, dt, dk)[0].mean()
            ho = any_match(O, P, dt, dk)[0].mean()
            cp = np.mean([any_match(P, O, dt, dk, shift=s)[0].mean() for s in SHIFTS])
            grid.append(dict(dt_s=dt, dist_km=dk, pena_matched_pct=100 * hp, pena_chance_pct=100 * cp,
                             ours_matched_pct=100 * ho))
    G = pd.DataFrame(grid)
    G.to_csv(os.path.join(out_dir, "tolerance_grid.csv"), index=False)

    # tables
    P["mag_bin"] = pd.cut(P.mag, [b[0] for b in MAG_BINS] + [9], labels=MAG_LABELS, right=False)
    tP = P.groupby(["region", "mag_bin"]).agg(n=("hit", "size"), matched=("hit", "sum"),
                                              any_ours_within_60s=("hit_time_only", "sum")).reset_index()
    tO = O.groupby(["region", "tier"]).agg(n=("hit", "size"), in_footprint=("in_foot", "sum"),
                                           matched=("hit", "sum")).reset_index()
    tP.to_csv(os.path.join(out_dir, "pena_by_region_mag.csv"), index=False)
    tO.to_csv(os.path.join(out_dir, "ours_by_region_tier.csv"), index=False)
    P.to_csv(os.path.join(out_dir, "pena_events.csv"), index=False)
    O.to_csv(os.path.join(out_dir, "our_hf_events.csv"), index=False)

    print(f"Pena {args.year}: {len(P)} events; ours: {len(O)} HF events; tolerance ±{args.dt:.0f} s, {args.dist:.0f} km")
    print(f"Pena with >=1 of ours: {P.hit.sum()} ({100 * P.hit.mean():.1f}%; chance {100 * chance_P:.1f}%)")
    print(f"ours with >=1 Pena: {O.hit.sum()} ({100 * O.hit.mean():.1f}%; chance {100 * chance_O:.1f}%)")
    print(f"one-to-one pairs: {len(pairs)}; epicentre offset median {pairs.dist_km.median():.0f} km; "
          f"origin ours-Pena median {pairs.dt_s.median():+.1f} s")
    print(f"ours inside Pena footprint (<= {FOOT_KM:.0f} km of a Pena epicentre): {O.in_foot.sum()} of {len(O)}")
    print("\nPena by region:\n", P.groupby("region").agg(n=("hit", "size"), matched=("hit", "sum"),
                                                          our_event_within_60s_any_distance=("hit_time_only", "sum")))
    print("\nPena by magnitude (non-Erebus):\n",
          P[P.region != "Erebus"].groupby("mag_bin").agg(n=("hit", "size"), matched=("hit", "sum")))
    print("\nours by tier:\n", O.groupby("tier").agg(n=("hit", "size"), in_footprint=("in_foot", "sum"),
                                                      matched=("hit", "sum")))
    print("\nours by region:\n", O.groupby("region").agg(n=("hit", "size"), in_footprint=("in_foot", "sum"),
                                                          matched=("hit", "sum")))
    print("\ntolerance grid:\n", G.round(1).to_string(index=False))
    make_figure(P, O, G, pairs, args, chance_P)


def make_figure(P, O, G, pairs, args, chance_P):
    fig = plt.figure(figsize=(fs.WIDTH, 7.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.38, wspace=0.42)
    proj = ccrs.SouthPolarStereo(central_longitude=-150)
    ext = [-180, 180, -87, -71]
    for k, (D, title, lab) in enumerate([(P, f"Pena Castro et al. ({len(P):,})", "a"),
                                         (O, f"This study, HF ({len(O):,})", "b")]):
        ax = fig.add_subplot(gs[0, k * 1:(k * 1) + 1] if False else gs[0, k], projection=proj)
        ax.set_extent([-180, 180, -88, -70], crs=ccrs.PlateCarree())
        S09.setup_south_polar_ax(ax, max_lat=-70.0, rim_labels=False)
        un, mt = D[~D.hit], D[D.hit]
        ax.scatter(un.lon, un.lat, s=2.5, c="0.6", linewidths=0, transform=ccrs.PlateCarree(), zorder=3,
                   label=f"unmatched ({len(un):,})")
        ax.scatter(mt.lon, mt.lat, s=9, c="#D55E00", marker="D", edgecolors="black", linewidths=0.25,
                   transform=ccrs.PlateCarree(), zorder=4, label=f"matched ({len(mt)})")
        ax.set_title(title, fontsize=7)
        ax.legend(fontsize=5.6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.2), markerscale=1.5)
        fs.panel_label(ax, lab)
    # (c) tolerance sensitivity
    ax = fig.add_subplot(gs[0, 2])
    cols = {50: "#BDD7E7", 100: "#6BAED6", 250: "#3182BD", 500: "#08519C"}
    mk = {50: "o", 100: "s", 250: "D", 500: "^"}
    for dk in DISTS:
        g = G[G.dist_km == dk]
        ax.plot(g.dt_s, g.pena_matched_pct, marker=mk[dk], color=cols[dk], lw=1.3, ms=4, mec="black", mew=0.3,
                label=f"≤{dk} km")
        ax.plot(g.dt_s, g.pena_chance_pct, marker=mk[dk], color=cols[dk], lw=0.8, ls=":", ms=2.5)
    ax.set_xscale("log"); ax.set_xticks(DTS); ax.set_xticklabels([str(d) for d in DTS])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Time tolerance (±s)"); ax.set_ylabel("Pena events matched (%)")
    ax.legend(fontsize=5.6, frameon=False, loc="upper left", title="solid: real, dotted: chance",
              title_fontsize=5.4)
    fs.panel_label(ax, "c")
    # (d) Pena by magnitude: matched / our event at same time but elsewhere / nothing
    ax = fig.add_subplot(gs[1, 0])
    nE = P[P.region != "Erebus"]
    a = nE.groupby("mag_bin").hit.sum().values
    b = (nE.hit_time_only & ~nE.hit).groupby(nE.mag_bin).sum().values
    n = nE.groupby("mag_bin").size().values
    x = np.arange(len(MAG_LABELS))
    ax.bar(x, a, 0.7, color="#D55E00", edgecolor="white", label="matched")
    ax.bar(x, b, 0.7, bottom=a, color="#E69F00", edgecolor="white", label=f"ours ±{args.dt:.0f} s, >{args.dist:.0f} km away")
    ax.bar(x, n - a - b, 0.7, bottom=a + b, color="0.75", edgecolor="white", label="nothing of ours")
    ax.set_xticks(x); ax.set_xticklabels(MAG_LABELS)
    ax.set_xlabel("Pena magnitude (non-Erebus)"); ax.set_ylabel("Pena events")
    ax.legend(fontsize=5.4, frameon=False, loc="upper right")
    fs.panel_label(ax, "d")
    # (e) ours by tier: matched / in footprint unmatched / outside footprint
    ax = fig.add_subplot(gs[1, 1])
    tiers = [t for t in ["confirmed", "probable", "candidate", "no tier (Jan)"] if (O.tier == t).any()]
    m = np.array([((O.tier == t) & O.hit).sum() for t in tiers])
    f_ = np.array([((O.tier == t) & O.in_foot & ~O.hit).sum() for t in tiers])
    o_ = np.array([((O.tier == t) & ~O.in_foot).sum() for t in tiers])
    x = np.arange(len(tiers))
    ax.bar(x, m, 0.7, color="#D55E00", edgecolor="white", label="matched")
    ax.bar(x, f_, 0.7, bottom=m, color="#56B4E9", edgecolor="white", label=f"in Pena footprint, unmatched")
    ax.bar(x, o_, 0.7, bottom=m + f_, color="0.75", edgecolor="white", label="outside footprint")
    ax.set_xticks(x); ax.set_xticklabels([t.replace(" (Jan)", "\n(Jan)") for t in tiers], fontsize=6.5)
    ax.set_ylabel("Our HF events")
    ax.legend(fontsize=5.4, frameon=False, loc="upper right")
    fs.panel_label(ax, "e")
    # (f) matched-pair offsets
    ax = fig.add_subplot(gs[1, 2])
    ax.scatter(pairs.dt_s, pairs.dist_km, s=10, c="#D55E00", marker="D", edgecolors="black", linewidths=0.25)
    ax.axvline(0, color="0.6", lw=0.6, ls="--")
    ax.set_xlabel("Origin time, ours − Pena (s)"); ax.set_ylabel("Epicentre offset (km)")
    fs.panel_label(ax, "f")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.96, bottom=0.08)
    cap = (f"Overlap of our {args.year} HF catalog with Pena Castro et al. (a, b) Epicentres, matched (±{args.dt:.0f} s, "
           f"≤{args.dist:.0f} km) or not. (c) Share of Pena events matched for time and distance tolerances (solid) "
           "and by chance, after shifting our origin times by ±1 and ±2 h (dotted). (d) Non-Erebus Pena events by "
           "magnitude: matched; one of our events within the time tolerance but farther away; none. (e) Our HF "
           f"events by confidence tier (step 21; January from the earlier pipeline has none): matched; within "
           f"{FOOT_KM:.0f} km of a Pena epicentre of the year but unmatched; outside that footprint. (f) Origin-time "
           "and epicentre offsets of one-to-one matched pairs.")
    fs.save(fig, os.path.join(FIG_DIR, f"fig16_pena_overlap_{args.year}"), caption=cap)


if __name__ == "__main__":
    main()
