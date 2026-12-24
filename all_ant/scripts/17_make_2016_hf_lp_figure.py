#!/usr/bin/env python3
"""
Step 17: Full-year 2016 catalog figure with the high-frequency (HF) and long-period (LP) detections
side by side, for the current pipeline (v1.2i; run_year_all_ant.py --alt-origins).

Reads results/verified_catalog_2016_cumulative.csv plus the monthly station and USGS files (through
script 09's loader). January 2016 comes from the earlier benchmark pipeline (no raw data left to rerun
it): its HF events are shown, its LP entries (pre-v1.2 classes) are left off the LP map and the
time-longitude panel and drawn hatched in the monthly LP bars.

Writes all_ant/figures/fig11_2016_hf_lp_catalog.png/.pdf + _caption.txt
"""

import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import cartopy.crs as ccrs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import allant_config as C  # noqa: E402  (central paths; see all_ant/allant_config.py)
import figstyle as fs

warnings.filterwarnings("ignore")
fs.apply()

BASE_DIR = C.ALLANT_DIR
FIG_DIR = C.FIG_DIR
_spec = importlib.util.spec_from_file_location("s09", os.path.join(BASE_DIR, "scripts", "09_make_2016_year_figures.py"))
S09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S09)
YEAR, MONTHS, MONTH_LBL = S09.YEAR, S09.MONTHS, S09.MONTH_LBL
# January 2016 came from the earlier benchmark pipeline (pre-v1.2 LP classes); other years are uniform.
LEGACY_JAN = YEAR == 2016
JAN = MONTHS[0] if LEGACY_JAN else None

C_HF = "#0072B2"
C_USGS = "#F0E442"
# LP classes: key -> (legend label, marker, color, size, zorder)
LP = [
    ("Antarctic_LP_Band1", "Regional LP (curved wavefront)", "D", "#E69F00", 11, 5),
    ("Offshore_LP_Band1", "Offshore LP (stack azimuth only)", "v", "#CC79A7", 14, 6),
    ("Antarctic_LP_Stack", "Continental stack (located)", "o", "#D55E00", 22, 7),
    ("Antarctic_LP_Known", "Known USGS south of 60°S", "s", "#56B4E9", 18, 7),
    ("Glacial_LP_Template", "Glacial LP template", "p", "#009E73", 24, 8),
    ("Balleny_Transform_Template", "Balleny template", "h", "#000000", 20, 8),
]
LP_KEYS = [k for k, *_ in LP]


def jitter(df, key, sd=2.0):
    """Offshore entries sit on a few 60S edge nodes: spread their longitudes so overlapping entries show."""
    lon = df["lon"].values.astype(float)
    if key == "Offshore_LP_Band1" and len(df):
        lon = lon + np.random.default_rng(1).normal(0.0, sd, len(df))
    return lon


def main():
    cat, summ, stations, usgs = S09.load_inputs()
    cat["dt"] = pd.to_datetime(cat["dt"])
    hf = cat[cat["category"] == "Regional_Antarctic_HF"]
    lp_all = cat[cat["category"].isin(LP_KEYS)]
    lp = lp_all[lp_all["month"] != JAN]          # v1.2 LP classes only (Feb-Dec)
    sta_u = stations.drop_duplicates("net_sta")
    tr = ccrs.PlateCarree()

    fig = plt.figure(figsize=(fs.WIDTH, 8.0))
    gs = gridspec.GridSpec(4, 2, height_ratios=[1.45, 0.30, 0.62, 0.72], hspace=0.34, wspace=0.22)
    handles = {}

    # (a) HF map
    ax = fig.add_subplot(gs[0, 0], projection=ccrs.SouthPolarStereo())
    S09.setup_south_polar_ax(ax)
    handles[f"Stations ({len(sta_u)})"] = ax.scatter(
        sta_u["lon"], sta_u["lat"], s=7, marker="^", facecolors="none", edgecolors="0.45", linewidths=0.4,
        transform=tr, zorder=3)
    handles[f"Regional HF, 1-4 Hz ({len(hf):,})"] = ax.scatter(
        hf["lon"], hf["lat"], s=4, marker="o", c=C_HF, edgecolors="black", linewidths=0.15, alpha=0.7,
        transform=tr, zorder=4, rasterized=True)
    ax.text(0.04, 0.96, "(a)", transform=ax.transAxes, fontsize=9, ha="left", va="top")
    ax.text(0.96, 0.96, "HF", transform=ax.transAxes, fontsize=8, ha="right", va="top")

    # (b) LP map
    ax = fig.add_subplot(gs[0, 1], projection=ccrs.SouthPolarStereo())
    S09.setup_south_polar_ax(ax)
    ax.scatter(sta_u["lon"], sta_u["lat"], s=7, marker="^", facecolors="none", edgecolors="0.45",
               linewidths=0.4, transform=tr, zorder=3)
    if len(usgs):
        handles[f"USGS M4+ south of 60°S ({len(usgs)})"] = ax.scatter(
            usgs["lon"], usgs["lat"], s=30, marker="*", c=C_USGS, edgecolors="black", linewidths=0.4,
            transform=tr, zorder=4)
    for key, lbl, mk, col, sz, zo in LP:
        d = lp[lp["category"] == key]
        handles[f"{lbl} ({len(d)})"] = ax.scatter(
            jitter(d, key), d["lat"], s=sz, marker=mk, c=col, edgecolors="black", linewidths=0.4,
            transform=tr, zorder=zo)
    ax.text(0.04, 0.96, "(b)", transform=ax.transAxes, fontsize=9, ha="left", va="top")
    ax.text(0.96, 0.96, "LP", transform=ax.transAxes, fontsize=8, ha="right", va="top")

    keys = list(handles)
    order = [keys[1], keys[0], keys[2]] + keys[3:]          # HF, stations, USGS, then LP classes
    axl = fig.add_subplot(gs[1, :])
    axl.axis("off")
    axl.legend([handles[k] for k in order], order, loc="center", ncol=3,
               fontsize=6.0, markerscale=1.3, handletextpad=0.3, columnspacing=1.0,
               fancybox=False, edgecolor="black", framealpha=1.0, borderpad=0.4)

    x = np.arange(12)

    # (c) HF per month
    axc = fig.add_subplot(gs[2, 0])
    n_hf = hf.groupby("month").size().reindex(MONTHS, fill_value=0).values
    bars = axc.bar(x, n_hf, color=C_HF, edgecolor="black", linewidth=0.3, width=0.75)
    bars[0].set_hatch("////")
    bars[0].set_facecolor("0.88")
    axc.set_ylabel("Regional HF events")
    axc.set_xticks(x)
    axc.set_xticklabels(MONTH_LBL)
    axc.set_xlim(-0.6, 11.6)
    axc.set_ylim(0, n_hf.max() * 1.15)
    fs.panel_label(axc, "c")

    # (d) LP per month, stacked by class
    axd = fig.add_subplot(gs[2, 1])
    cnt = lp.groupby(["month", "category"]).size().unstack(fill_value=0).reindex(MONTHS, fill_value=0)
    bottom = np.zeros(12)
    for key, lbl, mk, col, *_ in LP:
        v = cnt[key].values.astype(float) if key in cnt else np.zeros(12)
        axd.bar(x, v, bottom=bottom, color=col, edgecolor="black", linewidth=0.3, width=0.75)
        bottom += v
    n_jan = int((lp_all["month"] == JAN).sum())
    if LEGACY_JAN:
        axd.bar(0, n_jan, color="0.88", edgecolor="black", linewidth=0.3, width=0.75, hatch="////")
    axd.set_ylabel("LP entries")
    axd.set_xticks(x)
    axd.set_xticklabels(MONTH_LBL)
    axd.set_xlim(-0.6, 11.6)
    axd.set_ylim(0, max(bottom.max(), n_jan) * 1.15)
    fs.panel_label(axd, "d")

    # (e) time-longitude through the year
    axe = fig.add_subplot(gs[3, :])
    axe.scatter(hf["dt"], hf["lon"] % 360.0, s=2.5, marker="o", c=C_HF, edgecolors="none", alpha=0.45,
                rasterized=True, zorder=2)
    for key, lbl, mk, col, sz, zo in LP:
        d = lp[lp["category"] == key]
        axe.scatter(d["dt"], jitter(d, key, sd=1.0) % 360.0, s=sz * 0.8, marker=mk, c=col, edgecolors="black",
                    linewidths=0.35, zorder=zo)
    feb1 = pd.Timestamp(f"{YEAR}-02-01")
    if LEGACY_JAN:
        axe.axvspan(pd.Timestamp(f"{YEAR}-01-01"), feb1, color="0.88", zorder=0, lw=0)
    axe.set_xlim(pd.Timestamp(f"{YEAR}-01-01"), pd.Timestamp(f"{YEAR + 1}-01-01"))
    axe.xaxis.set_major_locator(mdates.MonthLocator())
    axe.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axe.set_ylim(0, 360)
    axe.set_yticks([0, 90, 180, 270, 360])
    axe.set_yticklabels(["0°", "90°E", "180°", "90°W", "0°"])
    axe.set_ylabel("Longitude (east)")
    axe.set_xlabel(f"Date in {YEAR}")
    fs.panel_label(axe, "e")

    n_lp = len(lp)
    caption = (
        f"Full-year {YEAR} all_ant catalog, high-frequency (HF) and long-period (LP) detections "
        f"(pipeline v1.2i). (a) Regional HF events (1-4 Hz; n={len(hf):,}): AELUMA flag-6 detections, with their "
        "original origin and one re-estimated at a fixed 3.5 km/s, that pass back-projection SNR and "
        "spatial-decay tests or the strong-detection path (with a ±150 s origin-search retry); open triangles "
        f"are the {len(sta_u)} stations used during the year. (b) LP entries (0.02-0.05 Hz; {'February-December, ' if LEGACY_JAN else ''}"
        f"n={n_lp}): regional curved-wavefront subarray detections; offshore entries placed at the 60°S edge node "
        "of the continental stack, which gives their azimuth but not their range (longitudes jittered by 2°); "
        "continental-stack events located inside the network with coherent moveout; USGS events south of 60°S "
        "detected by the stack, at their USGS location; and glacial (Thwaites, Pine Island) and Balleny template "
        "matches. Yellow stars are USGS M4+ earthquakes south of 60°S for reference. (c) Regional HF events per "
        "month. (d) LP entries per month, stacked by class in the legend order. (e) Event longitude (0-360°E, so the Ross Sea, "
        "Balleny and Pacific-Antarctic Ridge sector stays together around 180°) through the year: HF events as small blue dots, LP entries with the symbols of (b)."
        + (" January (hatched in c and d, shaded in e) comes from the earlier benchmark pipeline: its HF events are "
           "included, but its LP entries use pre-v1.2 classes and are shown only as a hatched bar in (d)."
           if LEGACY_JAN else "")
    )
    fs.save(fig, os.path.join(FIG_DIR, f"fig11_{YEAR}_hf_lp_catalog"), caption=caption)
    print(f"HF {len(hf)}  LP Feb-Dec {n_lp}  Jan LP (old pipeline) {n_jan}  stations {len(sta_u)}  USGS {len(usgs)}")
    print(cnt.sum().to_string())


if __name__ == "__main__":
    main()
