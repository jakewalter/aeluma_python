#!/usr/bin/env python3
"""
Step 9: Full-year 2016 detection figures for the all_ant multi-FDSN workflow.

Reads the outputs of run_year_all_ant.py (results/verified_catalog_2016_cumulative.csv
and results/monthly/2016MM/*) plus the January benchmark files in results/.

Generates (PNG 300 DPI + vector PDF + caption txt in all_ant/figures/):
  - fig5_2016_verified_catalog   map + monthly counts + Stage-1 retention + stations
  - fig6_2016_monthly_maps       12 small polar maps, one per month
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.path as mpath
import cartopy.crs as ccrs
import cartopy.feature as cfeature

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import allant_config as C  # noqa: E402  (central paths; see all_ant/allant_config.py)
import figstyle as fs

warnings.filterwarnings("ignore")
fs.apply()

BASE_DIR = C.ALLANT_DIR
RESULTS_DIR = C.RESULTS_DIR
MONTHLY_DIR = os.path.join(RESULTS_DIR, "monthly")
FIG_DIR = C.FIG_DIR
YEAR = C.YEAR  # set ALLANT_YEAR to change
MONTHS = [f"{YEAR}{m:02d}" for m in range(1, 13)]
MONTH_LBL = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
MONTH_NAME = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# category key -> (legend label, marker, color, size, zorder)
CATS = [
    ("Regional_Antarctic_HF", "Regional HF (flag 6 + BP)", "o", "#0072B2", 5, 4),
    ("Antarctic_LP_Band1", "LP band 1 (curved WF)", "D", "#D55E00", 9, 5),
    ("Glacial_LP_Template", "Glacial LP template", "p", "#009E73", 22, 6),
    ("Balleny_Transform_Template", "Balleny template", "s", "#CC79A7", 18, 6),
]
C_USGS = "#F0E442"
CENTERS = [("IRIS", "EarthScope / IRIS", "#0072B2"),
           ("GEOFON", "GEOFON / AWI", "#D55E00"),
           ("INGV", "INGV (DY)", "#E69F00"),
           ("OTHER", "Other FDSN", "#CC79A7")]


def setup_south_polar_ax(ax, max_lat=-58.0, rim_labels=True, rim_fs=6.5):
    ax.set_extent([-180, 180, -90, max_lat], crs=ccrs.PlateCarree())
    theta = np.linspace(0, 2 * np.pi, 120)
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    ax.set_boundary(mpath.Path(verts * 0.5 + 0.5), transform=ax.transAxes)
    ax.set_facecolor("#F3F6FA")
    ax.add_feature(cfeature.LAND, facecolor="#FFFFFF", edgecolor="0.35", linewidth=0.5, zorder=1)
    ax.add_feature(cfeature.COASTLINE, edgecolor="0.25", linewidth=0.5, zorder=2)
    gl = ax.gridlines(draw_labels=False, linewidth=0.35, color="0.7", linestyle="--", zorder=2)
    gl.ylocator = plt.FixedLocator([-80, -70, -60])
    gl.xlocator = plt.FixedLocator(np.arange(-180, 180, 45))
    if rim_labels:
        for lon, lbl in [(0, "0°"), (90, "90°E"), (180, "180°"), (-90, "90°W")]:
            ax.text(lon, max_lat + 2.8, lbl, transform=ccrs.PlateCarree(),
                    ha="center", va="center", fontsize=rim_fs, color="0.3")


def _monthly_file(month, stem, jan_name, suffix=""):
    p = os.path.join(MONTHLY_DIR, month, f"{stem}_{month}{suffix}.csv")
    if os.path.exists(p):
        return p
    p = os.path.join(RESULTS_DIR, jan_name)
    return p if os.path.exists(p) else None


def load_inputs():
    cat = pd.read_csv(os.path.join(RESULTS_DIR, f"verified_catalog_{YEAR}_cumulative.csv"))
    cat["month"] = cat["month"].astype(str)

    rows, stations, usgs = [], [], []
    for m in MONTHS:
        s1 = _monthly_file(m, "stage1_flag6", f"stage1_flag6_catalog_{m}.csv")
        st = _monthly_file(m, "stations", f"stations_{m}_master.csv", suffix="_master")
        us = _monthly_file(m, "usgs", f"usgs_{m}_south50.csv")
        if us is None:
            us = _monthly_file(m, "usgs", f"usgs_{m}_global_m4.csv")
        # monthly usgs file is named usgs_YYYYMM_m4.csv
        p_us = os.path.join(MONTHLY_DIR, m, f"usgs_{m}_m4.csv")
        if os.path.exists(p_us):
            us = p_us
        n_s1 = len(pd.read_csv(s1)) if s1 else np.nan
        sta = pd.read_csv(st) if st else pd.DataFrame(columns=["net_sta", "primary_center", "lat", "lon"])
        sta["month"] = m
        stations.append(sta)
        if us:
            u = pd.read_csv(us)
            u["dt"] = pd.to_datetime(u["time"], utc=True).dt.tz_localize(None)
            u = u[(u["lat"] <= -60) & (u["mag"] >= 4.0) & (u["dt"].dt.strftime("%Y%m") == m)]
            usgs.append(u)
        rows.append({"month": m, "n_stage1": n_s1, "n_sta": len(sta),
                     **{c: int((sta["primary_center"] == c).sum()) for c in ["IRIS", "GEOFON", "INGV"]},
                     "OTHER": int((~sta["primary_center"].isin(["IRIS", "GEOFON", "INGV"])).sum())})
    summ = pd.DataFrame(rows)
    counts = cat.groupby(["month", "category"]).size().unstack(fill_value=0).reindex(MONTHS, fill_value=0)
    for key, *_ in CATS:
        if key not in counts:
            counts[key] = 0
    summ = summ.merge(counts.reset_index(), on="month", how="left")
    stations = pd.concat(stations, ignore_index=True)
    usgs = pd.concat(usgs, ignore_index=True).drop_duplicates("id") if usgs else pd.DataFrame()
    return cat, summ, stations, usgs


def make_fig5(cat, summ, stations, usgs):
    fig = plt.figure(figsize=(fs.WIDTH, 4.4))
    gs = gridspec.GridSpec(3, 2, width_ratios=[1.18, 1.0], hspace=0.22, wspace=0.30)

    # (a) map
    ax = fig.add_subplot(gs[:, 0], projection=ccrs.SouthPolarStereo())
    setup_south_polar_ax(ax)
    sta_u = stations.drop_duplicates("net_sta")
    ax.scatter(sta_u["lon"], sta_u["lat"], s=7, marker="^", facecolors="none",
               edgecolors="0.45", linewidths=0.4, transform=ccrs.PlateCarree(), zorder=3,
               label=f"Stations ({len(sta_u)})")
    for key, lbl, mk, col, sz, zo in CATS:
        d = cat[cat["category"] == key]
        if len(d) == 0:
            continue
        ax.scatter(d["lon"], d["lat"], s=sz, marker=mk, c=col, edgecolors="black",
                   linewidths=0.25 if key == "Regional_Antarctic_HF" else 0.4,
                   alpha=0.75 if key == "Regional_Antarctic_HF" else 0.9,
                   transform=ccrs.PlateCarree(), zorder=zo, rasterized=key == "Regional_Antarctic_HF",
                   label=f"{lbl} ({len(d):,})")
    if len(usgs):
        ax.scatter(usgs["lon"], usgs["lat"], s=26, marker="*", c=C_USGS, edgecolors="black",
                   linewidths=0.5, transform=ccrs.PlateCarree(), zorder=7,
                   label=f"USGS M4+ south of 60°S ({len(usgs)})")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.06, -0.075), ncol=2, fontsize=5.6,
              markerscale=1.2, handletextpad=0.3, columnspacing=0.8)
    ax.text(0.04, 0.96, "(a)", transform=ax.transAxes, fontsize=9, ha="left", va="top")

    x = np.arange(12)

    # (b) monthly verified counts, stacked by category
    axb = fig.add_subplot(gs[0, 1])
    bottom = np.zeros(12)
    for key, lbl, mk, col, *_ in CATS:
        v = summ[key].values.astype(float)
        axb.bar(x, v, bottom=bottom, color=col, edgecolor="black", linewidth=0.3, width=0.75,
                label=lbl.split(" (")[0])
        bottom += v
    axb.set_ylabel("Verified events")
    axb.set_xticks(x)
    axb.set_xticklabels([])
    axb.set_xlim(-0.6, 11.6)
    axb.set_ylim(0, bottom.max() * 1.6)
    axb.legend(loc="upper left", ncol=2, fontsize=5.6, handlelength=1.0, columnspacing=0.8)
    fs.panel_label(axb, "b")

    # (c) raw Stage-1 flag-6 detections vs HF retention
    axc = fig.add_subplot(gs[1, 1])
    axc.bar(x, summ["n_stage1"] / 1e3, color="0.75", edgecolor="black", linewidth=0.3, width=0.75,
            label="Stage-1 flag 6")
    axc.set_ylabel("Stage-1 det. (×10³)")
    axc.set_xticks(x)
    axc.set_xticklabels([])
    axc.set_xlim(-0.6, 11.6)
    axc.set_ylim(0, (summ["n_stage1"].max() / 1e3) * 1.25)
    axc2 = axc.twinx()
    keep = 100.0 * summ["Regional_Antarctic_HF"] / summ["n_stage1"]
    axc2.plot(x, keep, "-o", color="#009E73", ms=3, lw=1.0, mec="black", mew=0.4)
    axc2.set_ylabel("HF kept (%)", color="#009E73")
    axc2.tick_params(axis="y", colors="#009E73", direction="in")
    axc2.set_ylim(0, keep.max() * 1.35)
    axc.tick_params(right=False)
    fs.panel_label(axc, "c")

    # (d) stations per month by FDSN centre
    axd = fig.add_subplot(gs[2, 1])
    bottom = np.zeros(12)
    for key, lbl, col in CENTERS:
        v = summ[key].values.astype(float)
        axd.bar(x, v, bottom=bottom, color=col, edgecolor="black", linewidth=0.3, width=0.75, label=lbl)
        bottom += v
    axd.set_ylabel("Stations")
    axd.set_xticks(x)
    axd.set_xticklabels(MONTH_LBL)
    axd.set_xlabel(f"Month of {YEAR}")
    axd.set_xlim(-0.6, 11.6)
    axd.set_ylim(0, bottom.max() * 1.75)
    axd.legend(loc="upper left", ncol=2, fontsize=5.6, handlelength=1.0, columnspacing=0.6)
    fs.panel_label(axd, "d")

    n_tot = len(cat)
    caption = (
        f"Full-year {YEAR} all_ant multi-FDSN detection results. (a) Verified events "
        f"(n={n_tot:,}) on a south-polar stereographic map, by detection class: regional "
        "high-frequency events (stock AELUMA flag-6 locations passing back-projection SNR and "
        "spatial-decay tests), long-period band-1 events from curved-wavefront subarray beams, "
        "and glacial/Balleny template matches; open triangles are all stations used during the "
        "year and yellow stars are USGS M4+ earthquakes south of 60°S. (b) Verified events per "
        "month, stacked by class. (c) Raw Stage-1 flag-6 detections per month (bars) and the "
        "percentage retained as verified regional HF events (green). (d) Stations available per "
        "month, stacked by FDSN data centre."
    )
    fs.save(fig, os.path.join(FIG_DIR, f"fig5_{YEAR}_verified_catalog"), caption=caption)


def make_fig6(cat):
    fig = plt.figure(figsize=(fs.WIDTH, 5.7))
    gs = gridspec.GridSpec(3, 4, wspace=0.04, hspace=0.20)
    handles = None
    for i, m in enumerate(MONTHS):
        ax = fig.add_subplot(gs[i // 4, i % 4], projection=ccrs.SouthPolarStereo())
        setup_south_polar_ax(ax, max_lat=-60.0, rim_labels=False)
        d = cat[cat["month"] == m]
        for key, lbl, mk, col, sz, zo in CATS:
            e = d[d["category"] == key]
            ax.scatter(e["lon"], e["lat"], s=max(sz * 0.5, 2.5), marker=mk, c=col,
                       edgecolors="black", linewidths=0.2 if key == "Regional_Antarctic_HF" else 0.3,
                       alpha=0.8, transform=ccrs.PlateCarree(), zorder=zo,
                       rasterized=key == "Regional_Antarctic_HF", label=lbl.split(" (")[0])
        n_hf = int((d["category"] == "Regional_Antarctic_HF").sum())
        n_lp = len(d) - n_hf
        ax.text(0.02, 0.98, MONTH_NAME[i], transform=ax.transAxes, fontsize=7.5,
                ha="left", va="top")
        ax.text(0.5, -0.03, f"HF {n_hf}  ·  LP {n_lp}", transform=ax.transAxes, fontsize=6.0,
                ha="center", va="top", color="0.25")
        if handles is None:
            handles = ax.get_legend_handles_labels()
    fig.legend(*handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.035),
               fontsize=6.0, markerscale=1.6, handletextpad=0.3)
    caption = (
        f"Monthly maps of verified {YEAR} all_ant detections (south of 60°S). Blue circles: "
        "regional high-frequency events; vermilion diamonds: long-period band-1 curved-wavefront "
        "events; green pentagons: glacial LP template matches (Thwaites, Pine Island); purple "
        "squares: Balleny transform template matches. Numbers below each map give the HF and LP "
        "(band-1 plus template) counts for each month."
    )
    fs.save(fig, os.path.join(FIG_DIR, f"fig6_{YEAR}_monthly_maps"), caption=caption)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    cat, summ, stations, usgs = load_inputs()
    print(summ.to_string(index=False))
    make_fig5(cat, summ, stations, usgs)
    make_fig6(cat)


if __name__ == "__main__":
    main()
