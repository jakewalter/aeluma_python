#!/usr/bin/env python3
"""
Step 21: Confidence tiers and unsupervised source-type clustering of the HF catalog (uses step 20 output).

Part 1 - confidence
  Each event and quiet-time noise window has a step-12 audit (1-4 Hz envelope moveout, stations <= 1000 km).
  Candidate rules are scored by
    TPR  fraction of Pena-matched events passing (known real, but larger than typical: an upper bound for
         small events)
    FPR  fraction of noise windows passing (with >= 3 audited stations)
    g    fraction of a catalog group passing
  and the share of real events among the group's passing events is bounded from below by 1 - FPR / g
  (the bound holds for any real fraction, assuming false detections pass no more often than noise windows).
  Groups: provenance of the event (original Stage-1 origin, v1.2h wide retry, v1.2i fixed-velocity origin,
  strong path).

Part 2 - clustering
  Per-station features (step 20) on stations with SNR >= 3 are corrected for distance (linear in log10 distance,
  referenced to 100 km) and for station terms (each station's median over all events, stations with >= 20
  events), then each event takes the median over its stations (>= 2 stations required):
    fi, lf, centroid, slope (spectral content), log10 dur, rise (time history), ps (P/S), log10(kurt + 3).
  Events passing the chosen confidence rule are standardised and clustered with a Gaussian mixture (full
  covariance); k is chosen by BIC. Clusters are described by their features, distance-corrected band spectra,
  locations, local-solar-time distribution, Pena-match fraction and coincidence with glacial LP templates.

Outputs: results/hf_features/<year>/hf_events_<year>.csv (event table with tier and cluster)
         results/hf_features/<year>/hf_rules_<year>.csv, hf_clusters_<year>.csv
         figures/fig14_hf_confidence, figures/fig15_hf_clusters
Usage:   python 21_hf_confidence_and_clusters.py --year 2016 [--rule probable] [--k K]
"""

import argparse
import glob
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
import cartopy.crs as ccrs
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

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
MONTHLY_DIR = os.path.join(RESULTS_DIR, "monthly")
FIG_DIR = C.FIG_DIR
dist_km = S11["dist_km"]

FEATS = ["fi", "lf", "centroid", "slope", "ldur", "rise", "ps", "lkurt"]
FEAT_LABEL = {"fi": "freq. index", "lf": "low-freq. ratio", "centroid": "centroid (Hz)", "slope": "spectral slope",
              "ldur": "log10 duration", "rise": "rise fraction", "ps": "log10 P/S", "lkurt": "log10 kurtosis"}
BANDS = ["0.5_0.75", "0.75_1", "1_1.5", "1.5_2", "2_3", "3_4", "4_6", "6_9"]
BAND_FC = np.array([np.sqrt(0.5 * 0.75), np.sqrt(0.75), np.sqrt(1.5), np.sqrt(3), np.sqrt(6), np.sqrt(12),
                    np.sqrt(24), np.sqrt(54)])
SNR_MIN, MIN_STA = 3.0, 2
STATION_TERMS = True    # subtract per-station median features (stations with >= 20 events)
CLUSTER_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000", "#F0E442"]
CLUSTER_MARKERS = ["o", "s", "D", "^", "v", "P", "X", "h"]

RULES = {
    # name: (description, function of audit columns -> bool)
    "confirmed": ("≥5 stations, R²≥0.6, 1.5-5 km/s",
                  lambda a: (a.aud_n_det >= 5) & (a.aud_r2 >= 0.6) & a.aud_v_fit.between(1.5, 5.0)),
    "probable": ("≥4 stations, R²≥0.5, 1.5-5 km/s",
                 lambda a: (a.aud_n_det >= 4) & (a.aud_r2 >= 0.5) & a.aud_v_fit.between(1.5, 5.0)),
    "weak+": ("≥3 stations and (R²≥0.4 or 1.5-5 km/s)",
              lambda a: (a.aud_n_det >= 3) & ((a.aud_r2 >= 0.4) | a.aud_v_fit.between(1.5, 5.0))),
    "catalog": ("all catalog events", lambda a: pd.Series(True, index=a.index)),
}


def provenance(method):
    m = str(method)
    if "AltOrigin" in m:
        return "fixed-velocity origin"
    if "WideRetry" in m:
        return "wide retry"
    if "Strong" in m:
        return "strong path"
    return "original"


def _read_parts(d, stem, year):
    """Per-month part files from 20 --monthly (cloud runs), else the single per-year file."""
    parts = sorted(glob.glob(os.path.join(d, "parts", f"{stem}_{year}[01][0-9].csv")))
    parts = [p for p in parts if os.path.getsize(p) > 5]
    if parts:
        return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    return pd.read_csv(os.path.join(d, f"{stem}_{year}.csv"))


def load_pena(year, tag=None):
    """Pena Castro et al. events for the year: script 11's matched file if present, else the raw catalog.
    Returns an empty frame when the catalog is not available (then TPR is undefined)."""
    for t in ([tag] if tag else [f"{year}_prod", f"{year}_v12i"]):
        p = os.path.join(RESULTS_DIR, "pena_compare", t, f"pena_matched_{t}.csv")
        if os.path.exists(p):
            print(f"Pena calibration set: {p}")
            return pd.read_csv(p)
    if os.path.exists(S11["PENA_CSV"]):
        P = pd.read_csv(S11["PENA_CSV"], comment="#")
        P["ts"] = pd.to_datetime(P["time"], errors="coerce").dt.as_unit("ns").astype("int64") // 10**9
        P = P[pd.to_datetime(P["time"], errors="coerce").dt.year == year]
        print(f"Pena calibration set: raw catalog, {len(P)} events in {year}")
        return P
    print("Pena catalog not available: TPR / real-share bounds will be NaN")
    return pd.DataFrame({"ts": [], "latitude": [], "longitude": []})


def load(year, pena_tag=None):
    d = os.path.join(RESULTS_DIR, "hf_features", str(year))
    A = _read_parts(d, "hf_audit", year)
    S = _read_parts(d, "hf_station_features", year)
    P = load_pena(year, pena_tag)
    ev = A[A.group == "event"].copy()
    pt = P.ts.values.astype(float)
    hit = np.zeros(len(ev), bool)
    for i, (t, la, lo) in enumerate(zip(ev.ts.values, ev.lat.values, ev.lon.values)):
        j = np.where(np.abs(pt - t) <= 60)[0]
        if len(j):
            hit[i] = (dist_km(la, lo, P.latitude.values[j], P.longitude.values[j]) <= 250).any()
    A["pena"] = False
    A.loc[ev.index, "pena"] = hit
    A["prov"] = np.where(A.group == "noise", "noise", A.method.map(provenance))
    A["region"] = S11["region"](A.lat, A.lon)
    # glacial LP templates of the same months (calving / glacial-earthquake proxy)
    gl = []
    for ym in sorted(A.ym.astype(str).unique()):
        v = pd.read_csv(os.path.join(MONTHLY_DIR, ym, f"verified_catalog_{ym}.csv"))
        gl.append(v[v.category == "Glacial_LP_Template"][["ts", "lat", "lon"]])
    G = pd.concat(gl, ignore_index=True)
    A["near_glacial_lp"] = [bool(((np.abs(G.ts.values - t) <= 300)
                                  & (dist_km(la, lo, G.lat.values, G.lon.values) <= 300)).any()) if len(G) else False
                            for t, la, lo in zip(A.ts.values, A.lat.values, A.lon.values)]
    return A, S


def rule_table(A):
    ev = A[A.group == "event"]
    nz = A[(A.group == "noise") & (A.aud_n_sta >= 3)]
    real = ev[ev.pena]
    rows = []
    for name, (desc, fn) in RULES.items():
        tpr, fpr = fn(real).mean(), fn(nz).mean()
        for grp in ["all", "original", "strong path", "wide retry", "fixed-velocity origin"]:
            g_ev = ev if grp == "all" else ev[ev.prov == grp]
            g = fn(g_ev).mean()
            n = int(fn(g_ev).sum())
            rows.append(dict(rule=name, desc=desc, group=grp, n_group=len(g_ev), n_pass=n, tpr=tpr, fpr=fpr, g=g,
                             real_share_lb=max(0.0, 1 - fpr / g) if g > 0 else np.nan))
    return pd.DataFrame(rows), len(nz), len(real)


def event_features(S, A):
    s = S[S.snr_max >= SNR_MIN].copy()
    s["ldur"] = np.log10(s["dur"].clip(lower=1.0))
    s["lkurt"] = np.log10((s["kurt"] + 3.0).clip(lower=0.1))
    s["ld"] = np.log10(s.dist_km.clip(lower=5.0)) - 2.0
    for b in BANDS:
        s["lb_" + b] = np.log10(s["band_" + b].clip(lower=1e-12))
    # spectral shape: remove each station's mean log amplitude so only the shape is compared
    lb = ["lb_" + b for b in BANDS]
    s[lb] = s[lb].sub(s[lb].mean(axis=1), axis=0)
    ref = s[s.group == "event"]
    corr = {}
    for f in FEATS + lb:
        m = ref[[f, "ld"]].dropna()
        b = np.polyfit(m.ld, m[f], 1)[0] if len(m) > 50 else 0.0
        corr[f] = b
        s[f] = s[f] - b * s.ld
    if STATION_TERMS:
        # station terms: remove each station's median (site response, ice vs rock, instrument) so events are
        # compared by how they differ from what that station usually records
        st = s[s.group == "event"].groupby("sta")[FEATS + lb].median()
        cnt = s[s.group == "event"].groupby("sta").size()
        st = st[cnt >= 20]
        s = s[s.sta.isin(st.index)].copy()
        s[FEATS + lb] = s[FEATS + lb].values - st.loc[s.sta, FEATS + lb].values
    agg = s.groupby("ev_id")[FEATS + lb].median()
    agg["n_good"] = s.groupby("ev_id").size()
    agg["d_near"] = s.groupby("ev_id").dist_km.min()
    E = A.merge(agg, left_on="ev_id", right_index=True, how="left")
    return E, corr


def cluster(E, rule, k_fixed=None, seed=0):
    use = (E.group == "event") & RULES[rule][1](E) & (E.n_good >= MIN_STA)
    X = E.loc[use, FEATS].copy()
    X = X.fillna(X.median())
    Z = StandardScaler().fit_transform(X.values)
    bic = {}
    models = {}
    for k in range(2, 9):
        gm = GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=seed).fit(Z)
        bic[k] = gm.bic(Z)
        models[k] = gm
    k = k_fixed or min(bic, key=bic.get)
    lab = models[k].predict(Z)
    # order clusters by size (largest = 0) so colours are stable between runs
    order = pd.Series(lab).value_counts().index.tolist()
    remap = {c: i for i, c in enumerate(order)}
    E["cluster"] = -1
    E.loc[use, "cluster"] = [remap[c] for c in lab]
    E.loc[use, "cluster_p"] = models[k].predict_proba(Z).max(axis=1)
    pca = PCA(n_components=2).fit(Z)
    E.loc[use, ["pc1", "pc2"]] = pca.transform(Z)
    return E, bic, k, pca


def local_solar_hour(ts, lon):
    return ((pd.to_datetime(ts, unit="s").hour + pd.to_datetime(ts, unit="s").minute / 60.0 + np.asarray(lon) / 15.0)
            % 24.0)


def cluster_table(E, k):
    rows = []
    C = E[E.cluster >= 0].copy()
    C["lsh"] = local_solar_hour(C.ts.values, C.lon.values)
    for c in range(k):
        d = C[C.cluster == c]
        h = 2 * np.pi * d.lsh.values / 24.0
        R = np.hypot(np.cos(h).mean(), np.sin(h).mean())
        rows.append(dict(cluster=c, n=len(d), pena_pct=100 * d.pena.mean(),
                         confirmed_pct=100 * RULES["confirmed"][1](d).mean(),
                         glacial_lp_pct=100 * d.near_glacial_lp.mean(),
                         diurnal_R=R, diurnal_p=float(np.exp(-len(d) * R ** 2)),
                         peak_hour=float((np.degrees(np.arctan2(np.sin(h).mean(), np.cos(h).mean())) / 15.0) % 24),
                         d_near_med=d.d_near.median(),
                         **{f"med_{f}": d[f].median() for f in FEATS},
                         **{f"pct_{r}": 100 * (d.region == r).mean() for r in ["WestAnt", "Ross/TAM/VL", "EastAnt/other", "Erebus"]}))
    return pd.DataFrame(rows)


def fig_confidence(R, n_noise, n_real, A, year):
    fig, axs = plt.subplots(1, 2, figsize=(fs.WIDTH, 2.8), gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axs[0]
    r0 = R[R.group == "all"]
    for i, r in enumerate(r0.itertuples()):
        ax.scatter(100 * r.fpr, 100 * r.tpr, s=40, c=CLUSTER_COLORS[i], marker=CLUSTER_MARKERS[i], edgecolors="black",
                   linewidths=0.4, zorder=3, label=f"{r.rule}: {r.desc}")
    ax.plot([0, 100], [0, 100], color="0.7", lw=0.6, ls="--")
    ax.set_xlim(-2, 102); ax.set_ylim(-2, 102)
    ax.set_xlabel(f"Noise windows passing (%, n={n_noise})")
    ax.set_ylabel(f"Pena-matched events passing (%, n={n_real})")
    ax.legend(fontsize=5.2, frameon=False, loc="lower right")
    fs.panel_label(ax, "a")
    ax = axs[1]
    groups = ["original", "strong path", "wide retry", "fixed-velocity origin"]
    rules = [r for r in RULES if r != "catalog"]
    w = 0.8 / len(rules)
    for i, rule in enumerate(rules):
        v = [R[(R.rule == rule) & (R.group == g)].real_share_lb.iloc[0] * 100 for g in groups]
        n = [R[(R.rule == rule) & (R.group == g)].n_pass.iloc[0] for g in groups]
        x = np.arange(len(groups)) + (i - (len(rules) - 1) / 2) * w
        ax.bar(x, v, w * 0.92, color=CLUSTER_COLORS[i], edgecolor="black", linewidth=0.4, label=rule)
        for xi, vi, ni in zip(x, v, n):
            ax.text(xi, max(vi, 0) + 1.5, f"{ni}", ha="center", va="bottom", fontsize=4.8, rotation=90)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{g}\n(n={int(R[(R.rule == 'catalog') & (R.group == g)].n_group.iloc[0])})" for g in groups],
                       fontsize=6)
    ax.set_ylabel("Real share, lower bound (%)")
    ax.set_ylim(0, 112)
    ax.legend(fontsize=5.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3)
    fs.panel_label(ax, "b")
    fig.tight_layout()
    cap = (f"Confidence of the {year} HF catalog (February-December). (a) Fraction of Pena Castro et al.-matched HF "
           "events (known real) against the fraction of quiet-time noise windows at catalog locations that pass "
           "each 1-4 Hz envelope-moveout rule (step-12 audit, stations within 1000 km). (b) Lower bound on the "
           "share of real events among those passing each rule, 1 - FPR/g, where g is the fraction of the group "
           "passing, by how the event entered the catalog: original Stage-1 origin, strong-detection path, v1.2h "
           "±150 s retry, v1.2i fixed-velocity origin; numbers above bars are events passing. The bound assumes "
           "false detections pass no more often than quiet noise windows.")
    fs.save(fig, os.path.join(FIG_DIR, "fig14_hf_confidence"), caption=cap)


def fig_clusters(E, bic, k, T, rule, year):
    C = E[E.cluster >= 0]
    fig = plt.figure(figsize=(fs.WIDTH, 8.6))
    ncol = min(k, 4)
    nrow_map = int(np.ceil(k / ncol))
    gs = fig.add_gridspec(2 + nrow_map, ncol, height_ratios=[1.0, 1.0] + [1.15] * nrow_map, hspace=0.55, wspace=0.35)
    # (a) BIC
    ax = fig.add_subplot(gs[0, 0])
    ks = sorted(bic)
    ax.plot(ks, [bic[q] / 1e3 for q in ks], "o-", color="0.3", ms=4)
    ax.plot([k], [bic[k] / 1e3], "o", color="#D55E00", ms=7, mec="black", mew=0.5)
    ax.set_xlabel("Clusters k"); ax.set_ylabel("BIC (×10³)")
    fs.panel_label(ax, "a")
    # (b) PCA scatter
    ax = fig.add_subplot(gs[0, 1:3] if ncol >= 3 else gs[0, 1])
    for c in range(k):
        d = C[C.cluster == c]
        ax.scatter(d.pc1, d.pc2, s=4, c=CLUSTER_COLORS[c], marker=CLUSTER_MARKERS[c], alpha=0.6, linewidths=0,
                   label=f"cluster {c + 1} ({len(d)})")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.legend(fontsize=5.4, frameon=False, markerscale=2.5, ncol=2, loc="best")
    fs.panel_label(ax, "b")
    # (c) mean spectra
    ax = fig.add_subplot(gs[0, 3] if ncol >= 4 else gs[1, 0])
    for c in range(k):
        d = C[C.cluster == c][["lb_" + b for b in BANDS]]
        m = d.median().values
        ax.plot(BAND_FC, m - m.max(), "-", marker=CLUSTER_MARKERS[c], color=CLUSTER_COLORS[c], ms=3.5, lw=1.2,
                mec="black", mew=0.3)
    ax.set_xscale("log"); ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("log10 amplitude\n(rel. peak)")
    fs.panel_label(ax, "c")
    # (d) feature z-scores
    ax = fig.add_subplot(gs[1, :3] if ncol >= 4 else gs[1, 1:])
    z = (C[FEATS] - C[FEATS].mean()) / C[FEATS].std()
    w = 0.8 / k
    for c in range(k):
        ax.bar(np.arange(len(FEATS)) + (c - (k - 1) / 2) * w, z[C.cluster == c].median().values, w * 0.92,
               color=CLUSTER_COLORS[c], edgecolor="black", linewidth=0.3)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xticks(range(len(FEATS))); ax.set_xticklabels([FEAT_LABEL[f] for f in FEATS], fontsize=6, rotation=20)
    ax.set_ylabel("Median z-score")
    fs.panel_label(ax, "d")
    # (e) local solar hour
    ax = fig.add_subplot(gs[1, 3] if ncol >= 4 else gs[0, 2])
    bins = np.arange(0, 25, 2)
    for c in range(k):
        d = C[C.cluster == c]
        h, _ = np.histogram(local_solar_hour(d.ts.values, d.lon.values), bins=bins)
        ax.plot(bins[:-1] + 1, h / max(h.sum(), 1) * 100, marker=CLUSTER_MARKERS[c], color=CLUSTER_COLORS[c], ms=3,
                lw=1.0, mec="black", mew=0.3)
    ax.axhline(100 / 12, color="0.6", lw=0.6, ls="--")
    ax.set_xlabel("Local solar hour"); ax.set_ylabel("% of cluster")
    ax.set_xticks([0, 6, 12, 18, 24])
    fs.panel_label(ax, "e")
    # (f) maps
    for c in range(k):
        ax = fig.add_subplot(gs[2 + c // ncol, c % ncol], projection=ccrs.SouthPolarStereo())
        S09.setup_south_polar_ax(ax, max_lat=-62.0, rim_labels=False)
        d = C[C.cluster == c]
        ax.scatter(d.lon, d.lat, s=3, c=CLUSTER_COLORS[c], marker=CLUSTER_MARKERS[c], linewidths=0,
                   transform=ccrs.PlateCarree(), zorder=3)
        t = T[T.cluster == c].iloc[0]
        ax.set_title(f"{c + 1}: n={len(d)}, Pena {t.pena_pct:.0f}%, conf. {t.confirmed_pct:.0f}%", fontsize=6.2)
        if c == 0:
            fs.panel_label(ax, "f")
    cap = (f"Unsupervised clustering of {year} HF events passing the '{rule}' rule ({RULES[rule][0]}) with ≥2 "
           f"stations of SNR≥3 within 400 km (n={len(C)}). Features per station (2-8 Hz envelope and 0.5-9 Hz "
           "noise-corrected spectra), corrected for distance and taken as the median over stations: frequency "
           "index, low-frequency ratio, spectral centroid, spectral slope, duration, rise fraction, P/S amplitude "
           "ratio and kurtosis; Gaussian mixture on standardised features. (a) BIC against number of clusters "
           "(chosen k marked). (b) Events on the first two principal components. (c) Median distance-corrected "
           "spectral shape per cluster. (d) Median standardised feature per cluster. (e) Distribution in local "
           "solar time (dashed: uniform). (f) Locations, with the share matched to Pena Castro et al. and the "
           "share passing the 'confirmed' rule.")
    fs.save(fig, os.path.join(FIG_DIR, "fig15_hf_clusters"), caption=cap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2016)
    ap.add_argument("--rule", default="probable", choices=list(RULES))
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--pena-tag", default=None, help="results/pena_compare/<tag> to calibrate TPR (default: "
                                                     "<year>_prod, then <year>_v12i, then the raw catalog)")
    args = ap.parse_args()
    out_dir = os.path.join(RESULTS_DIR, "hf_features", str(args.year))
    A, S = load(args.year, args.pena_tag)
    R, n_noise, n_real = rule_table(A)
    R.to_csv(os.path.join(out_dir, f"hf_rules_{args.year}.csv"), index=False)
    pd.set_option("display.width", 200)
    print(R.round(3).to_string())
    fig_confidence(R, n_noise, n_real, A, args.year)
    E, corr = event_features(S, A)
    print("distance-correction slopes:", {k: round(v, 3) for k, v in corr.items() if k in FEATS})
    E, bic, k, pca = cluster(E, args.rule, args.k)
    print("BIC:", {q: round(v) for q, v in bic.items()}, "-> k =", k)
    T = cluster_table(E, k)
    print(T.round(2).to_string())
    T.to_csv(os.path.join(out_dir, f"hf_clusters_{args.year}.csv"), index=False)
    for name, (_, fn) in RULES.items():
        E[f"pass_{name}"] = fn(E)
    E.to_csv(os.path.join(out_dir, f"hf_events_{args.year}.csv"), index=False)
    fig_clusters(E, bic, k, T, args.rule, args.year)


if __name__ == "__main__":
    main()
