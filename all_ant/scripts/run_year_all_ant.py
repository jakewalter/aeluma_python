#!/usr/bin/env python3
"""
Resumable Multi-Month / Full-Year All-Antarctica Production Runner
==================================================================
Runs the verified 4-stage multi-FDSN workflow month-by-month with per-day and
per-month checkpoints, storing STEIM2-compressed waveforms on /data/all_ant_data/
and writing per-month + cumulative verified catalogs under all_ant/results/.

Usage:
  python3 all_ant/scripts/run_year_all_ant.py --year 2016 --months 2 3 4 5 6 7 8 9 10 11 12
  python3 all_ant/scripts/run_year_all_ant.py --year 2016 --months 2 --workers 12
"""

import argparse
import calendar
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime, read
from obspy.clients.fdsn import Client
from obspy.core.inventory import Channel, Inventory, Network, Station
from obspy.taup import TauPyModel
from pyproj import Geod
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import allant_config as C  # noqa: E402  (central paths; adds repo + beam to sys.path)
REPO_ROOT = C.REPO_ROOT

from beam.core.backprojection import (
    backproject,
    characteristic_functions,
    make_source_grid,
    travel_time_table,
)
from beam.core.curved_wavefront import curved_wavefront_search
from beam.core.template_matching import array_template_correlate

warnings.filterwarnings("ignore")

BASE_DIR = C.ALLANT_DIR
RESULTS_DIR = C.RESULTS_DIR
MONTHLY_RES_DIR = C.MONTHLY_DIR
DATA_ROOT_DEFAULT = C.DATA_ROOT
JAN2016_1HZ = os.path.join(BASE_DIR, "data", "mseed_1hz")
MASTER_TPL_NPZ = C.MASTER_TPL_NPZ

EARTHSCOPE_TOKEN_PATH = C.EARTHSCOPE_TOKEN_PATH
EARTHSCOPE_DATASELECT_URL = "https://service.earthscope.org/fdsnws/dataselect/1/query"

# Fast, reliable Antarctic FDSN archives (excludes slow 100Hz INGV and restricted AUSPASS by default)
FDSN_CENTERS = ["IRIS", "GEOFON", "ORFEUS", "RESIF", "UIB-NORSAR", "IPGP"]

GEOD = Geod(ellps="WGS84")
TAUP = TauPyModel(model="iasp91")


def dist_km(lat1, lon1, lat2, lon2):
    _, _, dm = GEOD.inv(lon1, lat1, lon2, lat2)
    return float(dm) / 1000.0


def dist_deg(lat1, lon1, lat2, lon2):
    return dist_km(lat1, lon1, lat2, lon2) / 111.195


def bandpass_np(x, fs_hz, fmin, fmax, order=4):
    sos = butter(order, [fmin, fmax], btype="bandpass", fs=fs_hz, output="sos")
    return sosfiltfilt(sos, x)


def load_earthscope_token():
    if not os.path.exists(EARTHSCOPE_TOKEN_PATH):
        return None
    try:
        with open(EARTHSCOPE_TOKEN_PATH) as f:
            return json.load(f).get("access_token")
    except Exception:
        return None


def earthscope_bulk_post(bulk_list, token, timeout=180):
    lines = []
    for net, sta, loc, cha, t0, t1 in bulk_list:
        loc_s = loc if (loc and loc.strip()) else "*"
        lines.append(
            f"{net} {sta} {loc_s} {cha} "
            f"{t0.strftime('%Y-%m-%dT%H:%M:%S')} {t1.strftime('%Y-%m-%dT%H:%M:%S')}"
        )
    body = ("\n".join(lines) + "\n").encode("utf-8")
    req = urllib.request.Request(
        EARTHSCOPE_DATASELECT_URL,
        data=body,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "text/plain"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 204:
                return Stream()
            raw = resp.read()
            return read(io.BytesIO(raw), format="MSEED") if raw else Stream()
    except urllib.error.HTTPError as e:
        if e.code == 204:
            return Stream()
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='ignore')[:160]}")


def polite_bulk_fetch(client, center, bulk_list, pause_s=1.5, es_token=None):
    if not bulk_list:
        return Stream()
    backoffs = [60, 120, 240, 360]
    for attempt in range(len(backoffs) + 1):
        try:
            if center == "IRIS" and es_token:
                try:
                    st = earthscope_bulk_post(bulk_list, es_token, timeout=180)
                except RuntimeError as er:
                    # If OAuth token expired (HTTP 401), fall back cleanly to ObsPy IRIS client
                    if "HTTP 401" in str(er) and client is not None:
                        print("[IRIS] OAuth token expired (401); falling back to anonymous FDSN client", flush=True)
                        st = client.get_waveforms_bulk(bulk_list)
                    else:
                        raise
            else:
                st = client.get_waveforms_bulk(bulk_list)
            time.sleep(pause_s)
            return st
        except Exception as e:
            msg = str(e)
            if "204" in msg or "No data available" in msg:
                time.sleep(pause_s * 0.4)
                return Stream()
            if "429" in msg or "rate limit" in msg.lower():
                if attempt < len(backoffs):
                    wait = backoffs[attempt]
                    print(f"[{center}] HTTP 429; sleeping {wait}s ({attempt+1}/{len(backoffs)})", flush=True)
                    time.sleep(wait)
                    continue
                return Stream()
            if len(bulk_list) > 3 and attempt == 0:
                mid = len(bulk_list) // 2
                time.sleep(pause_s)
                return (
                    polite_bulk_fetch(client, center, bulk_list[:mid], pause_s, es_token)
                    + polite_bulk_fetch(client, center, bulk_list[mid:], pause_s, es_token)
                )
            time.sleep(pause_s)
            return Stream()
    return Stream()


def write_mseed_compact(tr, filepath):
    """Write STEIM2-compressed int32 MiniSEED (~4x smaller than FLOAT32) when dynamic range permits."""
    arr = np.asarray(tr.data, dtype=np.float64)
    amax = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if 10.0 <= amax <= 1.5e9:
        tr_out = tr.copy()
        tr_out.data = np.rint(arr).astype(np.int32)
        try:
            tr_out.write(filepath, format="MSEED", encoding="STEIM2")
            return
        except Exception:
            pass
    tr_out = tr.copy()
    tr_out.data = arr.astype(np.float32)
    tr_out.write(filepath, format="MSEED", encoding="FLOAT32")


def clean_and_resample_trace(st_sta, target_sr, day_start, day_end, chan_label):
    if len(st_sta) == 0:
        return None
    st = st_sta.copy()
    locs = sorted(set(tr.stats.location for tr in st), key=lambda x: (0 if x in ("", "00") else 1, x))
    if len(locs) > 1:
        st = st.select(location=locs[0])
    for tr in st:
        tr.data = np.asarray(tr.data, dtype=np.float64)
        if not np.all(np.isfinite(tr.data)):
            tr.data = np.nan_to_num(tr.data, nan=0.0, posinf=0.0, neginf=0.0)
    total_sec = sum(len(tr.data) / max(float(tr.stats.sampling_rate), 1e-3) for tr in st)
    if total_sec < 3600.0:
        return None
    try:
        st.merge(method=1, fill_value=0.0, interpolation_samples=0)
    except Exception:
        st.sort(keys=["npts"], reverse=True)
        st = Stream([st[0]])
    tr = st[0]
    tr.detrend("demean")
    sr = float(tr.stats.sampling_rate)
    try:
        if abs(sr - target_sr) > 1e-3:
            if sr > target_sr:
                tr.filter("lowpass", freq=0.42 * target_sr, corners=4, zerophase=True)
            tr.interpolate(sampling_rate=target_sr, method="lanczos", a=12)
        tr.trim(day_start, day_end, pad=True, fill_value=0.0)
    except Exception:
        return None
    if len(tr.data) < int(target_sr * 3600) or np.std(tr.data) < 1e-12:
        return None
    tr.stats.channel = chan_label
    return tr


def make_day_inventory(rows_list, day_start, day_end, chan_code, srate):
    nets = {}
    for r in rows_list:
        nc = r["network"]
        if nc not in nets:
            nets[nc] = Network(code=nc, stations=[])
        ch = Channel(
            code=chan_code, location_code=r.get("loc", "") or "",
            latitude=float(r["lat"]), longitude=float(r["lon"]),
            elevation=float(r["elev"]), depth=0.0,
            sample_rate=float(srate), start_date=day_start, end_date=day_end,
        )
        sta = Station(
            code=r["station"], latitude=float(r["lat"]), longitude=float(r["lon"]),
            elevation=float(r["elev"]), start_date=day_start, end_date=day_end,
            channels=[ch],
        )
        nets[nc].stations.append(sta)
    return Inventory(networks=list(nets.values()), source="all_ant_multi_fdsn")


def build_month_master_inventory(year, month, out_csv, centers):
    if os.path.exists(out_csv):
        return pd.read_csv(out_csv, dtype={"hf_loc": str, "lp_loc": str})
    ndays = calendar.monthrange(year, month)[1]
    t0 = UTCDateTime(f"{year}-{month:02d}-01T00:00:00")
    t1 = t0 + ndays * 86400.0
    raw = []
    for prio, center in enumerate(centers):
        try:
            cl = Client(center, timeout=25)
            inv = cl.get_stations(
                starttime=t0, endtime=t1, maxlatitude=-60.0,
                channel="BHZ,HHZ,LHZ", level="channel",
            )
            cnt = 0
            for net in inv:
                for sta in net:
                    lat, lon = float(sta.latitude), float(sta.longitude)
                    elev = float(sta.elevation) if sta.elevation is not None else 0.0
                    if not (-90.0 <= lat <= -60.0 and -180.0 <= lon <= 180.0):
                        continue
                    hf_opts, lp_opts = [], []
                    for ch in sta:
                        loc = ch.location_code or ""
                        sr = float(ch.sample_rate) if ch.sample_rate else 0.0
                        if ch.code in ("BHZ", "HHZ") and sr >= 19.0:
                            hf_opts.append((0 if ch.code == "BHZ" else 1, loc, ch.code, sr))
                        elif ch.code == "LHZ" and 0.9 <= sr <= 2.1:
                            lp_opts.append((0, loc, ch.code, sr))
                    if not hf_opts and not lp_opts:
                        continue
                    hf_opts.sort()
                    lp_opts.sort()
                    raw.append({
                        "center": center, "priority": prio,
                        "network": net.code, "station": sta.code, "net_sta": f"{net.code}.{sta.code}",
                        "lat": lat, "lon": lon, "elev": elev,
                        "hf_loc": hf_opts[0][1] if hf_opts else "",
                        "hf_chan": hf_opts[0][2] if hf_opts else "",
                        "lp_loc": lp_opts[0][1] if lp_opts else "",
                        "lp_chan": lp_opts[0][2] if lp_opts else "",
                    })
                    cnt += 1
            print(f"[INV {year}-{month:02d}] {center:10s}: {cnt:3d} Antarctic stations", flush=True)
        except Exception as e:
            print(f"[INV {year}-{month:02d}] {center:10s}: {str(e).splitlines()[0][:80]}", flush=True)

    df_raw = pd.DataFrame(raw)
    rows, seen_sta = [], {}
    for ns, grp in df_raw.sort_values("priority").groupby("net_sta", sort=False):
        first = grp.iloc[0]
        centers_list = list(dict.fromkeys(grp["center"].tolist()))
        in_iris = "IRIS" in centers_list
        hf_g = grp[grp["hf_chan"] != ""]
        lp_g = grp[grp["lp_chan"] != ""]
        sc = first["station"]
        if sc in seen_sta and np.hypot(first["lat"] - seen_sta[sc][0], first["lon"] - seen_sta[sc][1]) < 0.2:
            continue
        seen_sta[sc] = (first["lat"], first["lon"])
        rows.append({
            "network": first["network"], "station": sc, "net_sta": ns,
            "lat": first["lat"], "lon": first["lon"], "elev": first["elev"],
            "primary_center": "IRIS" if in_iris else centers_list[0],
            "source_group": "EarthScope" if in_iris else "Non-EarthScope FDSN",
            "hf_center": hf_g.iloc[0]["center"] if len(hf_g) else "",
            "hf_loc": hf_g.iloc[0]["hf_loc"] if len(hf_g) else "",
            "hf_chan": hf_g.iloc[0]["hf_chan"] if len(hf_g) else "",
            "lp_center": lp_g.iloc[0]["center"] if len(lp_g) else "",
            "lp_loc": lp_g.iloc[0]["lp_loc"] if len(lp_g) else "",
            "lp_chan": lp_g.iloc[0]["lp_chan"] if len(lp_g) else "",
        })
    master = pd.DataFrame(rows).sort_values(["source_group", "primary_center", "net_sta"]).reset_index(drop=True)
    master.to_csv(out_csv, index=False)
    print(f"[INV {year}-{month:02d}] Master deduplicated: {len(master)} stations "
          f"(EarthScope={(master['source_group']=='EarthScope').sum()}, "
          f"Non-ES={(master['source_group']!='EarthScope').sum()})", flush=True)
    return master


def download_month(year, month, master_df, dir_20hz, dir_1hz):
    ndays = calendar.monthrange(year, month)[1]
    days = [date(year, month, d) for d in range(1, ndays + 1)]
    centers = sorted(master_df["primary_center"].unique())

    def worker(center, cdf):
        es_tok = load_earthscope_token() if center == "IRIS" else None
        try:
            cl = Client(center, timeout=150)
        except Exception:
            cl = None
        if cl is None and not (center == "IRIS" and es_tok):
            return
        meta_map = {r["net_sta"]: r.to_dict() for _, r in cdf.iterrows()}
        pause_s = 1.5 if center == "IRIS" else 0.8
        hf_chunk = 25 if center == "IRIS" else 10
        lp_chunk = 60 if center == "IRIS" else 20

        for day_dt in days:
            ds = day_dt.strftime("%Y%m%d")
            o20 = os.path.join(dir_20hz, ds)
            o1 = os.path.join(dir_1hz, ds)
            os.makedirs(o20, exist_ok=True)
            os.makedirs(o1, exist_ok=True)
            marker = os.path.join(o1, f".done_{center}")
            if os.path.exists(marker):
                continue
            t0 = UTCDateTime(f"{day_dt.strftime('%Y-%m-%d')}T00:00:00")
            t1 = t0 + 86440.0
            td = time.time()

            hf_reqs, lp_reqs = [], []
            for _, r in cdf.iterrows():
                if pd.notna(r["hf_center"]) and r["hf_center"] == center:
                    loc = str(r["hf_loc"]) if pd.notna(r["hf_loc"]) and str(r["hf_loc"]) != "" else "*"
                    hf_reqs.append((r["network"], r["station"], loc, r["hf_chan"], t0, t1))
                if pd.notna(r["lp_center"]) and r["lp_center"] == center:
                    loc = str(r["lp_loc"]) if pd.notna(r["lp_loc"]) and str(r["lp_loc"]) != "" else "*"
                    lp_reqs.append((r["network"], r["station"], loc, r["lp_chan"], t0, t1))

            lp_sta = {}
            for i in range(0, len(lp_reqs), lp_chunk):
                for tr in polite_bulk_fetch(cl, center, lp_reqs[i:i + lp_chunk], pause_s, es_tok):
                    lp_sta.setdefault(f"{tr.stats.network}.{tr.stats.station}", Stream()).append(tr)
            hf_sta = {}
            for i in range(0, len(hf_reqs), hf_chunk):
                for tr in polite_bulk_fetch(cl, center, hf_reqs[i:i + hf_chunk], pause_s, es_tok):
                    hf_sta.setdefault(f"{tr.stats.network}.{tr.stats.station}", Stream()).append(tr)

            n20, n1 = 0, 0
            for ns, meta in meta_map.items():
                tr20 = None
                if ns in hf_sta:
                    tr20 = clean_and_resample_trace(hf_sta[ns], 20.0, t0, t0 + 86430.0, "BHZ")
                    if tr20 is not None:
                        ls = tr20.stats.location or "00"
                        write_mseed_compact(tr20, os.path.join(o20, f"{meta['network']}.{meta['station']}.{ls}.BHZ.mseed"))
                        n20 += 1
                tr1 = None
                if ns in lp_sta:
                    tr1 = clean_and_resample_trace(lp_sta[ns], 1.0, t0, t0 + 86430.0, "LHZ")
                if tr1 is None and tr20 is not None:
                    tr1 = clean_and_resample_trace(Stream([tr20.copy()]), 1.0, t0, t0 + 86430.0, "LHZ")
                if tr1 is not None:
                    ls = tr1.stats.location or "00"
                    write_mseed_compact(tr1, os.path.join(o1, f"{meta['network']}.{meta['station']}.{ls}.LHZ.mseed"))
                    n1 += 1
            with open(marker, "w") as f:
                f.write(f"n20={n20} n1={n1}\n")
            print(f"[DL {center:10s}] {ds}: 20Hz={n20:3d}, 1Hz={n1:3d} ({time.time()-td:5.1f}s)", flush=True)

    with ThreadPoolExecutor(max_workers=len(centers)) as ex:
        futs = [ex.submit(worker, c, master_df[master_df["primary_center"] == c]) for c in centers]
        for fut in as_completed(futs):
            fut.result()

    # Build consolidated daily StationXMLs
    meta_by_ns = {r["net_sta"]: r.to_dict() for _, r in master_df.iterrows()}
    for day_dt in days:
        ds = day_dt.strftime("%Y%m%d")
        t0 = UTCDateTime(f"{day_dt.strftime('%Y-%m-%d')}T00:00:00")
        t1 = t0 + 86430.0
        for droot, chan, sr in [(dir_20hz, "BHZ", 20.0), (dir_1hz, "LHZ", 1.0)]:
            ddir = os.path.join(droot, ds)
            ms_files = sorted(f for f in os.listdir(ddir) if f.endswith(".mseed"))
            present = []
            for fn in ms_files:
                pts = fn.split(".")
                if len(pts) >= 4 and f"{pts[0]}.{pts[1]}" in meta_by_ns:
                    m = dict(meta_by_ns[f"{pts[0]}.{pts[1]}"])
                    m["loc"] = "" if pts[2] == "00" else pts[2]
                    present.append(m)
            if present:
                inv = make_day_inventory(present, t0, t1, chan, sr)
                inv.write(os.path.join(ddir, f"inventory_{ds}.xml"), format="STATIONXML")


def fetch_usgs_month(year, month, out_csv):
    if os.path.exists(out_csv):
        df = pd.read_csv(out_csv)
    else:
        ndays = calendar.monthrange(year, month)[1]
        t0 = UTCDateTime(f"{year}-{month:02d}-01T00:00:00") - 7200
        t1 = UTCDateTime(f"{year}-{month:02d}-{ndays:02d}T23:59:59") + 7200
        url = (
            f"https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson"
            f"&starttime={t0.strftime('%Y-%m-%dT%H:%M:%S')}&endtime={t1.strftime('%Y-%m-%dT%H:%M:%S')}&minmagnitude=4.0"
        )
        data = json.loads(urllib.request.urlopen(url, timeout=45).read().decode())
        rows = []
        for f in data.get("features", []):
            p, g = f["properties"], f["geometry"]["coordinates"]
            rows.append({
                "id": f.get("id", ""),
                "time": pd.to_datetime(p["time"], unit="ms", utc=True).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "lat": g[1], "lon": g[0], "depth_km": max(0.0, float(g[2] or 10.0)),
                "mag": float(p["mag"]), "place": p.get("place", ""),
            })
        df = pd.DataFrame(rows)
        df.to_csv(out_csv, index=False)
    df["dt"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)
    df["ts"] = df["dt"].dt.as_unit("ns").astype("int64") // 10**9
    return df


def load_window(root_dir, t0_utc, dur_s, net, sta, chan, target_fs):
    npts = int(round(dur_s * target_fs))
    t1_utc = t0_utc + dur_s
    days = sorted(set([t0_utc.strftime("%Y%m%d"), t1_utc.strftime("%Y%m%d")]))
    parts = []
    for ds in days:
        ms = glob.glob(os.path.join(root_dir, ds, f"{net}.{sta}.*.{chan}.mseed"))
        if ms:
            try:
                parts.append(read(ms[0])[0])
            except Exception:
                pass
    if not parts:
        return None
    for p_tr in parts:
        p_tr.data = np.asarray(p_tr.data, dtype=np.float64)
    st = Stream(parts)
    try:
        st.merge(method=1, fill_value=0.0)
    except Exception:
        return None
    tr = st[0]
    tr.data = np.asarray(tr.data, dtype=np.float64)
    tr.trim(t0_utc, t1_utc, pad=True, fill_value=0.0)
    d = np.asarray(tr.data, dtype=np.float64)
    d = np.pad(d, (0, max(0, npts - len(d))))[:npts]
    if np.count_nonzero(d) < 0.5 * npts or np.std(d) < 1e-12:
        return None
    return d - np.mean(d)


def ensure_master_templates():
    """Extract & save canonical 2016 master templates from January 2016 once."""
    if os.path.exists(MASTER_TPL_NPZ):
        return np.load(MASTER_TPL_NPZ, allow_pickle=True)
    m_jan = pd.read_csv(os.path.join(RESULTS_DIR, "stations_201601_master.csv"))
    sc = {r["net_sta"]: (float(r["lat"]), float(r["lon"])) for _, r in m_jan.iterrows()}
    specs = {
        "PIG_Glacial": (UTCDateTime("2016-01-03T04:57:45"), -75.45, -102.35, 180.0, True,
                        ["YT.MA01", "YT.MA02", "YT.BEAR", "YT.UPTW", "YT.MA03", "YT.MA04", "YT.THUR", "YT.MA07"]),
        "Thwaites_Glacial": (UTCDateTime("2016-01-22T16:09:48"), -75.38, -105.99, 180.0, True,
                             ["YT.DNTW", "YT.BEAR", "YT.MA08", "YT.UPTW", "YT.MA01", "YT.MA03", "YT.MA10", "YT.MA04"]),
        "Balleny_Rock": (UTCDateTime("2016-01-31T17:38:59"), -63.26, 169.15, 240.0, False,
                         ["G.DRV", "IU.SBA", "G.CCD", "ER.HOO", "IU.QSPA", "YT.CLRK", "YT.DNTW"]),
    }
    pack = {}
    for name, (t0, lat, lon, dur, allow_neg, stas) in specs.items():
        waves, offs, valid = [], [], []
        for ns in stas:
            if ns not in sc:
                continue
            net, sta = ns.split(".")
            d = dist_km(lat, lon, sc[ns][0], sc[ns][1])
            off = int(round(max(0.0, d / 3.55 - 30.0)))
            w = load_window(JAN2016_1HZ, t0 + off, dur, net, sta, "LHZ", 1.0)
            if w is None:
                continue
            waves.append(bandpass_np(w, 1.0, 0.02, 0.05, order=4))
            offs.append(off)
            valid.append(ns)
        pack[f"{name}_waves"] = np.vstack(waves)
        pack[f"{name}_offs"] = np.array(offs, dtype=int)
        pack[f"{name}_stas"] = np.array(valid, dtype=object)
        pack[f"{name}_meta"] = np.array([lat, lon, dur, 1.0 if allow_neg else 0.0], dtype=float)
    np.savez(MASTER_TPL_NPZ, **pack)
    print(f"[TEMPLATES] Saved canonical 2016 master templates -> {MASTER_TPL_NPZ}", flush=True)
    return np.load(MASTER_TPL_NPZ, allow_pickle=True)


def _verify_hf_narrow(args):
    """Stage-B as in v1.2f: origin search about -45..+50 s around the Stage-1 time."""
    ev, sta_coords, sta_group, dir_20hz = args
    t_ev = UTCDateTime(int(ev["ts"]))
    ev_lat, ev_lon = float(ev["lat"]), float(ev["lon"])
    dists = sorted(
        (dist_km(ev_lat, ev_lon, la, lo), ns, la, lo)
        for ns, (la, lo) in sta_coords.items()
        if dist_km(ev_lat, ev_lon, la, lo) <= 1600.0
    )
    if len(dists) < 4:
        return None

    win_start = t_ev - 180.0
    win_dur = 540.0
    traces_bp, used_stas, used_coords, snr_list = [], [], {}, []
    n_non_iris = 0
    for d, ns, la, lo in dists[:26]:
        net, sta = ns.split(".")
        arr = load_window(dir_20hz, win_start, win_dur, net, sta, "BHZ", 20.0)
        if arr is None:
            continue
        try:
            filt = bandpass_np(arr, 20.0, 1.0, 4.0, order=4)
        except Exception:
            continue
        env = np.abs(hilbert(filt))
        nmed = float(np.median(env[:int(140 * 20)]))
        if nmed <= 1e-12:
            continue
        s0 = max(150.0, 180.0 + d / 6.8 - 25.0)
        s1 = min(535.0, 180.0 + d / 2.7 + 45.0)
        sig = env[int(s0 * 20):int(s1 * 20)]
        if len(sig) < 100:
            continue
        snr_list.append(float(np.percentile(sig, 98) / nmed))
        traces_bp.append(filt[int(120 * 20):])
        used_stas.append(ns)
        used_coords[ns] = (la, lo)
        if sta_group.get(ns) != "EarthScope":
            n_non_iris += 1
        if len(used_stas) >= 18:
            break

    n_snr35 = int(sum(1 for s in snr_list if s >= 3.5))
    med_snr = float(np.median(snr_list)) if snr_list else 0.0
    n_w1200 = sum(1 for d, *_ in dists if d <= 1200.0)
    min_s = 4 if n_w1200 >= 8 else 3
    if len(used_stas) < 4 or n_snr35 < min_s or (min_s == 3 and med_snr < 2.8):
        return None

    cf, rate = characteristic_functions(
        np.vstack(traces_bp), 20.0, method="sta_lta", sta_s=2.0, lta_s=30.0, smooth_s=1.0, target_rate=5.0
    )
    cf = np.clip(cf / np.maximum(np.percentile(cf, 95, axis=1, keepdims=True), 1e-6), 0.0, 5.0)
    grid = make_source_grid(ev_lat, ev_lon, half_width_km=360.0, step_km=16.0, depths_km=(0.0,))
    tt_p = travel_time_table(grid, used_coords, used_stas, velocity=6.2)
    tt_s = travel_time_table(grid, used_coords, used_stas, velocity=3.5)
    res = backproject([cf, cf], [tt_p, tt_s], rate=rate, start_time=0.0, grid=grid, t0_range=(15.0, 110.0))
    if bool(res.on_edge) or float(res.contrast) < 1.55:
        return None

    err_km = float(np.hypot(res.err_x_km, res.err_y_km))
    bp_ts = int(ev["ts"] + round(float(res.origin_time - 60.0)))
    bp_dt = datetime.utcfromtimestamp(bp_ts).strftime("%Y-%m-%d %H:%M:%S")

    # Spatial amplitude decay (snr_near <= 700 km vs snr_far 1300-3200 km)
    near_l = sorted((dist_km(res.lat, res.lon, la, lo), ns) for ns, (la, lo) in sta_coords.items()
                    if dist_km(res.lat, res.lon, la, lo) <= 700.0)[:10]
    far_all = sorted((dist_km(res.lat, res.lon, la, lo), ns) for ns, (la, lo) in sta_coords.items()
                     if 1300.0 <= dist_km(res.lat, res.lon, la, lo) <= 3200.0)
    far_l = [far_all[i] for i in np.linspace(0, len(far_all) - 1, 10, dtype=int)] if len(far_all) > 10 else far_all

    def measure_snrs(lst, far_mode):
        vals = []
        for d, ns in lst:
            net, sta = ns.split(".")
            x = load_window(dir_20hz, win_start, win_dur, net, sta, "BHZ", 20.0)
            if x is None:
                continue
            try:
                env = np.abs(hilbert(bandpass_np(x, 20.0, 1.0, 4.0, order=4)))
                nm = float(np.median(env[:int(140 * 20)]))
                if nm <= 1e-12:
                    continue
                sig = env[int(160 * 20):int(530 * 20)] if far_mode else env[int(max(150, 180 + d / 6.8 - 25) * 20):int(min(535, 180 + d / 2.7 + 45) * 20)]
                if len(sig) >= 100:
                    vals.append(float(np.percentile(sig, 98) / nm))
            except Exception:
                pass
        return vals

    sn = measure_snrs(near_l, False)
    sf = measure_snrs(far_l, True)
    snr_near = float(np.median(sn)) if sn else np.nan
    snr_far = float(np.median(sf)) if sf else np.nan
    ratio = (snr_near / max(snr_far, 1.0)) if (np.isfinite(snr_near) and np.isfinite(snr_far)) else 0.0

    passed = (
        np.isfinite(snr_near) and snr_near >= 4.0
        and np.isfinite(snr_far) and snr_far <= 3.5
        and ratio >= 1.8
        and (err_km <= 120.0 or ratio >= 8.0)
        and 1.8 <= float(ev["vel_km_s"]) <= 6.5
    )
    path = "standard"
    if not passed and bool(ev.get("strong", False)):
        ratio_s = (snr_near / max(snr_far, 1.0)) if np.isfinite(snr_far) else snr_near
        if np.isfinite(snr_near) and snr_near >= 4.0 and ratio_s >= STRONG_RATIO_MIN and err_km <= STRONG_ERR_KM:
            passed, path = True, "strong"
    if not passed:
        return None
    return {
        "path": path,
        "dt": bp_dt, "ts": bp_ts,
        "lat": round(float(res.lat), 3), "lon": round(float(res.lon), 3),
        "n_uniq_tri": int(ev["nTri"]), "rval": float(ev["rVal"]), "vel_km_s": float(ev["vel_km_s"]),
        "n_sta_snr35": n_snr35, "med_wf_snr": round(med_snr, 2),
        "snr_near": round(snr_near, 2), "snr_far": round(snr_far, 2), "decay_ratio": round(ratio, 2),
        "bp_contrast": round(float(res.contrast), 2), "bp_err_km": round(err_km, 1),
        "n_non_iris": n_non_iris,
    }




def _verify_hf_wide(args):
    """Stage-B with origin search +-BP_HALF_S around the Stage-1 time (retry pass)."""
    ev, sta_coords, sta_group, dir_20hz = args
    t_ev = UTCDateTime(int(ev["ts"]))
    ev_lat, ev_lon = float(ev["lat"]), float(ev["lon"])
    dists = sorted(
        (dist_km(ev_lat, ev_lon, la, lo), ns, la, lo)
        for ns, (la, lo) in sta_coords.items()
        if dist_km(ev_lat, ev_lon, la, lo) <= 1600.0
    )
    if len(dists) < 4:
        return None

    # Origin search +-BP_HALF_S around the Stage-1 time (AELUMA origin times scatter by up to ~150 s).
    # Window: 140 s noise, 10 s guard, then the search span, then 360 s for arrivals.
    pre = BP_HALF_S + 150.0
    win_start = t_ev - pre
    win_dur = pre + BP_HALF_S + 360.0
    tr0 = pre - BP_HALF_S - 60.0          # BP traces start 60 s before the earliest allowed origin
    traces_bp, used_stas, used_coords, snr_list = [], [], {}, []
    n_non_iris = 0
    for d, ns, la, lo in dists[:26]:
        net, sta = ns.split(".")
        arr = load_window(dir_20hz, win_start, win_dur, net, sta, "BHZ", 20.0)
        if arr is None:
            continue
        try:
            filt = bandpass_np(arr, 20.0, 1.0, 4.0, order=4)
        except Exception:
            continue
        env = np.abs(hilbert(filt))
        nmed = float(np.median(env[:int(140 * 20)]))
        if nmed <= 1e-12:
            continue
        s0 = max(pre - BP_HALF_S - 30.0, pre - BP_HALF_S + d / 6.8 - 25.0)
        s1 = min(win_dur - 5.0, pre + BP_HALF_S + d / 2.7 + 45.0)
        sig = env[int(s0 * 20):int(s1 * 20)]
        if len(sig) < 100:
            continue
        snr_list.append(float(np.percentile(sig, 98) / nmed))
        traces_bp.append(filt[int(tr0 * 20):])
        used_stas.append(ns)
        used_coords[ns] = (la, lo)
        if sta_group.get(ns) != "EarthScope":
            n_non_iris += 1
        if len(used_stas) >= 18:
            break

    n_snr35 = int(sum(1 for s in snr_list if s >= 3.5))
    med_snr = float(np.median(snr_list)) if snr_list else 0.0
    n_w1200 = sum(1 for d, *_ in dists if d <= 1200.0)
    min_s = 4 if n_w1200 >= 8 else 3
    if len(used_stas) < 4 or n_snr35 < min_s or (min_s == 3 and med_snr < 2.8):
        return None

    cf, rate = characteristic_functions(
        np.vstack(traces_bp), 20.0, method="sta_lta", sta_s=2.0, lta_s=30.0, smooth_s=1.0, target_rate=5.0
    )
    cf = np.clip(cf / np.maximum(np.percentile(cf, 95, axis=1, keepdims=True), 1e-6), 0.0, 5.0)
    grid = make_source_grid(ev_lat, ev_lon, half_width_km=360.0, step_km=16.0, depths_km=(0.0,))
    tt_p = travel_time_table(grid, used_coords, used_stas, velocity=6.2)
    tt_s = travel_time_table(grid, used_coords, used_stas, velocity=3.5)
    res = backproject([cf, cf], [tt_p, tt_s], rate=rate, start_time=0.0, grid=grid, t0_range=(60.0 - 15.0, 60.0 + 2 * BP_HALF_S + 15.0))
    if bool(res.on_edge) or float(res.contrast) < 1.55:
        return None

    err_km = float(np.hypot(res.err_x_km, res.err_y_km))
    bp_ts = int(ev["ts"] + round(float(res.origin_time - (BP_HALF_S + 60.0))))
    dec_start = UTCDateTime(bp_ts) - 180.0   # decay SNRs measured relative to the BP origin
    bp_dt = datetime.utcfromtimestamp(bp_ts).strftime("%Y-%m-%d %H:%M:%S")

    # Spatial amplitude decay (snr_near <= 700 km vs snr_far 1300-3200 km)
    near_l = sorted((dist_km(res.lat, res.lon, la, lo), ns) for ns, (la, lo) in sta_coords.items()
                    if dist_km(res.lat, res.lon, la, lo) <= 700.0)[:10]
    far_all = sorted((dist_km(res.lat, res.lon, la, lo), ns) for ns, (la, lo) in sta_coords.items()
                     if 1300.0 <= dist_km(res.lat, res.lon, la, lo) <= 3200.0)
    far_l = [far_all[i] for i in np.linspace(0, len(far_all) - 1, 10, dtype=int)] if len(far_all) > 10 else far_all

    def measure_snrs(lst, far_mode):
        vals = []
        for d, ns in lst:
            net, sta = ns.split(".")
            x = load_window(dir_20hz, dec_start, 540.0, net, sta, "BHZ", 20.0)
            if x is None:
                continue
            try:
                env = np.abs(hilbert(bandpass_np(x, 20.0, 1.0, 4.0, order=4)))
                nm = float(np.median(env[:int(140 * 20)]))
                if nm <= 1e-12:
                    continue
                sig = env[int(160 * 20):int(530 * 20)] if far_mode else env[int(max(150, 180 + d / 6.8 - 25) * 20):int(min(535, 180 + d / 2.7 + 45) * 20)]
                if len(sig) >= 100:
                    vals.append(float(np.percentile(sig, 98) / nm))
            except Exception:
                pass
        return vals

    sn = measure_snrs(near_l, False)
    sf = measure_snrs(far_l, True)
    snr_near = float(np.median(sn)) if sn else np.nan
    snr_far = float(np.median(sf)) if sf else np.nan
    ratio = (snr_near / max(snr_far, 1.0)) if (np.isfinite(snr_near) and np.isfinite(snr_far)) else 0.0

    passed = (
        np.isfinite(snr_near) and snr_near >= 4.0
        and np.isfinite(snr_far) and snr_far <= 3.5
        and ratio >= 1.8
        and (err_km <= 120.0 or ratio >= 8.0)
        and 1.8 <= float(ev["vel_km_s"]) <= 6.5
    )
    path = "standard"
    if not passed and bool(ev.get("strong", False)):
        ratio_s = (snr_near / max(snr_far, 1.0)) if np.isfinite(snr_far) else snr_near
        if np.isfinite(snr_near) and snr_near >= 4.0 and ratio_s >= STRONG_RATIO_MIN and err_km <= STRONG_ERR_KM:
            passed, path = True, "strong"
    if not passed:
        return None
    return {
        "path": path,
        "dt": bp_dt, "ts": bp_ts,
        "lat": round(float(res.lat), 3), "lon": round(float(res.lon), 3),
        "n_uniq_tri": int(ev["nTri"]), "rval": float(ev["rVal"]), "vel_km_s": float(ev["vel_km_s"]),
        "n_sta_snr35": n_snr35, "med_wf_snr": round(med_snr, 2),
        "snr_near": round(snr_near, 2), "snr_far": round(snr_far, 2), "decay_ratio": round(ratio, 2),
        "bp_contrast": round(float(res.contrast), 2), "bp_err_km": round(err_km, 1),
        "n_non_iris": n_non_iris,
    }




def verify_hf_event_worker(args):
    r = _verify_hf_event(args)
    if r is not None and bool(args[0].get("alt_origin", False)):
        r["path"] = r["path"] + "_alt"
    return r


def _verify_hf_event(args):
    """Narrow Stage-B first; if it fails, retry with a +-BP_HALF_S origin search. A retry is kept only when its
    origin lies > BP_RETRY_MIN_SHIFT_S from the Stage-1 time (out of reach of the narrow search) and its BP
    contrast is >= BP_RETRY_CONTRAST (v1.2g test: a plain wide search swapped real events for noisier peaks)."""
    r = _verify_hf_narrow(args)
    if bool(args[0].get("coarse", False)):
        if r is not None:
            r["path"] = r["path"] + "_coarse"
        return r          # coarse times are already within ~+-60 s: no wide retry
    if r is not None:
        return r
    r = _verify_hf_wide(args)
    if r is None:
        return None
    if abs(r["ts"] - int(args[0]["ts"])) <= BP_RETRY_MIN_SHIFT_S or r["bp_contrast"] < BP_RETRY_CONTRAST:
        return None
    r["path"] = r["path"] + "_retry"
    return r

def scan_band1_day_worker(args):
    ds, sub_name, sta_list, sta_coords, dir_1hz = args
    day_t0 = UTCDateTime(f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}T00:00:00")
    traces, staltas, lats, lons = [], [], [], []
    for ns in sta_list:
        net, sta = ns.split(".")
        x = load_window(dir_1hz, day_t0, 86400.0, net, sta, "LHZ", 1.0)
        if x is None:
            continue
        try:
            xf = bandpass_np(x, 1.0, 0.02, 0.05, order=4)
        except Exception:
            continue
        env = np.abs(hilbert(xf))
        sta_e = np.convolve(env, np.ones(90) / 90.0, mode="same")
        lta_e = np.convolve(env, np.ones(2400) / 2400.0, mode="same")
        ratio = sta_e / np.maximum(lta_e, np.percentile(lta_e, 10) + 1e-12)
        ratio[:1200] = 0.0
        ratio[-1200:] = 0.0
        traces.append(xf)
        staltas.append(ratio)
        lats.append(sta_coords[ns][0])
        lons.append(sta_coords[ns][1])
    if len(traces) < 5:
        return []
    st_tol = maximum_filter1d(np.vstack(staltas), size=180, axis=1)
    n_trig = (st_tol >= 2.6).sum(axis=0)
    med_st = np.median(st_tol, axis=0)
    min_n = max(5, int(np.ceil(0.5 * len(traces))))
    peaks, _ = find_peaks(np.where(n_trig >= min_n, med_st, 0.0), height=2.5, distance=600)
    tr_mat = np.vstack(traces)
    dets = []
    for pk in peaks:
        i0, i1 = max(0, int(pk) - 200), min(86400, int(pk) + 320)
        if i1 - i0 < 360:
            continue
        seg = tr_mat[:, i0:i1]
        seg = seg / np.maximum(np.std(seg, axis=1, keepdims=True), 1e-12)
        res = curved_wavefront_search(
            seg, lats, lons, sampling_rate=1.0,
            ranges_km=[250.0, 500.0, 900.0, 1500.0, 2500.0, 4000.0, np.inf],
            velocities_km_s=[2.8, 3.2, 3.5, 3.8, 4.2],
        )
        if res.semblance < 0.30 or not (3.0 <= res.velocity_km_s <= 4.3):
            continue
        ev_utc = day_t0 + float(pk)
        dets.append({
            "subarray": sub_name, "dt": ev_utc.strftime("%Y-%m-%d %H:%M:%S"),
            "ts": int(ev_utc.timestamp), "n_trig": int(n_trig[pk]),
            "med_stalta": round(float(med_st[pk]), 2), "semblance": round(float(res.semblance), 3),
            "baz_deg": round(float(res.baz_deg), 1), "vel_km_s": round(float(res.velocity_km_s), 2),
            "est_lat": round(float(res.lat), 2) if np.isfinite(res.lat) else np.nan,
            "est_lon": round(float(res.lon), 2) if np.isfinite(res.lon) else np.nan,
        })
    return dets


# ---------------------------------------------------------------------------------------------
# Stage C1b: continental band-1 envelope stack (v1.2)
# The fixed-box curved-wavefront groups need at least half their stations to trigger within ~180 s,
# which a continent-wide group (stations 450+ km apart) can never satisfy. Here each station's
# 0.02-0.05 Hz STA/LTA characteristic function is shifted by the surface-wave travel time to every
# node of a ~200 km grid south of 60S and stacked, so sparse permanent stations can locate events.
# ---------------------------------------------------------------------------------------------
CSTACK_GRID_KM = 200.0
CSTACK_MAX_LAT = -60.0            # stations used in the stack lie south of this; Antarctic catalog limit
# Grid stops at 60S: for sources outside the station network the envelope stack fixes azimuth but not
# range, so a grid extended farther north only moves such events to the new edge.
CSTACK_GRID_MAX_LAT = -60.0
CSTACK_EDGE_LAT = -61.5           # best node north of this = grid edge (source outside the network)
CSTACK_DMAX_KM = 5000.0           # stations farther than this from a node do not contribute
CSTACK_VELS = (3.2, 3.6, 4.0)     # Rayleigh group velocities tried (km/s)
CSTACK_DT = 5.0                   # stacking sample interval (s)
CSTACK_TOL_BANDS = ((1500.0, 40.0), (3000.0, 80.0), (np.inf, 120.0))  # (max dist km, +/- s) travel-time tolerance
CSTACK_SPACING_KM = 150.0         # station declustering so dense arrays do not dominate
CSTACK_MAX_STA = 45
CSTACK_TRIG = 2.6                 # station STA/LTA counted as triggered
CSTACK_MIN_TRIG = 5
CSTACK_MIN_FRAC = 0.5             # triggered / available stations at the best node
CSTACK_MIN_COMPLETE = 0.9         # fraction of the day with real (non-gap) samples
CSTACK_MAX_TRIGRATE_X = 3.0       # drop stations triggering > this x the daily median rate

# Stations on floating ice (icebergs, ice shelves) record ice/ocean noise in band 1 and drift.
# Network codes are reused, so the exclusion is limited to the deployment years.
FLOATING_ICE = [("XV.", 2003, 2006), ("XH.RS", 2014, 2016), ("XH.DR", 2014, 2016)]


def is_floating(ns, year):
    return any(ns.startswith(p) and y0 <= int(year) <= y1 for p, y0, y1 in FLOATING_ICE)


def lhz_completeness(dir_1hz, ym, ns):
    """Mean fraction of each day of the month covered by LHZ samples (header-only read)."""
    fr = []
    for f in glob.glob(os.path.join(dir_1hz, f"{ym}*", f"{ns}.*.LHZ.mseed")):
        try:
            fr.append(min(1.0, sum(tr.stats.npts for tr in read(f, headonly=True)) / 86400.0))
        except Exception:
            pass
    return fr


def build_cstack_grid():
    nodes = []
    lat = -89.0
    while lat <= CSTACK_GRID_MAX_LAT + 1e-6:
        dlon = CSTACK_GRID_KM / (111.195 * max(np.cos(np.radians(lat)), 0.02))
        n = max(1, int(np.ceil(360.0 / dlon)))
        for k in range(n):
            nodes.append((lat, -180.0 + (k + 0.5) * 360.0 / n))
        lat += CSTACK_GRID_KM / 111.195
    return np.array(nodes)


def _gc_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = (np.radians(np.asarray(v, float)) for v in (la1, lo1, la2, lo2))
    c = np.sin(la1) * np.sin(la2) + np.cos(la1) * np.cos(la2) * np.cos(lo1 - lo2)
    return 6371.0 * np.arccos(np.clip(c, -1.0, 1.0))


def _station_cf(x):
    """Band-1 STA/LTA ratio at 1 Hz with gap edges masked; returns (ratio, real-sample fraction)."""
    flat = np.zeros(len(x), dtype=bool)
    d = np.diff(x)
    run = np.concatenate([[False], d == 0.0])
    # mark runs of >= 10 identical samples (zero-filled gaps after demeaning)
    k = np.convolve(run.astype(float), np.ones(10), mode="same") >= 10
    flat |= k
    real = 1.0 - flat.mean()
    xf = bandpass_np(np.where(flat, 0.0, x - np.median(x[~flat]) if (~flat).any() else x), 1.0, 0.02, 0.05, order=4)
    env = np.abs(hilbert(xf))
    sta_e = np.convolve(env, np.ones(90) / 90.0, mode="same")
    lta_e = np.convolve(env, np.ones(2400) / 2400.0, mode="same")
    ratio = sta_e / np.maximum(lta_e, np.percentile(lta_e, 10) + 1e-12)
    bad = np.convolve(flat.astype(float), np.ones(1201), mode="same") > 0   # +/- 600 s around gaps
    ratio[bad] = 0.0
    ratio[:1200] = 0.0
    ratio[-1200:] = 0.0
    return ratio, real


def continental_stack_day_worker(args):
    ds, sta_list, sta_coords, dir_1hz, nodes = args
    day_t0 = UTCDateTime(f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}T00:00:00")
    names, cfs, rates, la, lo = [], [], [], [], []
    for ns in sta_list:
        net, sta = ns.split(".")
        x = load_window(dir_1hz, day_t0, 86400.0, net, sta, "LHZ", 1.0)
        if x is None:
            continue
        try:
            ratio, real = _station_cf(x)
        except Exception:
            continue
        if real < CSTACK_MIN_COMPLETE:
            continue
        names.append(ns)
        rates.append(float((ratio >= CSTACK_TRIG).mean()))
        cfs.append(ratio)
        la.append(sta_coords[ns][0])
        lo.append(sta_coords[ns][1])
    if len(cfs) < CSTACK_MIN_TRIG:
        return []
    rates = np.array(rates)
    keep = rates <= max(CSTACK_MAX_TRIGRATE_X * np.median(rates), 0.02)
    names = [n for n, k in zip(names, keep) if k]
    cfs = [c for c, k in zip(cfs, keep) if k]
    la, lo = np.array(la)[keep], np.array(lo)[keep]
    if len(cfs) < CSTACK_MIN_TRIG:
        return []
    step = int(CSTACK_DT)
    nt = 86400 // step
    # log STA/LTA, block-max to CSTACK_DT, then widen by a distance-dependent travel-time tolerance
    L0 = np.vstack([np.log(np.maximum(c, 1.0))[: nt * step].reshape(nt, step).max(1) for c in cfs])
    maxlag = int(np.ceil(CSTACK_DMAX_KM / min(CSTACK_VELS) / CSTACK_DT)) + 1
    LB, TB = [], []
    for _, tol_s in CSTACK_TOL_BANDS:
        tol = int(round(tol_s / CSTACK_DT))
        L = maximum_filter1d(L0, size=2 * tol + 1, axis=1)
        LB.append(np.pad(L, ((0, 0), (0, maxlag))).astype(np.float32))
        TB.append(np.pad((L >= np.log(CSTACK_TRIG)).astype(np.float32), ((0, 0), (0, maxlag))))
    D = _gc_km(nodes[:, 0][:, None], nodes[:, 1][:, None], la[None], lo[None])
    band = np.searchsorted([b for b, _ in CSTACK_TOL_BANDS], D)  # tolerance band per node/station
    best_s = np.zeros(nt, np.float32)
    best_n = np.zeros(nt, np.int16)
    best_m = np.zeros(nt, np.int16)
    best_node = np.full(nt, -1, np.int32)
    best_v = np.zeros(nt, np.float32)
    for j in range(len(nodes)):
        use = np.where(D[j] <= CSTACK_DMAX_KM)[0]
        if len(use) < CSTACK_MIN_TRIG:
            continue
        for v in CSTACK_VELS:
            lags = np.round(D[j, use] / v / CSTACK_DT).astype(int)
            s = np.zeros(nt, np.float32)
            n = np.zeros(nt, np.float32)
            for i, g in zip(use, lags):
                b = band[j, i]
                s += LB[b][i, g:g + nt]
                n += TB[b][i, g:g + nt]
            s /= len(use)
            ok = (n >= CSTACK_MIN_TRIG) & (n >= CSTACK_MIN_FRAC * len(use))
            better = ok & (s > best_s)
            if better.any():
                best_s[better] = s[better]
                best_n[better] = n[better]
                best_m[better] = len(use)
                best_node[better] = j
                best_v[better] = v
    peaks, _ = find_peaks(best_s, distance=int(600 / CSTACK_DT))
    dets = []
    for pk in peaks:
        j = int(best_node[pk])
        if j < 0 or best_s[pk] <= 0:
            continue
        # azimuthal gap of triggered stations seen from the node (location quality)
        use = np.where(D[j] <= CSTACK_DMAX_KM)[0]
        lags = np.round(D[j, use] / best_v[pk] / CSTACK_DT).astype(int)
        trig = [i for i, g in zip(use, lags) if TB[band[j, i]][i, pk + g] > 0]
        az = np.sort([(np.degrees(np.arctan2(
            np.sin(np.radians(lo[i] - nodes[j, 1])) * np.cos(np.radians(la[i])),
            np.cos(np.radians(nodes[j, 0])) * np.sin(np.radians(la[i])) -
            np.sin(np.radians(nodes[j, 0])) * np.cos(np.radians(la[i])) * np.cos(np.radians(lo[i] - nodes[j, 1]))
        )) + 360) % 360 for i in trig])
        gap = float(np.max(np.diff(np.concatenate([az, [az[0] + 360]])))) if len(az) > 1 else 360.0
        ev_utc = day_t0 + float(pk * CSTACK_DT)
        dists = D[j, trig]
        dets.append({
            "subarray": "Continental_Stack", "dt": ev_utc.strftime("%Y-%m-%d %H:%M:%S"),
            "ts": int(ev_utc.timestamp), "n_trig": int(best_n[pk]), "n_avail": int(best_m[pk]),
            "n_day_sta": len(cfs), "stack": round(float(best_s[pk]), 3),
            "vel_km_s": float(best_v[pk]), "est_lat": round(float(nodes[j, 0]), 2),
            "est_lon": round(float(nodes[j, 1]), 2), "az_gap": round(gap, 0),
            "dmin_km": round(float(dists.min()), 0) if len(dists) else np.nan,
            "dmax_km": round(float(dists.max()), 0) if len(dists) else np.nan,
            "trig_sta": ";".join(names[i] for i in trig),
        })
    return dets


# Moveout check for stack events (coherent surface-wave moveout across the triggered stations).
MOVEOUT_PRE, MOVEOUT_POST = 1500.0, 2300.0
MOVEOUT_MAX_STA = 25
MOVEOUT_SNR = 3.0
MOVEOUT_MIN_DET = 5
MOVEOUT_R2 = 0.6
MOVEOUT_VEL = (2.6, 4.6)


def lp_moveout_check(ts, lat, lon, stas, dir_1hz):
    """Band-1 envelope peaks in the surface-wave window on up to 25 LHZ stations within CSTACK_DMAX_KM of
    (lat, lon), linear moveout fit on peaks with SNR >= 3. Returns dict with class coherent/partial/none."""
    t0 = UTCDateTime(float(ts))
    near = sorted((float(_gc_km(lat, lon, la, lo)), ns) for ns, la, lo in stas)
    near = [x for x in near if x[0] <= CSTACK_DMAX_KM]
    rows = []
    for d, ns in near:
        if len(rows) >= MOVEOUT_MAX_STA:
            break
        x = load_window(dir_1hz, t0 - MOVEOUT_PRE, MOVEOUT_PRE + MOVEOUT_POST, *ns.split("."), "LHZ", 1.0)
        if x is None:
            continue
        try:
            xf = bandpass_np(x, 1.0, 0.02, 0.05, order=4)
        except Exception:
            continue
        env = np.convolve(np.abs(hilbert(xf)), np.ones(60) / 60.0, mode="same")
        noise = float(np.median(env[100:int(MOVEOUT_PRE - 200)]))
        if noise <= 0:
            continue
        a = int(MOVEOUT_PRE + max(0.0, d / 4.5 - 100))
        b = int(min(MOVEOUT_PRE + MOVEOUT_POST - 30, MOVEOUT_PRE + d / 2.8 + 200))
        if b - a < 120:
            continue
        k = a + int(np.argmax(env[a:b]))
        rows.append((d, k - MOVEOUT_PRE, float(env[k] / noise)))
    det = [r for r in rows if r[2] >= MOVEOUT_SNR]
    out = {"mo_n_sta": len(rows), "mo_n_det": len(det), "mo_v": np.nan, "mo_r2": np.nan,
           "mo_med_snr": round(float(np.median([r[2] for r in rows])), 2) if rows else np.nan}
    if len(det) >= 3:
        dd = np.array([r[0] for r in det]); tt = np.array([r[1] for r in det])
        if np.ptp(dd) > 300:
            A = np.vstack([dd, np.ones_like(dd)]).T
            (sl, ic), *_ = np.linalg.lstsq(A, tt, rcond=None)
            ss = np.sum((tt - tt.mean()) ** 2)
            out["mo_r2"] = round(float(1 - np.sum((tt - A @ np.array([sl, ic])) ** 2) / ss), 3) if ss > 0 else np.nan
            out["mo_v"] = round(float(1 / sl), 2) if sl > 1e-5 else np.inf
    v, r2 = out["mo_v"], out["mo_r2"]
    inv = np.isfinite(v) and MOVEOUT_VEL[0] <= v <= MOVEOUT_VEL[1]
    if out["mo_n_det"] >= MOVEOUT_MIN_DET and np.isfinite(r2) and r2 >= MOVEOUT_R2 and inv:
        out["mo_class"] = "coherent"
    elif out["mo_n_det"] >= 3 and ((np.isfinite(r2) and r2 >= 0.4) or inv):
        out["mo_class"] = "partial"
    else:
        out["mo_class"] = "none"
    return out


def _moveout_worker(args):
    i, ts, lat, lon, stas, dir_1hz = args
    return i, lp_moveout_check(ts, lat, lon, stas, dir_1hz)


# Teleseism-tag plausibility. The bare R1 window (d/4.5-180 s .. d/2.8+300 s, ~30 min wide at 10,000 km) is
# wide enough to match unrelated distant moderate events to real Southern Ocean stack events, so a tag also
# needs a small median R1 arrival residual over the triggered stations. Azimuth alone does not separate them
# (W Pacific and Balleny lie in similar directions from the network) but is kept as a second check on
# edge-located events.
TELE_RES_VEL = 3.7        # Rayleigh group velocity for the predicted R1 arrival (km/s)
TELE_MAX_RES_S = 300.0    # max |median(observed - predicted)| R1 arrival residual over triggered stations (s)
TELE_RES_MMAX = 5.5       # residual check only below this magnitude: chance overlap with an M>=5.5 R1 window is
                          # rare, and their residuals are noisy
TELE_MAX_DAZ = 60.0       # edge-located stack event: max azimuth mismatch seen from the triggered stations (deg)


def _azimuth_deg(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = (np.radians(float(v)) for v in (la1, lo1, la2, lo2))
    x = np.sin(lo2 - lo1) * np.cos(la2)
    y = np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(lo2 - lo1)
    return float(np.degrees(np.arctan2(x, y)) % 360.0)


def _centroid(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    x, y, z = (np.cos(la) * np.cos(lo)).mean(), (np.cos(la) * np.sin(lo)).mean(), np.sin(la).mean()
    return float(np.degrees(np.arctan2(z, np.hypot(x, y)))), float(np.degrees(np.arctan2(y, x)))


def tag_band1_teleseism(ts_arr_lo, ts_arr_hi, sta_lat, sta_lon, usgs, node=None, edge=False):
    """Return (tag, USGS row) if any M>=4.5 surface wave (R1, or R2 for M>=6.5, or anything within 3 h of
    an M>=7) reaches the stations between ts_arr_lo and ts_arr_hi; ('', None) otherwise.
    node = (origin ts, lat, lon, group velocity) of a stack event: an R1 match then also needs the observed
    arrivals at the triggered stations within TELE_MAX_RES_S of the USGS prediction (M < TELE_RES_MMAX only), and for an edge-located
    event (edge=True) the USGS event within TELE_MAX_DAZ of the node azimuth. R2 / M>=7 coda: time window only."""
    u = usgs[(usgs["mag"] >= 4.5) & (usgs["ts"] <= ts_arr_hi) & (usgs["ts"] >= ts_arr_lo - 4 * 3600)]
    sla, slo = np.asarray(sta_lat, float), np.asarray(sta_lon, float)
    if node is not None:
        n_ts, n_la, n_lo, n_v = node
        obs = n_ts + _gc_km(n_la, n_lo, sla, slo) / n_v
        c_la, c_lo = _centroid(sla, slo)
        n_az = _azimuth_deg(c_la, c_lo, n_la, n_lo)
    # events south of 60S first: a local event that passes the checks wins over a larger distant one
    u = u.assign(_s60=u["lat"] <= -60).sort_values(["_s60", "mag"], ascending=[False, False])
    for _, e in u.iterrows():
        d = _gc_km(e["lat"], e["lon"], sla, slo)
        r1_ok = (e["ts"] + d.min() / 4.5 - 180) <= ts_arr_hi and ts_arr_lo <= (e["ts"] + d.max() / 2.8 + 300)
        if r1_ok and node is not None:
            if e["mag"] < TELE_RES_MMAX:
                r1_ok = abs(float(np.median(obs - (e["ts"] + d / TELE_RES_VEL)))) <= TELE_MAX_RES_S
            if r1_ok and edge:
                r1_ok = abs((_azimuth_deg(c_la, c_lo, e["lat"], e["lon"]) - n_az + 180.0) % 360.0 - 180.0) <= TELE_MAX_DAZ
        w = []
        if e["mag"] >= 6.5:
            d2 = 40030.0 - d
            w.append((e["ts"] + d2.min() / 4.5 - 180, e["ts"] + d2.max() / 2.8 + 300))
        if e["mag"] >= 7.0:
            w.append((e["ts"], e["ts"] + 3 * 3600))
        if r1_ok or any(a <= ts_arr_hi and ts_arr_lo <= b for a, b in w):
            sfx = "_S60" if e["lat"] <= -60 else ""
            return f"USGS_SW{sfx} M{e['mag']:.1f}", e
    return "", None


# Strong Stage-1 detections (many coherent triads) get a relaxed verification path so that large
# local events are not lost to the teleseism-oriented velocity and far-SNR gates.
BP_HALF_S = 150.0         # retry-pass Stage-B origin search half-width around the Stage-1 time
BP_RETRY_MIN_SHIFT_S = 40.0
BP_RETRY_CONTRAST = 2.0
COARSE_MIN_NTRI = 6       # --coarse-candidates: AELUMA coarse clusters with >= this many triads ...
COARSE_MATCH_S, COARSE_MATCH_KM = 30.0, 100.0   # ... and no prefiltered refined location this close are added
ALT_ORIGIN_VREF = 3.5      # --alt-origins: driver2 --origin-vref (km/s) run into <data_root>/<ym>/stage1_vref/
ALT_MATCH_S, ALT_MATCH_KM = 10.0, 20.0   # alt detections this close to an original one are not added again
COARSE_VEL_PLACEHOLDER = 3.5  # coarse clusters carry no slowness; Stage-B velocity gate is not applied to them
STRONG_NTRI = 20
STRONG_RVAL = 0.90
STRONG_VEL = (1.2, 9.0)
STRONG_RATIO_MIN = 1.2
STRONG_ERR_KM = 200.0

# Thresholds are recorded per month in run_manifest.json.
# Keep in sync with the inline gates below; changing any gate means bumping PIPELINE_VERSION.
PIPELINE_VERSION = "all_ant-v1.2i (--alt-origins: Stage-1 re-refined with fixed-velocity origin as extra Stage-B candidates, Stage-B retry with +-150 s origin search for failed Stage-1 candidates, kept if shifted >40 s and BP contrast >=2.0, strong-detection path + continental band-1 stack with moveout gate, teleseism R1 tags need arrival residual <=300 s below M5.5 and edge-azimuth agreement, S60 USGS events tried first, known-USGS S60 entries, CW kept under rejected stack events, Offshore_LP_Band1 category, quality-ranked LP groups)"
THRESHOLDS = {
    "stage1": {"seismicflag": 6, "band_hz": [1, 4], "rmin_km": 20, "rtmx_km": 1000, "min_ntri": 3},
    "hf_prefilter": {"rVal_min": 0.45, "vel_km_s": [1.8, 6.5]},
    "hf_snr": {"sta_snr": 3.5, "min_sta_dense": 4, "min_sta_sparse": 3, "sparse_med_snr": 2.8, "min_used_sta": 4},
    "hf_bp": {"retry": {"origin_search_s": BP_HALF_S, "min_shift_s": BP_RETRY_MIN_SHIFT_S, "contrast_min": BP_RETRY_CONTRAST}, "contrast_min": 1.55, "reject_on_edge": True, "vp": 6.2, "vs": 3.5, "half_width_km": 360, "step_km": 16},
    "hf_decay": {"snr_near_min": 4.0, "snr_far_max": 3.5, "ratio_min": 1.8, "err_km_max": 120.0, "err_override_ratio": 8.0},
    "hf_taup_veto": {"so_mag": 4.5, "so_lat_max": -45.0, "so_dist_deg": 25.0, "tele_mag": 4.8, "tele_if_ratio_below": 3.5, "tele_tol_s": 240},
    "hf_dedup": {"dt_s": 120, "dist_km": 350},
    "hf_strong_path": {"nTri_min": STRONG_NTRI, "rVal_min": STRONG_RVAL, "vel_km_s": list(STRONG_VEL),
                       "gate": {"snr_near_min": 4.0, "ratio_min": STRONG_RATIO_MIN, "err_km_max": STRONG_ERR_KM,
                                "contrast_min": 1.55, "reject_on_edge": True},
                       "taup_veto": "teleseism check (M>=4.8, +-240 s) applied regardless of decay ratio",
                       "why": "large local events fail the standard velocity / far-SNR gates (Pena 2016 M>=2.5 audit)"},
    "lp_band1": {"band_hz": [0.02, 0.05], "stalta_trig": 2.6, "peak_height": 2.5, "semblance_min": 0.30, "vel_km_s": [3.0, 4.3],
                 "groups": ["WestAnt_Amundsen", "VictoriaLand_TAM"],
                 "station_rank": "days with >=90% LHZ samples; floating-ice deployments excluded"},
    "lp_stack": {"grid_km": CSTACK_GRID_KM, "max_lat": CSTACK_MAX_LAT, "grid_max_lat": CSTACK_GRID_MAX_LAT, "edge_lat": CSTACK_EDGE_LAT, "dmax_km": CSTACK_DMAX_KM, "vels": list(CSTACK_VELS),
                 "dt_s": CSTACK_DT, "tol_bands": [[float(a), b] for a, b in CSTACK_TOL_BANDS], "spacing_km": CSTACK_SPACING_KM,
                 "max_sta": CSTACK_MAX_STA, "trig": CSTACK_TRIG, "min_trig": CSTACK_MIN_TRIG, "min_frac": CSTACK_MIN_FRAC,
                 "min_complete": CSTACK_MIN_COMPLETE, "max_trigrate_x": CSTACK_MAX_TRIGRATE_X,
                 "cluster_s": 900, "tele_tag": "USGS M>=4.5 R1 window; R2 for M>=6.5; 3 h after M>=7",
                 "catalog_rule": "tag Antarctic_LP, loc_quality ok (gap<=270, not north of edge_lat), moveout coherent, est_lat<=max_lat; "
                                 "USGS-tagged events located south of 60S added as Antarctic_LP_Known (USGS location)",
                 "cw_fold_in": "only into cataloged or USGS-explained stack events; otherwise kept with the stack verdict in notes",
                 "offshore": "CW entries under a grid-edge stack event -> Offshore_LP_Band1 at the stack edge node (azimuth only)",
                 "moveout": {"max_sta": MOVEOUT_MAX_STA, "snr": MOVEOUT_SNR, "min_det": MOVEOUT_MIN_DET,
                             "r2": MOVEOUT_R2, "vel_km_s": list(MOVEOUT_VEL)}},
    "templates": {"min_corr": 0.38, "min_corr_neg": 0.42, "min_gr": 4.2, "min_z_mad": 6.2, "min_sta": 3,
                   "note": "2016 master templates (YT/G stations); expected to yield nothing before ~2009"},
}


def write_run_manifest(m_res_dir, ym, centers, master_df, counts):
    try:
        commit = subprocess.run(["git", "-C", REPO_ROOT, "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", REPO_ROOT, "status", "--porcelain", "--", "all_ant/scripts"],
                                    capture_output=True, text=True).stdout.strip())
    except Exception:
        commit, dirty = "unknown", True
    man = {
        "month": ym, "pipeline_version": PIPELINE_VERSION, "git_commit": commit, "scripts_dirty": dirty,
        "run_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "centers": centers,
        "n_stations": int(len(master_df)),
        "n_stations_by_center": {k: int(v) for k, v in master_df["primary_center"].value_counts().items()},
        "counts": counts, "thresholds": THRESHOLDS,
    }
    with open(os.path.join(m_res_dir, "run_manifest.json"), "w") as f:
        json.dump(man, f, indent=2)


def read_sourcelocs(files):
    """Concatenate AELUMA SourceLocs_*_flag6.txt files into the Stage-1 table used by the pipeline."""
    dfs = []
    for sf in files:
        try:
            d = pd.read_csv(sf, sep=r"\s+")
            if len(d):
                dfs.append(d)
        except Exception:
            pass
    raw = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if len(raw):
        dts = [
            pd.to_datetime(str(int(r["Date"])), format="%Y%m%d")
            + pd.to_timedelta(int(r["HH"]), "h") + pd.to_timedelta(int(r["MM"]), "m") + pd.to_timedelta(float(r["SS"]), "s")
            for _, r in raw.iterrows()
        ]
        raw["dt"] = pd.to_datetime(dts)
        raw["ts"] = raw["dt"].dt.as_unit("ns").astype("int64") // 10**9
        raw["vel_km_s"] = np.where(raw["Vslow"] > 0, 1.0 / raw["Vslow"], np.nan)
        raw["lat"] = raw["Lat"]
        raw["lon"] = raw["Lon"]
    return raw


def stage1_alt_origins(data_root, ym, dir_20hz, workers, raw_f6):
    """Re-run AELUMA driver2 with a fixed-velocity origin (--origin-vref) into <data_root>/<ym>/stage1_vref/<day>/
    (triad files and inventories symlinked from the production day folders, which are left untouched) and return
    the detections whose origin moved: driver2's free time-distance regression can shift the origin by 100-300 s
    (2016 Pena review). Both origins go to Stage B; dedup keeps one event."""
    alt_root = os.path.join(data_root, ym, "stage1_vref")
    days = sorted(os.path.basename(os.path.dirname(f))
                  for f in glob.glob(os.path.join(dir_20hz, f"{ym}??", "triadsraw_*_flag6.out")))
    if len(glob.glob(os.path.join(alt_root, f"{ym}??", "SourceLocs_*_flag6.txt"))) < len(days):
        for day in days:
            src, dst = os.path.join(dir_20hz, day), os.path.join(alt_root, day)
            os.makedirs(dst, exist_ok=True)
            for f in [f"triadsraw_{day}_flag6.out"] + [os.path.basename(x) for x in glob.glob(os.path.join(src, "*.xml"))]:
                if not os.path.lexists(os.path.join(dst, f)):
                    os.symlink(os.path.join(src, f), os.path.join(dst, f))
        subprocess.run([
            sys.executable, "AELUMA_multiprocessing_driver2.py",
            "--project_folder", alt_root, "--seismicflag", "6", "--max_workers", str(workers),
            "--min-ntri", "3", "--overwrite", "--origin-vref", str(ALT_ORIGIN_VREF),
        ], cwd=REPO_ROOT, check=True)
    alt = read_sourcelocs(sorted(glob.glob(os.path.join(alt_root, f"{ym}??", "SourceLocs_*_flag6.txt"))))
    if not len(alt) or not len(raw_f6):
        return alt
    rt, rla, rlo = raw_f6["ts"].values, raw_f6["lat"].values, raw_f6["lon"].values
    keep = [not ((np.abs(rt - t) <= ALT_MATCH_S) & (_gc_km(la, lo, rla, rlo) <= ALT_MATCH_KM)).any()
            for t, la, lo in zip(alt["ts"].values, alt["lat"].values, alt["lon"].values)]
    return alt[np.array(keep, bool)].reset_index(drop=True)


def load_coarse_candidates(dir_20hz, ym, cand):
    """AELUMA coarse clusters (CoarseLocations_*_flag6.txt) that driver2's refinement dropped or moved in time.

    Driver2 refines each cluster with a distance-time regression across triads up to 1000 km apart; the
    extrapolated origin can move by 100-300 s or fail, while the coarse cluster time is usually within
    ~60 s of the true origin (2016 Pena review). Returns Stage-B candidate rows."""
    rows = []
    for f in sorted(glob.glob(os.path.join(dir_20hz, f"{ym}??", "CoarseLocations_*_flag6.txt"))):
        try:
            d = pd.read_csv(f, sep=r"\s+")
        except Exception:
            continue
        if len(d):
            rows.append(d)
    if not rows:
        return pd.DataFrame()
    c = pd.concat(rows, ignore_index=True)
    c = c[c["nTri"] >= COARSE_MIN_NTRI].copy()
    c["ts"] = ((pd.to_datetime(c["Date"].astype(int).astype(str), format="%Y%m%d")
                + pd.to_timedelta(c["HH"], "h") + pd.to_timedelta(c["MM"], "m")
                + pd.to_timedelta(c["SS"].astype(float), "s")).dt.as_unit("ns").astype("int64") // 10**9)
    if len(cand):
        ct, cla, clo = cand["ts"].values, cand["lat"].values, cand["lon"].values
        keep = [not ((np.abs(ct - t) <= COARSE_MATCH_S) & (_gc_km(la, lo, cla, clo) <= COARSE_MATCH_KM)).any()
                for t, la, lo in zip(c["ts"].values, c["Lat"].values, c["Lon"].values)]
        c = c[np.array(keep, bool)]
    return pd.DataFrame({"ts": c["ts"].values, "lat": c["Lat"].values, "lon": c["Lon"].values,
                         "Lat": c["Lat"].values, "Lon": c["Lon"].values, "nTri": c["nTri"].values,
                         "rVal": np.nan, "vel_km_s": COARSE_VEL_PLACEHOLDER, "strong": False, "coarse": True})


def process_month(year, month, data_root, workers=12, include_ingv=False, verify_only=False, lp_only=False,
                  coarse_candidates=False, alt_origins=False):
    verify_only = verify_only or lp_only
    ym = f"{year}{month:02d}"
    t_m = time.time()
    m_res_dir = os.path.join(MONTHLY_RES_DIR, ym)
    os.makedirs(m_res_dir, exist_ok=True)
    done_flag = os.path.join(m_res_dir, ".month_verified_complete")
    ver_csv = os.path.join(m_res_dir, f"verified_catalog_{ym}.csv")
    if verify_only:
        # Re-run verification/LP/template stages on existing data + Stage-1 output; keep the old
        # outputs once as *_prev.csv for before/after comparison.
        for stem in ("stage2_hf_verified", "verified_catalog", "stage3_band1", "stage4_templates"):
            src = os.path.join(m_res_dir, f"{stem}_{ym}.csv")
            bak = os.path.join(m_res_dir, f"{stem}_{ym}_prev.csv")
            if os.path.exists(src) and not os.path.exists(bak):
                shutil.copy2(src, bak)
    elif os.path.exists(done_flag) and os.path.exists(ver_csv):
        print(f"[MONTH {ym}] Already complete ({ver_csv}); skipping.", flush=True)
        return ver_csv

    dir_20hz = os.path.join(data_root, ym, "mseed_20hz")
    dir_1hz = os.path.join(data_root, ym, "mseed_1hz")
    os.makedirs(dir_20hz, exist_ok=True)
    os.makedirs(dir_1hz, exist_ok=True)

    print(f"\n{'#'*75}\n# PROCESSING MONTH {year}-{month:02d} -> {data_root}/{ym}\n{'#'*75}", flush=True)

    # 1. Master Inventory & Multi-FDSN Download
    centers = FDSN_CENTERS + (["INGV"] if include_ingv else [])
    master_csv = os.path.join(m_res_dir, f"stations_{ym}_master.csv")
    if verify_only:
        if not os.path.exists(master_csv):
            raise FileNotFoundError(f"--verify-only needs an existing {master_csv}")
        master_df = pd.read_csv(master_csv, dtype={"hf_loc": str, "lp_loc": str})
    else:
        master_df = build_month_master_inventory(year, month, master_csv, centers)
        download_month(year, month, master_df, dir_20hz, dir_1hz)
    usgs_m4 = fetch_usgs_month(year, month, os.path.join(m_res_dir, f"usgs_{ym}_m4.csv"))

    # 2. Stage 1: Stock aeluma_python flag 6 (1-4 Hz, rmin=20 km, rtmx=1000 km)
    ndays = calendar.monthrange(year, month)[1]
    if not verify_only and len(glob.glob(os.path.join(dir_20hz, f"{ym}*", "triadsraw_*_flag6.out"))) < ndays:
        subprocess.run([
            sys.executable, "AELUMA_multiprocessing_driver1.py",
            "--project_folder", dir_20hz, "--seismicflag", "6",
            "--rmin", "20", "--rtmx", "1000", "--max_workers", str(workers),
            "--skip_confirmation", "--overwrite",
        ], cwd=REPO_ROOT, check=True)
    if not verify_only and len(glob.glob(os.path.join(dir_20hz, f"{ym}*", "SourceLocs_*_flag6.txt"))) < ndays:
        subprocess.run([
            sys.executable, "AELUMA_multiprocessing_driver2.py",
            "--project_folder", dir_20hz, "--seismicflag", "6",
            "--max_workers", str(workers), "--min-ntri", "3", "--overwrite",
        ], cwd=REPO_ROOT, check=True)

    # Aggregate raw flag 6
    raw_f6 = read_sourcelocs(sorted(glob.glob(os.path.join(dir_20hz, f"{ym}*", "SourceLocs_*_flag6.txt"))))
    raw_f6.to_csv(os.path.join(m_res_dir, f"stage1_flag6_{ym}.csv"), index=False)
    alt_f6 = pd.DataFrame()
    if alt_origins and not lp_only:
        alt_f6 = stage1_alt_origins(data_root, ym, dir_20hz, workers, raw_f6)
        alt_f6.to_csv(os.path.join(m_res_dir, f"stage1_flag6_altorigin_{ym}.csv"), index=False)
        print(f"[{ym}] Stage 1 alt origins (driver2 --origin-vref {ALT_ORIGIN_VREF}): {len(alt_f6)} detections "
              f"with an origin moved by more than {ALT_MATCH_S:.0f} s", flush=True)

    # 3. Stage B: Pre-filter + 100% Waveform SNR + P+S BP + Spatial Amplitude Decay + Conditional TauP
    sta_coords = {r["net_sta"]: (float(r["lat"]), float(r["lon"])) for _, r in master_df.iterrows()}
    sta_group = {r["net_sta"]: r["source_group"] for _, r in master_df.iterrows()}
    hf_csv = os.path.join(m_res_dir, f"stage2_hf_verified_{ym}.csv")
    if lp_only:
        # LP-only re-run: Stage B is unchanged, reuse its output
        if not os.path.exists(hf_csv):
            raise FileNotFoundError(f"--lp-only needs an existing {hf_csv}")
        try:
            df_hf = pd.read_csv(hf_csv)
        except pd.errors.EmptyDataError:
            df_hf = pd.DataFrame()
        print(f"[{ym}] Stage B skipped (--lp-only): reusing {len(df_hf)} HF events", flush=True)
    else:
        s1_all = (pd.concat([raw_f6.assign(alt_origin=False), alt_f6.assign(alt_origin=True)], ignore_index=True)
                  if len(alt_f6) else raw_f6)
        if len(s1_all):
            std_m = (s1_all["rVal"] >= 0.45) & s1_all["vel_km_s"].between(1.8, 6.5)
            strong_m = (s1_all["nTri"] >= STRONG_NTRI) & (s1_all["rVal"] >= STRONG_RVAL) & s1_all["vel_km_s"].between(*STRONG_VEL)
            cand = s1_all[std_m | strong_m].copy()
            cand["strong"] = strong_m[std_m | strong_m].values
        else:
            cand = pd.DataFrame()
        if coarse_candidates:
            cc = load_coarse_candidates(dir_20hz, ym, cand)
            cc.to_csv(os.path.join(m_res_dir, f"stage1_coarse_candidates_{ym}.csv"), index=False)
            print(f"[{ym}] Stage B: adding {len(cc)} AELUMA coarse clusters (nTri>={COARSE_MIN_NTRI}) with no "
                  f"refined candidate within {COARSE_MATCH_S:.0f} s / {COARSE_MATCH_KM:.0f} km", flush=True)
            if len(cc):
                cand = pd.concat([cand.assign(coarse=False), cc], ignore_index=True)

        hf_rows = []
        if len(cand):
            tasks = [(row.to_dict(), sta_coords, sta_group, dir_20hz) for _, row in cand.iterrows()]
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for fut in as_completed([ex.submit(verify_hf_event_worker, t) for t in tasks]):
                    r = fut.result()
                    if r is not None:
                        hf_rows.append(r)

        df_hf = pd.DataFrame(hf_rows)
        if len(df_hf):
            # Conditional TauP veto (regional SO M>=4.5 within 25 deg, or distant M>=4.8 when decay_ratio < 3.5)
            u_so = usgs_m4[(usgs_m4["lat"] <= -45.0) & (usgs_m4["mag"] >= 4.5)]
            u48 = usgs_m4[usgs_m4["mag"] >= 4.8]
            keep = []
            for _, r in df_hf.iterrows():
                t = int(r["ts"])
                veto = False
                for _, uu in u_so[(u_so["ts"] >= t - 700) & (u_so["ts"] <= t + 60)].iterrows():
                    if dist_deg(r["lat"], r["lon"], uu["lat"], uu["lon"]) <= 25.0:
                        veto = True
                        break
                if not veto and (float(r["decay_ratio"]) < 3.5 or str(r.get("path", "standard")).startswith("strong")):
                    for _, uu in u48[(u48["ts"] >= t - 1600) & (u48["ts"] <= t + 60)].iterrows():
                        dd = dist_deg(r["lat"], r["lon"], uu["lat"], uu["lon"])
                        if dd > 20.0:
                            try:
                                for a in TAUP.get_travel_times(min(max(float(uu["depth_km"]), 0.0), 650.0), dd, ["P", "Pdiff", "PKP", "PKIKP", "PP"]):
                                    if abs(t - (uu["ts"] + a.time)) <= 240.0:
                                        veto = True
                                        break
                            except Exception:
                                pass
                        if veto:
                            break
                keep.append(not veto)
            df_hf = df_hf[keep].sort_values("bp_contrast", ascending=False).reset_index(drop=True)
            # Deduplicate within +-120s & 350 km
            acc = []
            for i in range(len(df_hf)):
                ti, lai, loi = df_hf.loc[i, "ts"], df_hf.loc[i, "lat"], df_hf.loc[i, "lon"]
                if not any(abs(ti - df_hf.loc[j, "ts"]) <= 120 and dist_km(lai, loi, df_hf.loc[j, "lat"], df_hf.loc[j, "lon"]) <= 350.0 for j in acc):
                    acc.append(i)
            df_hf = df_hf.loc[acc].sort_values("ts").reset_index(drop=True)
        df_hf.to_csv(os.path.join(m_res_dir, f"stage2_hf_verified_{ym}.csv"), index=False)

    # 4. Stage C1: Microseism-immune Band 1 (0.02-0.05 Hz) scan
    lhz_cmp = {}
    for _, r in master_df.iterrows():
        if str(r.get("lp_chan", "") or "") != "" and float(r["lat"]) <= CSTACK_MAX_LAT:
            fr = lhz_completeness(dir_1hz, ym, r["net_sta"])
            if fr:
                lhz_cmp[r["net_sta"]] = fr
    def pick_sub(lmin, lmax, lomin, lomax, sp, max_n):
        cs = []
        for _, r in master_df.iterrows():
            ns = r["net_sta"]
            if is_floating(ns, year) or not (lmin <= r["lat"] <= lmax and lomin <= r["lon"] <= lomax):
                continue
            nd = sum(f >= CSTACK_MIN_COMPLETE for f in lhz_cmp.get(ns, []))
            if nd >= max(10, ndays // 2):
                cs.append((nd, ns, r["lat"], r["lon"]))
        cs.sort(reverse=True)
        ch = []
        for _, ns, la, lo in cs:
            if not any(dist_km(la, lo, sta_coords[c][0], sta_coords[c][1]) < sp for c in ch):
                ch.append(ns)
            if len(ch) >= max_n:
                break
        return ch

    subs = {
        "WestAnt_Amundsen": pick_sub(-84, -71, -135, -75, 55.0, 12),
        "VictoriaLand_TAM": pick_sub(-84, -66, 130, 180, 45.0, 10),
    }
    day_strs = [f"{year}{month:02d}{d:02d}" for d in range(1, ndays + 1)]
    b1_tasks = [(ds, sn, sl, sta_coords, dir_1hz) for sn, sl in subs.items() for ds in day_strs if len(sl) >= 5]
    b1_raw = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(scan_band1_day_worker, t) for t in b1_tasks]):
            b1_raw.extend(fut.result())

    df_b1 = pd.DataFrame(b1_raw)
    if len(df_b1):
        df_b1 = df_b1.sort_values("ts").reset_index(drop=True)
        dedup, used = [], np.zeros(len(df_b1), dtype=bool)
        for i in range(len(df_b1)):
            if used[i]:
                continue
            g = np.where((~used) & (np.abs(df_b1["ts"].values - df_b1.loc[i, "ts"]) <= 240))[0]
            used[g] = True
            dedup.append(df_b1.loc[g[np.argmax(df_b1.loc[g, "semblance"].values)]].to_dict())
        df_b1 = pd.DataFrame(dedup).sort_values("ts").reset_index(drop=True)
        u45 = usgs_m4[usgs_m4["mag"] >= 4.5]
        tags = []
        for _, r in df_b1.iterrows():
            ts = int(r["ts"])
            rlon = -105.0 if "WestAnt" in r["subarray"] else 160.0
            hit = ""
            for _, u in u45[(u45["ts"] >= ts - 5500) & (u45["ts"] <= ts + 120)].iterrows():
                dkm = dist_km(-77.0, rlon, u["lat"], u["lon"])
                if dkm / 4.6 - 180 <= (ts - u["ts"]) <= dkm / 2.8 + 240:
                    hit = f"USGS_SW M{u['mag']:.1f}"
                    break
            tags.append(hit if hit else "Antarctic_LP")
        df_b1["tag"] = tags
    df_b1.to_csv(os.path.join(m_res_dir, f"stage3_band1_{ym}.csv"), index=False)

    # 4b. Stage C1b: continental band-1 envelope stack (replaces the v1.1 Continental_Ring group)
    cs_rank = sorted(((float(np.sum(fr)), ns) for ns, fr in lhz_cmp.items() if not is_floating(ns, year)), reverse=True)
    cs_sta = []
    for _, ns in cs_rank:
        la_, lo_ = sta_coords[ns]
        if not any(_gc_km(la_, lo_, sta_coords[c][0], sta_coords[c][1]) < CSTACK_SPACING_KM for c in cs_sta):
            cs_sta.append(ns)
        if len(cs_sta) >= CSTACK_MAX_STA:
            break
    nodes = build_cstack_grid()
    cs_raw = []
    if len(cs_sta) >= CSTACK_MIN_TRIG:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(continental_stack_day_worker, (ds, cs_sta, sta_coords, dir_1hz, nodes)) for ds in day_strs]
            for fut in as_completed(futs):
                cs_raw.extend(fut.result())
    df_cs = pd.DataFrame(cs_raw)
    if len(df_cs):
        df_cs = df_cs.sort_values("ts").reset_index(drop=True)
        tags, uinfo = [], []
        for _, r in df_cs.iterrows():
            st_ = r["trig_sta"].split(";")
            edge = r["est_lat"] > CSTACK_EDGE_LAT
            tg, ue = tag_band1_teleseism(r["ts"] + r["dmin_km"] / 4.5 - 60, r["ts"] + r["dmax_km"] / 3.0 + 60,
                                         [sta_coords[x][0] for x in st_], [sta_coords[x][1] for x in st_], usgs_m4,
                                         node=(r["ts"], r["est_lat"], r["est_lon"], r["vel_km_s"]), edge=edge)
            tags.append(tg)
            uinfo.append((ue["id"], ue["time"], float(ue["ts"]), float(ue["lat"]), float(ue["lon"]), float(ue["mag"]))
                         if ue is not None else ("", "", np.nan, np.nan, np.nan, np.nan))
        df_cs["tag"] = tags
        for k, c in enumerate(("usgs_id", "usgs_time", "usgs_ts", "usgs_lat", "usgs_lon", "usgs_mag")):
            df_cs[c] = [u[k] for u in uinfo]
        # one wavetrain often yields two peaks ~10 min apart (edge node at low v, interior node at high v)
        keep, cid = [], np.full(len(df_cs), -1)
        for i in range(len(df_cs)):
            if cid[i] >= 0:
                continue
            g = np.where((cid < 0) & (df_cs["ts"].values >= df_cs.loc[i, "ts"]) & (df_cs["ts"].values - df_cs.loc[i, "ts"] <= 900))[0]
            cid[g] = i
            best = g[np.argmax(df_cs.loc[g, "stack"].values)]
            row = df_cs.loc[best].to_dict()
            gt = [j for j in g if df_cs.loc[j, "tag"]]
            row["tag"] = df_cs.loc[gt[0], "tag"] if gt else ""
            for c in ("usgs_id", "usgs_time", "usgs_ts", "usgs_lat", "usgs_lon", "usgs_mag"):
                row[c] = df_cs.loc[gt[0], c] if gt else ("" if c in ("usgs_id", "usgs_time") else np.nan)
            row["n_merged"] = len(g)
            keep.append(row)
        df_cs = pd.DataFrame(keep)
        df_cs["tag"] = df_cs["tag"].replace("", "Antarctic_LP")
        df_cs["loc_quality"] = np.where(df_cs["est_lat"] > CSTACK_EDGE_LAT, "edge",
                                        np.where(df_cs["az_gap"] > 270, "poor", "ok"))
        df_cs["in_catalog"] = ""
        # waveform moveout check on every Antarctic candidate; only located + coherent enter the catalog
        # native LHZ channels only (the decimated-BHZ traces in mseed_1hz include short-period sensors);
        lp_native = set(master_df.loc[master_df["lp_chan"].fillna("").astype(str).str.strip() != "", "net_sta"])
        mo_stas = [(ns, sta_coords[ns][0], sta_coords[ns][1]) for ns in lhz_cmp
                   if ns in lp_native and not is_floating(ns, year)]
        for c in ("mo_class", "mo_n_det", "mo_n_sta", "mo_v", "mo_r2", "mo_med_snr"):
            df_cs[c] = np.nan
        df_cs["mo_class"] = ""
        cand = df_cs.index[df_cs["tag"] == "Antarctic_LP"]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_moveout_worker, (i, df_cs.at[i, "ts"], df_cs.at[i, "est_lat"], df_cs.at[i, "est_lon"],
                                                mo_stas, dir_1hz)) for i in cand]
            for fut in as_completed(futs):
                i, mo = fut.result()
                for k, v in mo.items():
                    df_cs.at[i, k] = v
        # catalog status: located + coherent Antarctic events south of 60S; USGS events south of 60S as known
        ant_ok = ((df_cs["tag"] == "Antarctic_LP") & (df_cs["loc_quality"] == "ok") & (df_cs["mo_class"] == "coherent")
                  & (df_cs["est_lat"] <= CSTACK_MAX_LAT))
        df_cs.loc[ant_ok, "in_catalog"] = "Antarctic_LP_Stack"
        known = df_cs["tag"].str.startswith("USGS_SW_S60") & ~df_cs.duplicated("usgs_id")
        df_cs.loc[known, "in_catalog"] = "Antarctic_LP_Known"
        # regional curved-wavefront detections are folded into a stack event only when that event is cataloged
        # or explained by a USGS surface wave; CW detections under rejected stack candidates stay as they are
        if len(df_b1):
            cw_hit = np.zeros(len(df_b1), dtype=bool)
            cw_names = []
            cw_note = [""] * len(df_b1)
            cw_off = [None] * len(df_b1)
            for _, r in df_cs.iterrows():
                m = (df_b1["ts"] >= r["ts"]) & (df_b1["ts"] <= r["ts"] + r["dmax_km"] / 3.0 + 240)
                if r["in_catalog"] or r["tag"] != "Antarctic_LP":
                    cw_hit |= m.values
                else:
                    for j in np.where(m.values)[0]:
                        if r["loc_quality"] == "edge":
                            cw_off[j] = (r["est_lat"], r["est_lon"], r["dt"])
                        cw_note[j] = (f"stack {r['dt']} loc={r['loc_quality']} ({r['est_lat']}, {r['est_lon']}) "
                                      f"gap={r['az_gap']} moveout={r['mo_class']}")
                cw_names.append(";".join(sorted(set(df_b1.loc[m, "subarray"]))))
            df_b1["stack_assoc"] = cw_note
            # stack places the source at the 60S grid edge: outside the network, azimuth known, range not
            df_b1["offshore"] = [o is not None for o in cw_off]
            df_b1["off_lat"] = [o[0] if o else np.nan for o in cw_off]
            df_b1["off_lon"] = [o[1] if o else np.nan for o in cw_off]
            df_b1["off_key"] = [o[2] if o else "" for o in cw_off]
            df_cs["cw_groups"] = cw_names
            df_b1 = df_b1[~cw_hit].reset_index(drop=True)
        else:
            df_cs["cw_groups"] = ""
    df_cs.to_csv(os.path.join(m_res_dir, f"stage3_stack_{ym}.csv"), index=False)
    print(f"[{ym}] Stage C1b stack: {len(cs_sta)} stations, {len(df_cs)} events "
          f"({int((df_cs['tag'] == 'Antarctic_LP').sum()) if len(df_cs) else 0} Antarctic candidates, "
          f"{int((df_cs['in_catalog'] == 'Antarctic_LP_Stack').sum()) if len(df_cs) else 0} to catalog, "
          f"{int((df_cs['in_catalog'] == 'Antarctic_LP_Known').sum()) if len(df_cs) else 0} known USGS S60)", flush=True)

    # 5. Stage C2: Master Template Matching across the month
    tpl_pack = ensure_master_templates()
    tm_rows = []
    for tname in ["PIG_Glacial", "Thwaites_Glacial", "Balleny_Rock"]:
        waves = tpl_pack[f"{tname}_waves"]
        offs = tpl_pack[f"{tname}_offs"]
        stas = list(tpl_pack[f"{tname}_stas"])
        lat, lon, dur, aneg = tpl_pack[f"{tname}_meta"]
        min_c = 0.42 if aneg > 0.5 else 0.38
        for d_i in range(1, ndays + 1):
            day_t0 = UTCDateTime(f"{year}-{month:02d}-{d_i:02d}T00:00:00")
            dd, dt_list = [], []
            for idx_s, ns in enumerate(stas):
                net, sta = ns.split(".")
                x = load_window(dir_1hz, day_t0 + int(offs[idx_s]), 86400.0, net, sta, "LHZ", 1.0)
                if x is None:
                    continue
                dd.append(bandpass_np(x, 1.0, 0.02, 0.05, order=4))
                dt_list.append(waves[idx_s])
            if len(dd) < 3:
                continue
            matches, _, _ = array_template_correlate(
                np.vstack(dd), np.vstack(dt_list), sampling_rate=1.0,
                a_sec=150.0, b_sec=750.0, min_corr=min_c, min_gr=4.2, min_z_mad=6.2,
                min_distance_sec=180.0, allow_negative=bool(aneg > 0.5),
            )
            for m in matches:
                ev_utc = day_t0 + float(m.time_sec)
                tm_rows.append({
                    "template": tname, "dt": ev_utc.strftime("%Y-%m-%d %H:%M:%S"),
                    "ts": int(ev_utc.timestamp), "lat": lat, "lon": lon,
                    "corr": round(float(m.array_corr), 3), "gr_scale": round(float(m.gr_scaled_corr), 2),
                    "z_mad": round(float(m.z_mad), 2), "n_sta": len(dd),
                })
    df_tm = pd.DataFrame(tm_rows)
    df_tm.to_csv(os.path.join(m_res_dir, f"stage4_templates_{ym}.csv"), index=False)

    # 6. Assemble unified monthly verified catalog
    out_rows = []
    for _, r in df_hf.iterrows():
        out_rows.append({
            "month": ym, "dt": r["dt"], "ts": int(r["ts"]), "lat": r["lat"], "lon": r["lon"],
            "category": "Regional_Antarctic_HF",
            "method": ("StockFlag6Strong+BP_SNR" if str(r.get("path", "standard")).startswith("strong") else "StockFlag6+BP_SNR+SpatialDecay")
                      + ("+WideRetry" if "_retry" in str(r.get("path", "")) else "")
                      + ("+Coarse" if "_coarse" in str(r.get("path", "")) else "")
                      + ("+AltOrigin" if "_alt" in str(r.get("path", "")) else ""),
            "metric_name": "decay_ratio", "metric_val": r["decay_ratio"], "n_sta": int(r["n_sta_snr35"]),
            "notes": f"nearSNR={r['snr_near']}, farSNR={r['snr_far']}, C={r['bp_contrast']}, err={r['bp_err_km']}km",
        })
    if len(df_b1):
        b1_cat = df_b1[df_b1["tag"] == "Antarctic_LP"]
        off_groups = {}
        if "off_key" in b1_cat:
            for k, g in b1_cat[b1_cat["offshore"].fillna(False).astype(bool)].groupby("off_key"):
                off_groups[k] = (g.index[0], ";".join(sorted(set(g["subarray"]))), len(g))
        for i, r in b1_cat.iterrows():
            off = bool(r.get("offshore", False))
            if off and off_groups[r["off_key"]][0] != i:
                continue  # one offshore entry per stack event (the earliest CW detection)
            out_rows.append({
                "month": ym, "dt": r["dt"], "ts": int(r["ts"]),
                "lat": r["off_lat"] if off else r["est_lat"], "lon": r["off_lon"] if off else r["est_lon"],
                "category": "Offshore_LP_Band1" if off else "Antarctic_LP_Band1",
                "method": f"Band1_STALTA+CurvedWF({r['subarray']})" + ("+StackEdgeAzimuth" if off else ""),
                "metric_name": "semblance", "metric_val": r["semblance"], "n_sta": int(r["n_trig"]),
                "notes": f"v={r['vel_km_s']}km/s, baz={r['baz_deg']}deg, STALTA={r['med_stalta']}"
                         + (f"; {r['stack_assoc']}" if str(r.get("stack_assoc", "") or "") not in ("", "nan") else "")
                         + (f"; offshore: azimuth from stack, range unconstrained; CW loc ({r['est_lat']}, {r['est_lon']}); "
                            f"CW groups {off_groups[r['off_key']][1]} ({off_groups[r['off_key']][2]} detections)" if off else ""),
            })
    if len(df_cs):
        for _, r in df_cs[df_cs["in_catalog"] == "Antarctic_LP_Known"].iterrows():
            out_rows.append({
                "month": ym, "dt": str(r["usgs_time"])[:19].replace("T", " "), "ts": int(r["usgs_ts"]),
                "lat": r["usgs_lat"], "lon": r["usgs_lon"],
                "category": "Antarctic_LP_Known", "method": "Band1_ContinentalStack+USGS",
                "metric_name": "usgs_mag", "metric_val": r["usgs_mag"], "n_sta": int(r["n_trig"]),
                "notes": f"USGS {r['usgs_id']} M{r['usgs_mag']}; stack origin {r['dt']} at ({r['est_lat']}, {r['est_lon']}), "
                         f"n_trig={r['n_trig']}/{r['n_avail']}, cw={r.get('cw_groups', '')}",
            })
        for _, r in df_cs[df_cs["in_catalog"] == "Antarctic_LP_Stack"].iterrows():
            out_rows.append({
                "month": ym, "dt": r["dt"], "ts": int(r["ts"]), "lat": r["est_lat"], "lon": r["est_lon"],
                "category": "Antarctic_LP_Stack", "method": "Band1_ContinentalStack",
                "metric_name": "stack", "metric_val": r["stack"], "n_sta": int(r["n_trig"]),
                "notes": f"n_trig={r['n_trig']}/{r['n_avail']}, v={r['vel_km_s']}km/s, gap={r['az_gap']}deg, "
                         f"loc={r['loc_quality']}, moveout n={int(r['mo_n_det'])}/{int(r['mo_n_sta'])} "
                         f"v={r['mo_v']} R2={r['mo_r2']}, cw={r.get('cw_groups', '')}",
            })
    if len(df_tm):
        for _, r in df_tm.iterrows():
            cat = "Glacial_LP_Template" if "Glacial" in r["template"] else "Balleny_Transform_Template"
            out_rows.append({
                "month": ym, "dt": r["dt"], "ts": int(r["ts"]), "lat": r["lat"], "lon": r["lon"],
                "category": cat, "method": f"GR_Template({r['template']})",
                "metric_name": "gr_scale", "metric_val": r["gr_scale"], "n_sta": int(r["n_sta"]),
                "notes": f"CC={r['corr']}, z={r['z_mad']}",
            })
    vdf = pd.DataFrame(out_rows).sort_values("ts").reset_index(drop=True) if out_rows else pd.DataFrame()
    vdf.to_csv(ver_csv, index=False)
    write_run_manifest(m_res_dir, ym, centers, master_df, {
        "stage1_raw": int(len(raw_f6)), "stage1_alt_origin": int(len(alt_f6)), "hf": int(len(df_hf)),
        "lp": int(len(df_b1[df_b1["tag"] == "Antarctic_LP"])) if len(df_b1) else 0,
        "lp_offshore": int(df_b1.loc[(df_b1["tag"] == "Antarctic_LP") & df_b1["offshore"].fillna(False).astype(bool),
                                     "off_key"].nunique()) if len(df_b1) and "offshore" in df_b1 else 0,
        "lp_stack_candidates": int((df_cs["tag"] == "Antarctic_LP").sum()) if len(df_cs) else 0,
        "lp_stack": int((df_cs["in_catalog"] == "Antarctic_LP_Stack").sum()) if len(df_cs) else 0,
        "lp_known_usgs": int((df_cs["in_catalog"] == "Antarctic_LP_Known").sum()) if len(df_cs) else 0,
        "tm": int(len(df_tm))})
    with open(done_flag, "w") as f:
        f.write(f"hf={len(df_hf)} lp={len(df_b1[df_b1['tag']=='Antarctic_LP']) if len(df_b1) else 0} tm={len(df_tm)}\n")
    print(f"[MONTH {ym}] COMPLETE in {(time.time()-t_m)/60:.1f} min -> "
          f"HF={len(df_hf)}, LP={len(df_b1[df_b1['tag']=='Antarctic_LP']) if len(df_b1) else 0}, TM={len(df_tm)}", flush=True)
    return ver_csv


def update_cumulative_catalog(year):
    parts = []
    jan_p = os.path.join(RESULTS_DIR, f"verified_catalog_{year}01.csv")
    jan_m = os.path.join(MONTHLY_RES_DIR, f"{year}01", f"verified_catalog_{year}01.csv")
    if os.path.exists(jan_p) and not os.path.exists(jan_m):
        j = pd.read_csv(jan_p)
        if "month" not in j.columns:
            j.insert(0, "month", f"{year}01")
        parts.append(j)
    for p in sorted(glob.glob(os.path.join(MONTHLY_RES_DIR, f"{year}*", f"verified_catalog_{year}*.csv"))):
        # only the live monthly catalogs (skip *_prev / *_v12b backups) and skip empty files
        if not re.fullmatch(rf"verified_catalog_{year}\d\d\.csv", os.path.basename(p)) or os.path.getsize(p) < 5:
            continue
        d = pd.read_csv(p)
        if len(d):
            parts.append(d)
    if parts:
        comb = pd.concat(parts, ignore_index=True).sort_values("ts").reset_index(drop=True)
        outp = os.path.join(RESULTS_DIR, f"verified_catalog_{year}_cumulative.csv")
        comb.to_csv(outp, index=False)
        print(f"[CUMULATIVE {year}] Updated {outp}: {len(comb)} total verified entries across "
              f"{comb['month'].nunique()} months", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2016)
    parser.add_argument("--months", type=int, nargs="+", default=list(range(2, 13)))
    parser.add_argument("--data-root", type=str, default=DATA_ROOT_DEFAULT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--include-ingv", action="store_true")
    parser.add_argument("--verify-only", action="store_true",
                        help="reuse downloaded data + Stage-1 output; redo Stage 2-4 (keeps *_prev.csv)")
    parser.add_argument("--lp-only", action="store_true",
                        help="like --verify-only, but also reuse the Stage-B HF output (stage2_hf_verified_<ym>.csv); "
                             "redo only the LP, stack, template and catalog stages")
    parser.add_argument("--alt-origins", action="store_true",
                        help="also send Stage-1 detections re-refined with a fixed-velocity origin (driver2 "
                             "--origin-vref) to Stage B, alongside the original ones")
    parser.add_argument("--coarse-candidates", action="store_true",
                        help="also send AELUMA coarse clusters with no refined location to Stage B (narrow search)")
    args = parser.parse_args()

    os.makedirs(MONTHLY_RES_DIR, exist_ok=True)
    os.makedirs(args.data_root, exist_ok=True)
    ensure_master_templates()

    for m in args.months:
        process_month(args.year, m, args.data_root, workers=args.workers, include_ingv=args.include_ingv,
                      verify_only=args.verify_only, lp_only=args.lp_only,
                      coarse_candidates=args.coarse_candidates, alt_origins=args.alt_origins)
        update_cumulative_catalog(args.year)


if __name__ == "__main__":
    main()
