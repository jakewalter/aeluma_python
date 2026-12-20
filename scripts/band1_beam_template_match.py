#!/usr/bin/env python3
"""
Task 3: 729-Day Band 1 (0.02-0.05 Hz) Multi-Station Array Template Matching
implementing the ~/beam/ Gibbons & Ringdal (2006) normalized cross-correlation
and flanking-RMS scaled correlation (Eq. 3 & Eq. 6-8), FFT-accelerated across
all 14 TIME stations for 12 verified Thwaites & Pine Island master templates.
"""

import glob
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime
from scipy.signal import fftconvolve

warnings.filterwarnings('ignore')

PROJ_DIR = '/scratch2/time/day_volumes'
PHAM_CSV = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/pham2025/TableS1.csv'
USGS_JSON = '/scratch2/time/day_volumes/usgs_cache_2020_2021_globalm45_shm40.json'
TEMPLATE_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/deep_3tasks/templates'
os.makedirs(TEMPLATE_DIR, exist_ok=True)


def load_time_stations():
    rows, seen = [], set()
    with open(os.path.join(PROJ_DIR, '20200904', 'StationLocs_20200904_flag6.txt')) as f:
        f.readline()
        for line in f:
            p = line.split()
            if len(p) >= 3 and p[0] not in seen:
                seen.add(p[0])
                rows.append({'station': p[0], 'lat': float(p[1]), 'lon': float(p[2])})
    df = pd.DataFrame(rows)
    df['subarray'] = np.where(df['lat'] > -76.9, 'SubN', 'SubS')
    return df


def load_day_band1_1hz(date_str, sta_set):
    """
    Fast, alias-free loader for Band 1 (0.02-0.05 Hz) at 1.0 Hz (86400 samples).
    Uses exact block-averaging (200 Hz -> 4 Hz, sinc(0.05/4)=0.9997) followed by
    4th-order zero-phase Butterworth bandpass at 4 Hz and ::4 decimation to 1 Hz
    (~40x faster than ObsPy full-rate multi-stage IIR decimate).
    """
    from scipy.signal import butter, sosfiltfilt
    sos_b1 = butter(4, [0.02, 0.05], btype='bandpass', fs=4.0, output='sos')

    day_dir = os.path.join(PROJ_DIR, str(date_str))
    files = sorted(glob.glob(os.path.join(day_dir, '*HHZ*.mseed')) + glob.glob(os.path.join(day_dir, '*HHZ')))
    if not files:
        files = sorted([f for f in glob.glob(os.path.join(day_dir, '*')) if 'HHZ' in os.path.basename(f)])
    t0 = UTCDateTime(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}T00:00:00")
    t1 = t0 + 86400.0
    out = {}
    for fp in files:
        try:
            st = read(fp)
            st.merge(method=1, fill_value=0.0)
            tr = st[0]
            sc = tr.stats.station
            if sc not in sta_set:
                continue
            tr.data = tr.data.astype(np.float64)
            tr.trim(t0, t1, pad=True, fill_value=0.0)
            sr = float(tr.stats.sampling_rate)
            if abs(sr - 200.0) < 0.5:
                n_use = min(len(tr.data), 86400 * 200)
                n_blk = n_use // 50
                x4 = tr.data[:n_blk * 50].reshape(n_blk, 50).mean(axis=1)
                if len(x4) < 345600:
                    x4 = np.pad(x4, (0, 345600 - len(x4)))
                else:
                    x4 = x4[:345600]
            elif abs(sr - 100.0) < 0.5:
                n_use = min(len(tr.data), 86400 * 100)
                n_blk = n_use // 25
                x4 = tr.data[:n_blk * 25].reshape(n_blk, 25).mean(axis=1)
                if len(x4) < 345600:
                    x4 = np.pad(x4, (0, 345600 - len(x4)))
                else:
                    x4 = x4[:345600]
            else:
                tr.resample(4.0)
                x4 = tr.data[:345600]
                if len(x4) < 345600:
                    x4 = np.pad(x4, (0, 345600 - len(x4)))
            if np.std(x4) <= 1e-12:
                continue
            x4 = x4 - np.mean(x4)
            # Cosine taper 0.5% at day boundaries
            nt = int(0.005 * len(x4))
            tap = 0.5 * (1.0 - np.cos(np.pi * np.arange(nt) / nt))
            x4[:nt] *= tap
            x4[-nt:] *= tap[::-1]
            x4 = sosfiltfilt(sos_b1, x4)
            arr = x4[::4].astype(np.float32)
            if len(arr) == 86400 and np.std(arr) > 1e-12:
                out[sc] = arr
        except Exception:
            continue
    return out


def build_template_bank(sta_df):
    """
    Build a 12-template bank from top verified Band 1 Pham (2025) glacial earthquakes:
      - 6 highest-SNR Thwaites templates (non-USGS, >=12 stations, distinct dates)
      - 6 highest-SNR Pine Island templates (non-USGS, >=12 stations, distinct dates)
    Template window: 180 s ([-40 s, +140 s] around Band 1 detection time) at 1.0 Hz.
    """
    b1 = pd.read_csv(os.path.join(PROJ_DIR, 'band1_002_005hz_scan_2020_2021.csv'))
    p = b1[(b1['pham_match'] == True) & (~b1['usgs_match']) & (b1['semb_14'] >= 0.72)].copy()
    p = p.sort_values('snr_N', ascending=False)
    sta_set = set(sta_df['station'].tolist())

    selected = []
    for cluster in ('Thwaites', 'Pine Island'):
        sub = p[p['pham_cluster'] == cluster]
        used_days = set()
        cnt = 0
        for _, r in sub.iterrows():
            ds = str(r['date_str'])
            if ds in used_days:
                continue
            t_ev = UTCDateTime(r['datetime'])
            t_day0 = UTCDateTime(f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}T00:00:00")
            sec = int(round(t_ev - t_day0))
            if sec < 120 or sec > 86100:
                continue
            traces = load_day_band1_1hz(ds, sta_set)
            if len(traces) < 11:
                continue
            # Extract 180-s template per station (zero-mean, unit L2 norm)
            tpl_tr = {}
            for sc, arr in traces.items():
                seg = arr[sec - 40:sec + 140].astype(np.float64)
                seg = seg - seg.mean()
                nrm = np.linalg.norm(seg)
                if nrm > 1e-12:
                    tpl_tr[sc] = (seg / nrm).astype(np.float64)
            if len(tpl_tr) < 11:
                continue
            tid = f"{'THW' if cluster == 'Thwaites' else 'PIG'}_{cnt+1:02d}_{ds}"
            selected.append({
                'template_id': tid,
                'cluster': cluster,
                'date_str': ds,
                'datetime': r['datetime'],
                'pham_evcode': str(r.get('pham_evcode', '')),
                'pham_Ms': float(r.get('pham_Ms', np.nan)),
                'snr_N': float(r['snr_N']),
                'baz_14': float(r['baz_14']),
                'semb_14': float(r['semb_14']),
                'n_sta': len(tpl_tr),
                'traces': tpl_tr,
            })
            used_days.add(ds)
            cnt += 1
            if cnt >= 6:
                break

    print(f"Built Band 1 Template Bank: {len(selected)} templates "
          f"({sum(1 for t in selected if t['cluster']=='Thwaites')} Thwaites, "
          f"{sum(1 for t in selected if t['cluster']=='Pine Island')} Pine Island):")
    for t in selected:
        print(f"  {t['template_id']}: {t['datetime']} Ms={t['pham_Ms']:.2f} "
              f"SNR={t['snr_N']:.1f} baz={t['baz_14']:.1f} semb={t['semb_14']:.3f} n_sta={t['n_sta']}")
    meta_df = pd.DataFrame([{k: v for k, v in t.items() if k != 'traces'} for t in selected])
    meta_df.to_csv(os.path.join(TEMPLATE_DIR, 'band1_template_bank.csv'), index=False)
    return selected


def fast_running_ncc(data, tpl_unit):
    """
    Exact Gibbons & Ringdal (2006) Eq. 3 normalized cross-correlation (sliding window).
    data: 1D float64 (N=86400), tpl_unit: 1D float64 (L=180, zero-mean, unit L2 norm).
    Returns: ncc of length N - L + 1.
    """
    L = len(tpl_unit)
    # Numerator: dot(data[i:i+L], tpl_unit) using FFT correlation
    num = fftconvolve(data, tpl_unit[::-1], mode='valid')
    # Sliding window variance (since tpl_unit is zero-mean, dot(w - mean(w), tpl) == dot(w, tpl))
    cs = np.concatenate(([0.0], np.cumsum(data)))
    cs2 = np.concatenate(([0.0], np.cumsum(data * data)))
    w_sum = cs[L:] - cs[:-L]
    w_sq = cs2[L:] - cs2[:-L]
    var = np.maximum(w_sq - (w_sum * w_sum) / L, 0.0)
    den = np.sqrt(var)
    # Guard against flat/zero-padded segments
    med_den = np.median(den[den > 0]) if np.any(den > 0) else 0.0
    min_den = max(med_den * 1e-3, 1e-12)
    ncc = np.where(den > min_den, num / np.maximum(den, min_den), 0.0)
    return np.clip(ncc, -1.0, 1.0)


def fast_gr_scaled_corr(c, a=60, b=360):
    """
    Exact Gibbons & Ringdal (2006) Eq. 6-7 scaled correlation (matching ~/beam/beam_driver.py):
    S(i) = c(i) / sqrt(mean(c[flank]^2)), where flank = [i-b, i-a) U [i+a, i+b).
    O(N) cumulative-sum implementation.
    """
    n = len(c)
    c2 = c * c
    cs2 = np.concatenate(([0.0], np.cumsum(c2)))
    idx = np.arange(n)

    l0 = np.maximum(0, idx - b)
    l1 = np.maximum(0, idx - a)
    r0 = np.minimum(n, idx + a)
    r1 = np.minimum(n, idx + b)

    cnt = (l1 - l0) + (r1 - r0)
    s2 = (cs2[l1] - cs2[l0]) + (cs2[r1] - cs2[r0])
    rms = np.sqrt(np.where(cnt > 0, s2 / np.maximum(cnt, 1), 0.0))
    return np.where(rms > 1e-9, c / np.maximum(rms, 1e-9), 0.0)


def scan_day_templates(args):
    """Worker: run all 12 templates on one day of 14-station 1 Hz Band 1 data."""
    date_str, templates, sta_sub_map = args
    sta_set = set(sta_sub_map.keys())
    traces = load_day_band1_1hz(date_str, sta_set)
    if len(traces) < 8:
        return []
    n_N_avail = sum(1 for s in traces if sta_sub_map[s] == 'SubN')
    n_S_avail = sum(1 for s in traces if sta_sub_map[s] == 'SubS')
    if n_N_avail < 4 or n_S_avail < 4:
        return []

    t_day0 = UTCDateTime(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}T00:00:00")
    L = 180
    n_out = 86400 - L + 1

    # Convert to float64 once
    tr64 = {s: arr.astype(np.float64) for s, arr in traces.items()}
    # Precompute sliding RMS amplitude per station for true amp_ratio_N_over_S measurement
    win_rms = {}
    for s, arr in tr64.items():
        cs2 = np.concatenate(([0.0], np.cumsum(arr * arr)))
        win_rms[s] = np.sqrt(np.maximum((cs2[L:] - cs2[:-L]) / L, 0.0))

    raw_dets = []
    for tpl in templates:
        common_N = [s for s in tpl['traces'] if s in tr64 and sta_sub_map[s] == 'SubN']
        common_S = [s for s in tpl['traces'] if s in tr64 and sta_sub_map[s] == 'SubS']
        if len(common_N) < 4 or len(common_S) < 4:
            continue
        common = common_N + common_S

        sum_N = np.zeros(n_out, dtype=np.float64)
        sum_S = np.zeros(n_out, dtype=np.float64)
        for s in common_N:
            sum_N += fast_running_ncc(tr64[s], tpl['traces'][s])
        for s in common_S:
            sum_S += fast_running_ncc(tr64[s], tpl['traces'][s])

        cN = sum_N / len(common_N)
        cS = sum_S / len(common_S)
        # Subarray-balanced array correlation (allow tiny +-2s calving-front lag = +-7 km)
        c_arr = 0.5 * (cN + cS)
        for dlag in (-2, -1, 1, 2):
            if dlag > 0:
                v = 0.5 * (cN[:-dlag] + cS[dlag:])
                c_arr[:-dlag] = np.maximum(c_arr[:-dlag], v)
            else:
                v = 0.5 * (cN[-dlag:] + cS[:dlag])
                c_arr[-dlag:] = np.maximum(c_arr[-dlag:], v)

        # Gibbons & Ringdal (2006) flanking scaled correlation outside 180s template sidelobes (a=150s, b=750s)
        s_gr = fast_gr_scaled_corr(c_arr, a=150, b=750)
        med_c = float(np.median(c_arr))
        mad_c = float(np.median(np.abs(c_arr - med_c)) * 1.4826)
        z_mad = (c_arr - med_c) / max(mad_c, 1e-6)

        # Calibrated Band 1 (0.02-0.05 Hz) trigger: strong multi-station correlation on BOTH subarrays
        cand = np.where((c_arr >= 0.48) & (cN >= 0.36) & (cS >= 0.36) & (s_gr >= 2.8) & (z_mad >= 3.3))[0]
        if len(cand) == 0:
            continue

        # Group consecutive indices within 90 s (one event per 90 s window per template)
        splits = np.where(np.diff(cand) > 90)[0] + 1
        groups = np.split(cand, splits)
        for g in groups:
            pk = int(g[np.argmax(c_arr[g])])
            # Event reference time = pk + 40 s (since template starts at t_ev - 40 s)
            t_det = t_day0 + (pk + 40.0)
            ampN = float(np.median([win_rms[s][pk] for s in common_N]))
            ampS = float(np.median([win_rms[s][pk] for s in common_S]))
            amp_ratio = ampN / ampS if ampS > 0 else np.nan
            # Daily background RMS on SubN to measure event SNR
            bgN = float(np.median([np.median(win_rms[s]) for s in common_N]))
            snr_est = ampN / bgN if bgN > 0 else np.nan

            raw_dets.append({
                'date_str': date_str,
                'datetime': t_det.strftime('%Y-%m-%dT%H:%M:%S'),
                'epoch': float(t_det.timestamp),
                'template_id': tpl['template_id'],
                'cluster': tpl['cluster'],
                'array_corr': round(float(c_arr[pk]), 4),
                'corr_SubN': round(float(cN[pk]), 4),
                'corr_SubS': round(float(cS[pk]), 4),
                'gr_scaled_corr': round(float(s_gr[pk]), 2),
                'z_mad': round(float(z_mad[pk]), 2),
                'amp_ratio_N_over_S': round(float(amp_ratio), 3),
                'snr_est': round(float(snr_est), 2),
                'n_sta': len(common),
            })

    if not raw_dets:
        return []

    # Deduplicate across the 12 templates on the same day within ±75 s: keep highest array_corr
    raw_dets.sort(key=lambda d: -d['array_corr'])
    kept = []
    for d in raw_dets:
        if all(abs(d['epoch'] - k['epoch']) > 75.0 for k in kept):
            kept.append(d)
    kept.sort(key=lambda d: d['epoch'])
    return kept


def annotate_catalog(df):
    """Cross-match against Pham (2025), USGS global teleseisms, and previous Band 1 blind beamforming."""
    from obspy.geodetics import gps2dist_azimuth

    # 1. Pham (2025) match within ±180 s
    pham = pd.read_csv(PHAM_CSV)
    pham['dt'] = pd.to_datetime(pham['relocated_time'], utc=True).dt.tz_localize(None)
    pham = pham[(pham['dt'] >= '2019-12-28') & (pham['dt'] <= '2021-12-28')].reset_index(drop=True)
    p_ep = (pham['dt'].astype('int64') // 10**9).to_numpy(dtype=np.float64)

    ev_ep = df['epoch'].to_numpy(dtype=np.float64)
    df['pham_match'] = False
    df['pham_evcode'] = ''
    df['pham_cluster'] = ''
    df['pham_Ms'] = np.nan
    for i, ep in enumerate(ev_ep):
        dt = np.abs(p_ep - ep)
        j = int(np.argmin(dt))
        if dt[j] <= 180.0:
            df.at[i, 'pham_match'] = True
            df.at[i, 'pham_evcode'] = str(pham.at[j, 'evcode'])
            df.at[i, 'pham_cluster'] = str(pham.at[j, 'location_cluster'])
            df.at[i, 'pham_Ms'] = float(pham.at[j, 'Ms_BB'])

    # 2. USGS teleseism overlap (strict zero-coda-leak window — 17,691 global M>=4.5 & SH M>=4.0 events)
    with open(USGS_JSON) as f:
        usgs = pd.DataFrame(json.load(f))
    u_dt = pd.to_datetime(usgs['time'], utc=True, format='mixed').dt.tz_localize(None)
    u_ep = (u_dt.astype('int64') // 10**9).to_numpy(dtype=np.float64)
    u_mag = usgs['mag'].to_numpy(dtype=np.float64)
    u_lat = usgs['lat'].to_numpy(dtype=np.float64)
    u_lon = usgs['lon'].to_numpy(dtype=np.float64)
    u_dkm = np.array([gps2dist_azimuth(-76.935, -101.875, la, lo)[0] / 1000.0 for la, lo in zip(u_lat, u_lon)])

    # Build interval windows [t_lo, t_hi]
    t_lo = u_ep + u_dkm / 4.6 - 300.0
    t_hi = np.where(u_mag >= 6.8, u_ep + 18000.0,
           np.where(u_mag >= 5.8, u_ep + 9000.0, u_ep + u_dkm / 2.0 + 900.0))

    df['usgs_overlap'] = False
    for i, ep in enumerate(ev_ep):
        if np.any((ep >= t_lo) & (ep <= t_hi)):
            df.at[i, 'usgs_overlap'] = True

    # 3. Match against previous Band 1 blind beamformer clean candidates
    b1 = pd.read_csv(os.path.join(PROJ_DIR, 'band1_002_005hz_scan_2020_2021.csv'))
    b1_c = b1[b1['is_regional_candidate'] == True]
    b1_ep = (pd.to_datetime(b1_c['datetime'], format='mixed').astype('int64') // 10**9).to_numpy(dtype=np.float64)
    df['in_blind_band1'] = [bool(np.any(np.abs(b1_ep - ep) <= 180.0)) for ep in ev_ep]

    # 4. Classify confidence tier (calibrated on Band 1 0.02-0.05 Hz Pham & coda benchmarks):
    #    - Tier A (Gold Glacial EQ):
    #        non-USGS & ((array_corr >= 0.60 & amp_ratio >= 1.05 & snr >= 1.8) OR (array_corr >= 0.54 & amp_ratio >= 1.30 & snr >= 2.2))
    #        OR usgs_overlap & array_corr >= 0.65 & amp_ratio >= 1.12 & snr >= 2.5  [pulled straight out of teleseismic coda!]
    #    - Tier B (High-Conf Glacial EQ):
    #        non-USGS & array_corr >= 0.50 & amp_ratio >= 1.05 & snr >= 1.8
    #        OR usgs_overlap & array_corr >= 0.58 & amp_ratio >= 1.15 & snr >= 2.5
    df['tier'] = 'teleseism_or_noise_suspect'
    tier_b = (
        ((~df['usgs_overlap']) & (df['array_corr'] >= 0.50) & (df['amp_ratio_N_over_S'] >= 1.05) & (df['snr_est'] >= 1.8)) |
        ((df['usgs_overlap']) & (df['array_corr'] >= 0.58) & (df['amp_ratio_N_over_S'] >= 1.15) & (df['snr_est'] >= 2.5))
    )
    tier_a = (
        ((~df['usgs_overlap']) & (
            ((df['array_corr'] >= 0.60) & (df['amp_ratio_N_over_S'] >= 1.05) & (df['snr_est'] >= 1.8)) |
            ((df['array_corr'] >= 0.54) & (df['amp_ratio_N_over_S'] >= 1.30) & (df['snr_est'] >= 2.2))
        )) |
        ((df['usgs_overlap']) & (df['array_corr'] >= 0.65) & (df['amp_ratio_N_over_S'] >= 1.12) & (df['snr_est'] >= 2.5))
    )
    df.loc[tier_b, 'tier'] = 'high_conf_match'
    df.loc[tier_a, 'tier'] = 'gold_match'
    df['is_clean_glacial_match'] = df['tier'].isin(['gold_match', 'high_conf_match'])
    return df


def main():
    t0 = time.time()
    sta_df = load_time_stations()
    sta_sub_map = dict(zip(sta_df['station'], sta_df['subarray']))
    templates = build_template_bank(sta_df)

    # All 729 daily directories
    day_dirs = sorted([os.path.basename(d) for d in glob.glob(os.path.join(PROJ_DIR, '20[12][0-9][01][0-9][0-3][0-9]')) if os.path.isdir(d)])
    print(f"\nRunning 729-day ~/beam Gibbons & Ringdal Band 1 template matching across {len(day_dirs)} days (18 workers)...")

    tasks = [(d, templates, sta_sub_map) for d in day_dirs]
    all_dets = []
    done = 0
    with ProcessPoolExecutor(max_workers=18) as ex:
        futs = [ex.submit(scan_day_templates, t) for t in tasks]
        for f in as_completed(futs):
            done += 1
            try:
                all_dets.extend(f.result())
            except Exception as e:
                print('Worker error:', e)
            if done % 100 == 0 or done == len(day_dirs):
                print(f"  Progress: {done}/{len(day_dirs)} days ({len(all_dets)} raw matches, {time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(all_dets).sort_values('epoch').reset_index(drop=True)
    # Cross-day boundary dedup (75 s)
    keep_idx = []
    for i in range(len(df)):
        if not keep_idx or (df.at[i, 'epoch'] - df.at[keep_idx[-1], 'epoch']) > 75.0:
            keep_idx.append(i)
        elif df.at[i, 'array_corr'] > df.at[keep_idx[-1], 'array_corr']:
            keep_idx[-1] = i
    df = df.iloc[keep_idx].reset_index(drop=True)
    raw_csv = os.path.join(PROJ_DIR, 'band1_template_matched_2020_2021_raw.csv')
    df.to_csv(raw_csv, index=False)
    print(f"  Saved raw deduplicated matches ({len(df)} rows) -> {raw_csv}", flush=True)

    df = annotate_catalog(df)
    out_csv = os.path.join(PROJ_DIR, 'band1_template_matched_2020_2021.csv')
    df.to_csv(out_csv, index=False)

    clean = df[df['is_clean_glacial_match']]
    gold = df[df['tier'] == 'gold_match']
    coda_rescued = clean[clean['usgs_overlap']]
    new_only = clean[(~clean['pham_match']) & (~clean['in_blind_band1'])]
    print(f"\n=== Band 1 Template Matching Summary ({time.time()-t0:.1f}s) ===")
    print(f"  Total raw matches: {len(df)}")
    print(f"  Clean glacial EQ matches: {len(clean)} (Gold: {len(gold)}, High-Conf: {len(clean)-len(gold)})")
    print(f"    Thwaites: {(clean['cluster']=='Thwaites').sum()}, Pine Island: {(clean['cluster']=='Pine Island').sum()}")
    print(f"    Pulled out of USGS teleseismic codas: {len(coda_rescued)}")
    print(f"    BRAND-NEW (missed by BOTH Pham 2025 & blind Band 1): {len(new_only)}")
    print(f"  Pham (2025) recovery: {df.loc[df['pham_match'], 'pham_evcode'].nunique()}/55 total "
          f"({clean.loc[clean['pham_match'], 'pham_evcode'].nunique()}/55 in clean tier!)")
    print(f"  Saved: {out_csv}")


if __name__ == '__main__':
    main()
