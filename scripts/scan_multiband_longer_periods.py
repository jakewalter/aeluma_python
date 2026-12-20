#!/usr/bin/env python3
"""
Single-Pass Multi-Band Longer-Period Scanner for West Antarctica (TIME 2E, 2020-2021)
leveraging ~/beam/beam/core/coherence.py (exact aligned-trace semblance) and
~/beam/beam/core/backprojection.py (pick-free source scanning).

Reads each day's 14 HHZ MiniSEED files ONCE and scans BOTH previously unscanned
longer-period bands simultaneously:
  - Band 3 (0.30-0.90 Hz / 1.1-3.3 s, 4 Hz decimated):
      Unaliased direct waveform FK beamforming on SubN (7 sta) & SubS (7 sta) +
      inter-subarray envelope lag (time_tol=45s) + SubN/SubS amplitude ratio.
      Bridges the 0.15-1.0 Hz blind gap for 150-800 km West Antarctic regional
      Lg/Rg waves (Getz, Dotson, Marie Byrd Land, Ellsworth, Abbot, PIG, Thwaites).
  - Band 1 (0.02-0.05 Hz / 20-50 s, 1 Hz decimated):
      Unaliased full 14-station coherent FFT beamforming across the entire 113.5 km
      aperture for large capsizing glacial earthquakes, ice-shelf rifting, and
      ultra-long-period tremor.

Outputs raw + USGS-vetoed/cross-matched catalogs for both bands.
"""

import argparse
import bisect
import glob
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime
from pyproj import Geod
from scipy.fft import next_fast_len
from scipy.signal import butter, sosfiltfilt, hilbert, correlate

sys.path.insert(0, '/home/jwalter/beam')
from beam.core import coherence as beam_coh

warnings.filterwarnings('ignore')

GEOD = Geod(ellps='WGS84')
SUB_N = ['BAUM', 'DRSC', 'EPJZ', 'FRST', 'JULA', 'OKGS', 'WICH']
SUB_S = ['DEEJ', 'ELZA', 'LILA', 'LOUS', 'OTIS', 'SQIG', 'TJTJ']
ALL_STAS = SUB_N + SUB_S


def load_station_coords(project_folder='/scratch2/time/day_volumes'):
    for sample_day in ['20200904', '20200805', '20210815']:
        fn = os.path.join(project_folder, sample_day, f'StationLocs_{sample_day}_flag6.txt')
        if os.path.exists(fn):
            coords = {}
            with open(fn) as f:
                f.readline()
                for line in f:
                    p = line.split()
                    if len(p) >= 3:
                        coords[p[0]] = (float(p[1]), float(p[2]))
            if len(coords) >= 14:
                return coords
    raise RuntimeError("Could not load TIME station coordinates")


def _fast_env(x):
    n = len(x)
    nfft = next_fast_len(n)
    return np.abs(hilbert(x, N=nfft)[:n])


def _fk_beamform(X, xy_km, fs, f_lo, f_hi, slow_min=0.08, slow_max=0.55):
    """
    Frequency-domain FK beamformer with fine refinement + exact aligned-trace semblance
    via ~/beam/beam/core/coherence.semblance_at.
    """
    n_sta, n_pts = X.shape
    rms = np.sqrt(np.mean(X ** 2, axis=1, keepdims=True)) + 1e-12
    Xn = X / rms
    nfft = next_fast_len(n_pts)
    F = np.fft.rfft(Xn, n=nfft, axis=1)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    fmask = (freqs >= f_lo) & (freqs <= f_hi)
    Fm = F[:, fmask]
    fm = freqs[fmask]

    # Coarse grid (4 deg x 32 slowness)
    bazs = np.arange(0.0, 360.0, 4.0)
    slows = np.linspace(slow_min, slow_max, 32)
    best_pow = -1.0
    best_baz, best_s = 0.0, 0.30

    for baz in bazs:
        rad = np.radians(baz)
        # Wave coming FROM baz: station closer to source receives earlier -> delay to align is +s*(x*sin+y*cos)
        # Matching beam.core.coherence.align_traces (exp(-2j*pi*f*tau)):
        proj = (xy_km[:, 0] * np.sin(rad) + xy_km[:, 1] * np.cos(rad))
        tau = slows[:, None] * proj[None, :]
        phase = np.exp(-2j * np.pi * tau[:, :, None] * fm[None, None, :])
        beam = np.mean(Fm[None, :, :] * phase, axis=1)
        pows = np.sum(np.abs(beam) ** 2, axis=1)
        k = int(np.argmax(pows))
        if pows[k] > best_pow:
            best_pow = float(pows[k])
            best_baz = float(baz)
            best_s = float(slows[k])

    # Fine refinement (+/- 5 deg, +/- 0.03 s/km)
    bazs_f = np.linspace(best_baz - 5.0, best_baz + 5.0, 15) % 360.0
    slows_f = np.linspace(max(slow_min * 0.8, best_s - 0.03), min(slow_max * 1.1, best_s + 0.03), 11)
    for baz in bazs_f:
        rad = np.radians(baz)
        proj = (xy_km[:, 0] * np.sin(rad) + xy_km[:, 1] * np.cos(rad))
        tau = slows_f[:, None] * proj[None, :]
        phase = np.exp(-2j * np.pi * tau[:, :, None] * fm[None, None, :])
        beam = np.mean(Fm[None, :, :] * phase, axis=1)
        pows = np.sum(np.abs(beam) ** 2, axis=1)
        k = int(np.argmax(pows))
        if pows[k] > best_pow:
            best_pow = float(pows[k])
            best_baz = float(baz)
            best_s = float(slows_f[k])

    # Exact aligned-trace semblance via ~/beam/beam/core/coherence.py!
    rad = np.radians(best_baz)
    delays = best_s * (xy_km[:, 0] * np.sin(rad) + xy_km[:, 1] * np.cos(rad))
    semb = float(beam_coh.semblance_at(Xn, delays, fs))
    return best_baz, float(1.0 / best_s), semb


def _local_xy(stas, coords):
    lat0 = float(np.mean([coords[s][0] for s in stas]))
    lon0 = float(np.mean([coords[s][1] for s in stas]))
    xy = np.zeros((len(stas), 2))
    for i, s in enumerate(stas):
        la, lo = coords[s]
        az, _, dist = GEOD.inv(lon0, lat0, lo, la)
        xy[i, 0] = (dist / 1000.0) * np.sin(np.radians(az))
        xy[i, 1] = (dist / 1000.0) * np.cos(np.radians(az))
    return xy


_W_COORDS = None


def _init_worker(project_folder):
    global _W_COORDS
    _W_COORDS = load_station_coords(project_folder)


def _sub_env_stack(traces_dict, stas, fs, smooth_s):
    arr, raw_amp = [], []
    edge = int(300 * fs)
    for s in stas:
        d = traces_dict[s]
        mad = float(np.median(np.abs(d[edge:-edge]))) * 1.4826 + 1e-12
        dn = d / mad
        arr.append(_fast_env(dn))
        raw_amp.append(_fast_env(d))
    env_med = np.median(np.vstack(arr), axis=0)
    amp_med = np.median(np.vstack(raw_amp), axis=0)
    k = max(1, int(round(smooth_s * fs)))
    env_sm = np.convolve(env_med, np.ones(k) / k, mode='same')
    bg = float(np.median(env_sm[edge:-edge])) + 1e-12
    return env_sm / bg, amp_med


def _find_paired_peaks(snrN, snrS, fs, threshN, threshS, min_sep_s, pair_tol_s=45.0, max_peaks=45):
    n_day = len(snrN)
    pad = int(150 * fs)
    scores = np.zeros(n_day, dtype=float)
    scores[pad:-pad] = np.where(snrN[pad:-pad] >= threshN, snrN[pad:-pad], 0.0)
    peaks = []
    min_sep = int(min_sep_s * fs)
    ptol = int(pair_tol_s * fs)
    while True:
        idx = int(np.argmax(scores))
        val = float(scores[idx])
        if val < threshN:
            break
        s_win = snrS[max(0, idx - ptol):min(n_day, idx + ptol)]
        s_pk = float(np.max(s_win)) if len(s_win) else 0.0
        if s_pk >= threshS:
            peaks.append((idx, val, s_pk))
        scores[max(0, idx - min_sep):min(n_day, idx + min_sep)] = 0.0
        if len(peaks) >= max_peaks:
            break
    return sorted(peaks)


def process_day(day_folder):
    """Read each station's HHZ once and scan both Band 3 (0.30-0.90 Hz) and Band 1 (0.02-0.05 Hz)."""
    dstr = os.path.basename(day_folder)
    try:
        day_start = UTCDateTime.strptime(dstr, '%Y%m%d')
    except Exception:
        return [], []
    day_end = day_start + 86400.0
    fs3 = 4.0
    n3 = int(86400 * fs3)
    fs1 = 1.0
    n1 = int(86400 * fs1)

    sos_b3 = butter(4, [0.25, 0.70], btype='bandpass', fs=fs3, output='sos')
    sos_b1 = butter(4, [0.02, 0.05], btype='bandpass', fs=fs1, output='sos')

    b3_traces = {}
    b1_traces = {}

    for sta in ALL_STAS:
        m = glob.glob(os.path.join(day_folder, f'2E.{sta}..HHZ__*.mseed'))
        if not m:
            continue
        try:
            st = read(m[0])
            st.merge(method=1, fill_value=0)
            tr = st[0]
            tr.data = tr.data.astype(np.float64)
            tr.trim(day_start, day_end, pad=True, fill_value=0.0)
            tr.detrend('demean')
            sr = float(tr.stats.sampling_rate)
            if sr < 10.0 or len(tr.data) < int(1000 * sr):
                continue

            # Decimate 200 Hz -> 4 Hz via block mean (50x reduction, flat across 0-0.9 Hz)
            blk3 = max(1, int(round(sr / fs3)))
            nb3 = min(n3, len(tr.data) // blk3)
            d4 = tr.data[:nb3 * blk3].reshape(nb3, blk3).mean(axis=1)
            if nb3 < n3:
                d4 = np.pad(d4, (0, n3 - nb3))

            d_b3 = sosfiltfilt(sos_b3, d4)
            if np.std(d_b3[2000:-2000]) > 1e-12:
                b3_traces[sta] = d_b3

            # Decimate 4 Hz -> 1 Hz via block mean for Band 1 (0.02-0.05 Hz)
            d1 = d4.reshape(n1, 4).mean(axis=1)
            d_b1 = sosfiltfilt(sos_b1, d1)
            if np.std(d_b1[500:-500]) > 1e-12:
                b1_traces[sta] = d_b1
        except Exception:
            continue

    # ================= BAND 3: 0.30-0.90 Hz (two 7-station unaliased subarrays) =================
    b3_dets = []
    n3_s = [s for s in SUB_N if s in b3_traces]
    s3_s = [s for s in SUB_S if s in b3_traces]
    if len(n3_s) >= 4 and len(s3_s) >= 4:
        snrN3, ampN3 = _sub_env_stack(b3_traces, n3_s, fs3, smooth_s=2.5)
        snrS3, ampS3 = _sub_env_stack(b3_traces, s3_s, fs3, smooth_s=2.5)
        peaks3 = _find_paired_peaks(snrN3, snrS3, fs3, threshN=4.2, threshS=2.8, min_sep_s=120.0, pair_tol_s=45.0, max_peaks=45)
        if peaks3:
            xyN = _local_xy(n3_s, _W_COORDS)
            xyS = _local_xy(s3_s, _W_COORDS)
            for idx, sn_val, ss_val in peaks3:
                # 18s FK window around SubN peak (~5-12 cycles at 0.25-0.70 Hz!)
                i0 = max(0, idx - int(7 * fs3))
                i1 = min(n3, idx + int(11 * fs3))
                if i1 - i0 < int(14 * fs3):
                    continue
                XN = np.vstack([b3_traces[s][i0:i1] for s in n3_s])
                bazN, velN, sembN = _fk_beamform(XN, xyN, fs3, 0.23, 0.72, slow_min=0.08, slow_max=0.58)
                if sembN < 0.45:
                    continue

                # Inter-subarray envelope lag (SubS - SubN) within +/- 45s
                e0 = max(0, idx - int(30 * fs3))
                e1 = min(n3, idx + int(65 * fs3))
                a = snrN3[e0:e1]; b = snrS3[e0:e1]
                an = (a - a.mean()) / (a.std() + 1e-12)
                bn = (b - b.mean()) / (b.std() + 1e-12)
                cc = correlate(bn, an, mode='full') / len(an)
                mid = len(an) - 1
                mlag = min(int(45 * fs3), mid - 1)
                sub_cc = cc[mid - mlag : mid + mlag + 1]
                kmax = int(np.argmax(sub_cc))
                dt_S = float((kmax - mlag) / fs3)
                xc_NS = float(sub_cc[kmax])

                # FK on SubS shifted by dt_S
                idxS = int(np.clip(idx + round(dt_S * fs3), int(8 * fs3), n3 - int(12 * fs3)))
                XS = np.vstack([b3_traces[s][idxS - int(7 * fs3) : idxS + int(11 * fs3)] for s in s3_s])
                bazS, velS, sembS = _fk_beamform(XS, xyS, fs3, 0.23, 0.72, slow_min=0.08, slow_max=0.58)

                aN = float(np.max(ampN3[max(0, idx - int(12 * fs3)):min(n3, idx + int(12 * fs3))]))
                aS = float(np.max(ampS3[max(0, idxS - int(15 * fs3)):min(n3, idxS + int(15 * fs3))])) + 1e-12

                t_det = day_start + idx / fs3
                b3_dets.append({
                    'date_str': dstr,
                    'datetime': t_det.datetime.isoformat(),
                    'snr_N': round(sn_val, 2),
                    'snr_S': round(ss_val, 2),
                    'baz_N': round(bazN, 1),
                    'vel_N': round(velN, 2),
                    'semb_N': round(sembN, 3),
                    'baz_S': round(bazS, 1),
                    'vel_S': round(velS, 2),
                    'semb_S': round(sembS, 3),
                    'dt_S_obs': round(dt_S, 2),
                    'xc_NS': round(xc_NS, 3),
                    'amp_ratio_N_over_S': round(aN / aS, 2),
                    'n_sta_N': len(n3_s),
                    'n_sta_S': len(s3_s),
                })

    # ================= BAND 1: 0.02-0.05 Hz (full 14-station unaliased array!) =================
    b1_dets = []
    n1_s = [s for s in SUB_N if s in b1_traces]
    s1_s = [s for s in SUB_S if s in b1_traces]
    if len(n1_s) >= 3 and len(s1_s) >= 3:
        snrN1, ampN1 = _sub_env_stack(b1_traces, n1_s, fs1, smooth_s=20.0)
        snrS1, ampS1 = _sub_env_stack(b1_traces, s1_s, fs1, smooth_s=20.0)
        peaks1 = _find_paired_peaks(snrN1, snrS1, fs1, threshN=4.5, threshS=3.5, min_sep_s=240.0, pair_tol_s=50.0, max_peaks=30)
        if peaks1:
            avail1 = n1_s + s1_s
            xy14 = _local_xy(avail1, _W_COORDS)
            for idx, sn_val, ss_val in peaks1:
                i0 = max(0, idx - 80)
                i1 = min(n1, idx + 120)
                if i1 - i0 < 120:
                    continue
                X14 = np.vstack([b1_traces[s][i0:i1] for s in avail1])
                baz14, vel14, semb14 = _fk_beamform(X14, xy14, fs1, 0.018, 0.055, slow_min=0.08, slow_max=0.52)
                if semb14 < 0.45:
                    continue
                aN = float(np.max(ampN1[max(0, idx - 35):min(n1, idx + 35)]))
                aS = float(np.max(ampS1[max(0, idx - 60):min(n1, idx + 60)])) + 1e-12
                t_det = day_start + idx / fs1
                b1_dets.append({
                    'date_str': dstr,
                    'datetime': t_det.datetime.isoformat(),
                    'snr_N': round(sn_val, 2),
                    'snr_S': round(ss_val, 2),
                    'baz_14': round(baz14, 1),
                    'vel_14': round(vel14, 2),
                    'semb_14': round(semb14, 3),
                    'amp_ratio_N_over_S': round(aN / aS, 2),
                    'n_sta': len(avail1),
                })

    return b3_dets, b1_dets


def tag_external_catalogs(df, usgs_cache, pham_csv, flag6_csv, lp2_csv, is_ulp=False):
    """Veto USGS R1+Body+R2/M6.2+ coda and tag overlap with Pham, Flag 6, and Band 2 LP."""
    df = df.copy()
    if len(df) == 0:
        return df
    det_ts = pd.to_datetime(df['datetime'], format='mixed')

    # 1) USGS veto
    with open(usgs_cache) as f:
        uevs = json.load(f)
    parsed_u = []
    for ev in uevs:
        t = ev.get('time')
        if isinstance(t, str):
            try:
                dt = datetime.fromisoformat(t)
            except Exception:
                continue
            _, _, dm = GEOD.inv(-101.9, -76.93, ev['lon'], ev['lat'])
            parsed_u.append((dt, abs(dm) / 1000.0, ev))
    parsed_u.sort(key=lambda x: x[0])
    u_times = [x[0] for x in parsed_u]

    df['usgs_match'] = False
    df['usgs_mag'] = np.nan
    df['usgs_place'] = ''
    df['usgs_wave'] = ''
    for idx, t_d in enumerate(det_ts):
        td = t_d.to_pydatetime()
        back_s = 18000 if is_ulp else 14400
        ilo = bisect.bisect_left(u_times, td - timedelta(seconds=back_s))
        ihi = bisect.bisect_right(u_times, td + timedelta(seconds=120))
        for ut, dkm, ev in parsed_u[ilo:ihi]:
            dt_s = (td - ut).total_seconds()
            mag = float(ev.get('mag') or 0.0)
            # Body waves (P, PP, PKP, S)
            if mag >= 5.0 and (dkm / 13.5 - 120 <= dt_s <= dkm / 4.6 + 180):
                df.at[idx, 'usgs_match'] = True; df.at[idx, 'usgs_mag'] = mag
                df.at[idx, 'usgs_place'] = ev.get('place', ''); df.at[idx, 'usgs_wave'] = 'Body'
                break
            # Surface waves R1
            if (dkm / 4.4 - 300 <= dt_s <= dkm / 2.4 + 300) and dt_s <= 9000:
                df.at[idx, 'usgs_match'] = True; df.at[idx, 'usgs_mag'] = mag
                df.at[idx, 'usgs_place'] = ev.get('place', ''); df.at[idx, 'usgs_wave'] = 'R1'
                break
            # Major-arc R2/R3 coda for M>=6.0 (or M>=7.0 global ringing)
            if mag >= 6.0:
                d_r2 = 40075.0 - dkm
                if (d_r2 / 4.5 - 400 <= dt_s <= d_r2 / 2.5 + 600) or (mag >= 7.0 and 0 <= dt_s <= back_s):
                    df.at[idx, 'usgs_match'] = True; df.at[idx, 'usgs_mag'] = mag
                    df.at[idx, 'usgs_place'] = ev.get('place', ''); df.at[idx, 'usgs_wave'] = 'R2/Coda'
                    break

    d_ts = det_ts.astype('int64').to_numpy() / 1e9

    # 2) Pham (2025)
    pham = pd.read_csv(pham_csv)
    p_ts = pd.to_datetime(pham['relocated_time'], utc=True).dt.tz_localize(None).astype('int64').to_numpy() / 1e9
    df['pham_match'] = False; df['pham_evcode'] = ''; df['pham_cluster'] = ''
    for idx, t in enumerate(d_ts):
        diffs = np.abs((p_ts + 55.0) - t)
        k = int(np.argmin(diffs))
        if diffs[k] <= 180.0:
            df.at[idx, 'pham_match'] = True
            df.at[idx, 'pham_evcode'] = str(pham.iloc[k]['evcode'])
            df.at[idx, 'pham_cluster'] = str(pham.iloc[k]['location_cluster'])

    # 3) Flag 6 (Band 4: 1-4 Hz)
    f6 = pd.read_csv(flag6_csv)
    f6_dt = pd.to_datetime(f6['datetime'])
    f6_arr = f6_dt + pd.to_timedelta(np.where((f6['Vslow'] > 0) & (f6['Vslow'] < 1.5), f6['minR_km'] * f6['Vslow'], 0.0), unit='s')
    f_ts = f6_arr.astype('int64').to_numpy() / 1e9
    df['flag6_match'] = False
    for idx, t in enumerate(d_ts):
        if np.min(np.abs(f_ts - t)) <= 150.0:
            df.at[idx, 'flag6_match'] = True

    # 4) Band 2 LP (0.04-0.15 Hz)
    if lp2_csv and os.path.exists(lp2_csv):
        lp2 = pd.read_csv(lp2_csv)
        lp2_c = lp2[lp2['is_glacial_eq_candidate'] == True]
        l_ts = pd.to_datetime(lp2_c['datetime'], format='mixed').astype('int64').to_numpy() / 1e9
        df['band2_match'] = False
        if len(l_ts):
            for idx, t in enumerate(d_ts):
                if np.min(np.abs(l_ts - t)) <= 180.0:
                    df.at[idx, 'band2_match'] = True
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', default='/scratch2/time/day_volumes')
    parser.add_argument('--usgs_cache', default='/scratch2/time/day_volumes/usgs_cache_2020_2021_m5_southm4.json')
    parser.add_argument('--pham_csv', default='/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/pham2025/TableS1.csv')
    parser.add_argument('--flag6_csv', default='/scratch2/time/day_volumes/flag6_master_catalog_2020_2021.csv')
    parser.add_argument('--lp2_csv', default='/scratch2/time/day_volumes/longperiod_glacial_eq_scan_2020_2021.csv')
    parser.add_argument('--out_band3', default='/scratch2/time/day_volumes/band3_03_09hz_scan_2020_2021.csv')
    parser.add_argument('--out_band1', default='/scratch2/time/day_volumes/band1_002_005hz_scan_2020_2021.csv')
    parser.add_argument('--workers', type=int, default=18)
    args = parser.parse_args()

    day_folders = sorted([d for d in glob.glob(os.path.join(args.project_folder, '20*')) if os.path.isdir(d)])
    print(f"Single-pass scan of {len(day_folders)} days for Band 3 (0.30-0.90 Hz) & Band 1 (0.02-0.05 Hz) ({args.workers} workers)...")

    all_b3, all_b1 = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.project_folder,)) as ex:
        for d3, d1 in ex.map(process_day, day_folders):
            if d3:
                all_b3.extend(d3)
            if d1:
                all_b1.extend(d1)

    df3 = pd.DataFrame(all_b3)
    df1 = pd.DataFrame(all_b1)
    print(f"Raw detections -> Band 3 (0.30-0.90 Hz): {len(df3):,} | Band 1 (0.02-0.05 Hz): {len(df1):,}")

    # Save raw backups immediately
    df3.to_csv(args.out_band3.replace('.csv', '_raw.csv'), index=False)
    df1.to_csv(args.out_band1.replace('.csv', '_raw.csv'), index=False)

    # Tag & filter Band 3
    if len(df3):
        df3 = tag_external_catalogs(df3, args.usgs_cache, args.pham_csv, args.flag6_csv, args.lp2_csv, is_ulp=False)
        # Regional Band 3 candidate: non-USGS, regional speed 1.7-5.5 km/s on SubN, high semblance >=0.50, good inter-subarray xc >=0.35
        df3['is_regional_candidate'] = (
            (~df3['usgs_match']) &
            (df3['vel_N'].between(1.7, 5.5)) &
            (df3['semb_N'] >= 0.50) &
            (df3['semb_S'] >= 0.38) &
            (df3['xc_NS'] >= 0.35)
        )
        df3.to_csv(args.out_band3, index=False)
        c3 = df3[df3['is_regional_candidate']]
        print(f"\n=== BAND 3 (0.30-0.90 Hz) SUMMARY ===")
        print(f"  Total raw: {len(df3):,} | USGS vetoed: {df3['usgs_match'].sum():,} | Pham recovered: {df3['pham_match'].sum()}")
        print(f"  Regional Candidates: {len(c3):,} (2020: {c3['date_str'].astype(str).str.startswith('2020').sum()}, 2021: {c3['date_str'].astype(str).str.startswith('2021').sum()})")
        print(f"    - Also in Flag 6 (1-4 Hz):     {c3['flag6_match'].sum():,}")
        print(f"    - Also in Band 2 (0.04-0.15):  {c3['band2_match'].sum():,}")
        print(f"    - NEW Band-3-only events:      {(~c3['flag6_match'] & ~c3['band2_match'] & ~c3['pham_match']).sum():,}")

    # Tag & filter Band 1
    if len(df1):
        df1 = tag_external_catalogs(df1, args.usgs_cache, args.pham_csv, args.flag6_csv, args.lp2_csv, is_ulp=True)
        df1['is_regional_candidate'] = (
            (~df1['usgs_match']) &
            (df1['vel_14'].between(2.0, 4.0)) &
            (df1['semb_14'] >= 0.55) &
            (df1['amp_ratio_N_over_S'] >= 1.10)
        )
        df1.to_csv(args.out_band1, index=False)
        c1 = df1[df1['is_regional_candidate']]
        print(f"\n=== BAND 1 (0.02-0.05 Hz) ULTRA-LONG-PERIOD SUMMARY ===")
        print(f"  Total raw: {len(df1):,} | USGS vetoed: {df1['usgs_match'].sum():,} | Pham recovered: {df1['pham_match'].sum()}")
        print(f"  Regional ULP Candidates: {len(c1):,} (2020: {c1['date_str'].astype(str).str.startswith('2020').sum()}, 2021: {c1['date_str'].astype(str).str.startswith('2021').sum()})")
        print(f"    - Also in Band 2 (0.04-0.15):  {c1['band2_match'].sum():,}")
        print(f"    - NEW ULP-only events:         {(~c1['flag6_match'] & ~c1['band2_match'] & ~c1['pham_match']).sum():,}")


if __name__ == '__main__':
    main()
