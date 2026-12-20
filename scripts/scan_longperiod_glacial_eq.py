#!/usr/bin/env python3
"""
Continuous Long-Period (0.04-0.15 Hz / 6.7-25 s) Glacial Earthquake Scanner
across the 2-year West Antarctic TIME (2E) Seismic Array (2020-2021).

Exploits the fact that at 0.04-0.15 Hz (wavelength ~30-45 km), the entire 14-station
TIME array (two 7-station sub-arrays separated by 113.5 km) is completely unaliased!
For every day in /scratch2/time/day_volumes:
  1. Reads HHZ across available 2E stations, decimates cleanly to 2 Hz, filters 0.04-0.15 Hz.
  2. Stacks SubN and SubS vertical waveforms, computes robust MAD-based envelope SNR.
  3. Triggers on coherent detections visible on BOTH SubN and SubS (separated >= 180s).
  4. Performs 14-station shift-and-stack beamforming over (back-azimuth, velocity) to measure
     exact Rayleigh back-azimuth, apparent phase velocity, semblance, SubN/SubS amplitude ratio,
     and concurrent 1-4 Hz high-frequency SNR (to distinguish pure LP glacial quakes from hybrid).
  5. Cross-matches every detection against:
       - USGS global M>=5.0 + Southern Ocean M>=4.0 catalog (P/S/Surface waves via TauP)
       - Pham (2025, GRL 10.1029/2025GL118885) TableS1.csv catalog
       - Our regenerated Flag 6 catalog
"""

import argparse
import bisect
import glob
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime
from pyproj import Geod
from scipy.signal import hilbert, butter, sosfiltfilt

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


def _beamform_14sta(X_lp, xy_km, fs=2.0):
    """
    Full 14-station coherent FFT shift-and-stack beamforming at 0.04-0.15 Hz.
    Unaliased across the full 113.5 km aperture!
    Returns (best_baz, best_vel_km_s, semblance).
    """
    n_sta, n_pts = X_lp.shape
    # Normalize each trace by RMS so all stations weight equally in semblance
    rms = np.sqrt(np.mean(X_lp ** 2, axis=1, keepdims=True)) + 1e-12
    Xn = X_lp / rms
    F = np.fft.rfft(Xn, axis=1)
    freqs = np.fft.rfftfreq(n_pts, d=1.0 / fs)
    # Only keep passband bins [0.035, 0.16] Hz for speed (~15 bins -> <2 ms per trigger!)
    fmask = (freqs >= 0.035) & (freqs <= 0.16)
    Fm = F[:, fmask]
    fm = freqs[fmask]
    total_pow = float(np.mean(np.sum(np.abs(Fm) ** 2, axis=1))) + 1e-12

    bazs = np.arange(0.0, 360.0, 3.0)
    slows = np.linspace(0.08, 0.50, 43)  # 2.0 - 12.5 km/s
    best_pow = -1.0
    best_baz = 0.0
    best_s = 0.33

    # Vectorized over slownesses
    for baz in bazs:
        rad = np.radians(baz)
        proj = -(xy_km[:, 0] * np.sin(rad) + xy_km[:, 1] * np.cos(rad))  # (N,)
        # tau: (S, N)
        tau = slows[:, None] * proj[None, :]
        # phase: (S, N, F)
        phase = np.exp(2j * np.pi * tau[:, :, None] * fm[None, None, :])
        beam = np.mean(Fm[None, :, :] * phase, axis=1)  # (S, F)
        pows = np.sum(np.abs(beam) ** 2, axis=1)
        idx = int(np.argmax(pows))
        if pows[idx] > best_pow:
            best_pow = float(pows[idx])
            best_baz = float(baz)
            best_s = float(slows[idx])

    # Fine refinement around best (baz, slow)
    bazs_f = np.linspace(best_baz - 4.0, best_baz + 4.0, 17) % 360.0
    slows_f = np.linspace(max(0.06, best_s - 0.025), min(0.55, best_s + 0.025), 11)
    for baz in bazs_f:
        rad = np.radians(baz)
        proj = -(xy_km[:, 0] * np.sin(rad) + xy_km[:, 1] * np.cos(rad))
        tau = slows_f[:, None] * proj[None, :]
        phase = np.exp(2j * np.pi * tau[:, :, None] * fm[None, None, :])
        beam = np.mean(Fm[None, :, :] * phase, axis=1)
        pows = np.sum(np.abs(beam) ** 2, axis=1)
        idx = int(np.argmax(pows))
        if pows[idx] > best_pow:
            best_pow = float(pows[idx])
            best_baz = float(baz)
            best_s = float(slows_f[idx])

    semblance = float(best_pow / total_pow)
    return best_baz, float(1.0 / best_s), semblance


_W_COORDS = None
_W_CENT = None


def _init_worker(project_folder):
    global _W_COORDS, _W_CENT
    _W_COORDS = load_station_coords(project_folder)
    lat0 = float(np.mean([v[0] for v in _W_COORDS.values()]))
    lon0 = float(np.mean([v[1] for v in _W_COORDS.values()]))
    _W_CENT = (lat0, lon0)


def process_day(day_folder):
    """Scan one day folder for coherent 0.04-0.15 Hz detections across TIME."""
    dstr = os.path.basename(day_folder)
    try:
        day_start = UTCDateTime.strptime(dstr, '%Y%m%d')
    except Exception:
        return []
    day_end = day_start + 86400.0
    fs_lp = 2.0
    n_day = int(86400 * fs_lp)

    sos_lp = butter(4, [0.04, 0.15], btype='bandpass', fs=fs_lp, output='sos')

    lp_traces = {}
    sta_files = {}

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

            # Fast anti-aliased decimation to 2 Hz via block mean (flat across 0.04-0.15 Hz, 10x faster!)
            block = max(1, int(round(sr / fs_lp)))
            n_blk = min(n_day, len(tr.data) // block)
            d_2hz = tr.data[:n_blk * block].reshape(n_blk, block).mean(axis=1)
            if n_blk < n_day:
                d_2hz = np.pad(d_2hz, (0, n_day - n_blk))
            d_lp = sosfiltfilt(sos_lp, d_2hz)
            # Reject dead / flat stations
            if np.std(d_lp[1000:-1000]) < 1e-12:
                continue
            lp_traces[sta] = d_lp
            sta_files[sta] = m[0]
        except Exception:
            continue

    n_stas = [s for s in SUB_N if s in lp_traces]
    s_stas = [s for s in SUB_S if s in lp_traces]
    if len(n_stas) < 3 or len(s_stas) < 3:
        return []

    # Stack SubN and SubS normalized LP traces (robust median across each subarray eliminates single-station glitches)
    def _sub_stack(stas):
        arr = []
        raw_amp = []
        for s in stas:
            d = lp_traces[s]
            mad = float(np.median(np.abs(d[1000:-1000]))) * 1.4826 + 1e-12
            arr.append(d / mad)
            raw_amp.append(np.abs(hilbert(d)))
        stack = np.median(np.vstack(arr), axis=0)
        amp_med = np.median(np.vstack(raw_amp), axis=0)
        env = np.abs(hilbert(stack))
        # Smooth 8s
        k = int(8 * fs_lp)
        env_sm = np.convolve(env, np.ones(k) / k, mode='same')
        bg = float(np.median(env_sm[1000:-1000])) + 1e-12
        return stack, env_sm / bg, amp_med

    stN, snrN, ampN = _sub_stack(n_stas)
    stS, snrS, ampS = _sub_stack(s_stas)

    # Combined detection curve: geometric mean of SubN SNR and max(SubS SNR in [-45s, +45s])
    # First find local peaks on snrN >= 4.2 (excluding 120s edges of day)
    cand_mask = np.zeros(n_day, dtype=bool)
    cand_mask[240:-240] = snrN[240:-240] >= 4.2
    if not np.any(cand_mask):
        return []

    # Greedy peak selection with 180s minimum separation
    scores = np.where(cand_mask, snrN, 0.0)
    peaks = []
    min_sep = int(180 * fs_lp)
    while True:
        idx = int(np.argmax(scores))
        val = float(scores[idx])
        if val < 4.2:
            break
        # Check SubS also sees coherent energy within +/- 48s
        s_win = snrS[max(0, idx - int(48 * fs_lp)):min(n_day, idx + int(48 * fs_lp))]
        s_pk = float(np.max(s_win)) if len(s_win) else 0.0
        if s_pk >= 3.2:
            peaks.append((idx, val, s_pk))
        scores[max(0, idx - min_sep):min(n_day, idx + min_sep)] = 0.0
        if len(peaks) >= 40:
            break

    if not peaks:
        return []

    # Prepare 14-station local km coordinates relative to array centroid
    avail_stas = n_stas + s_stas
    lat0, lon0 = _W_CENT
    xy_km = np.zeros((len(avail_stas), 2))
    for i, s in enumerate(avail_stas):
        la, lo = _W_COORDS[s]
        az, _, dist = GEOD.inv(lon0, lat0, lo, la)
        xy_km[i, 0] = (dist / 1000.0) * np.sin(np.radians(az))
        xy_km[i, 1] = (dist / 1000.0) * np.cos(np.radians(az))

    detections = []
    win_half = int(75 * fs_lp)  # 150s window centered on SubN peak (+15s shift to catch SubS too)
    for idx, snr_n_val, snr_s_val in sorted(peaks):
        i0 = max(0, idx - int(60 * fs_lp))
        i1 = min(n_day, idx + int(100 * fs_lp))
        if i1 - i0 < int(80 * fs_lp):
            continue
        X_lp = np.vstack([lp_traces[s][i0:i1] for s in avail_stas])
        baz, vel, semb = _beamform_14sta(X_lp, xy_km, fs_lp)

        # Require genuine array-wide coherence (semblance >= 0.42 across all 14 stations!)
        if semb < 0.42:
            continue

        # Amplitude ratio SubN / SubS (regional N events decay significantly toward SubS; teleseisms ~1.0)
        aN = float(np.max(ampN[max(0, idx - 40):min(n_day, idx + 40)]))
        aS = float(np.max(ampS[max(0, idx - 96):min(n_day, idx + 96)])) + 1e-12
        amp_ratio = aN / aS

        # Concurrent 1-4 Hz HF SNR computed ONLY on this trigger window (+/- 90s on up to 3 SubN stations -> instant!)
        t_det = day_start + idx / fs_lp
        hf_snrs = []
        for s in n_stas[:3]:
            try:
                st_h = read(sta_files[s], starttime=t_det - 140.0, endtime=t_det + 60.0)
                st_h.merge(method=1, fill_value=0)
                tr_h = st_h[0]
                tr_h.data = tr_h.data.astype(np.float64)
                tr_h.detrend('demean'); tr_h.taper(0.03)
                sr_h = float(tr_h.stats.sampling_rate)
                sos_hf = butter(3, [1.0, 4.0], btype='bandpass', fs=sr_h, output='sos')
                dh = sosfiltfilt(sos_hf, tr_h.data)
                bg_h = float(np.sqrt(np.mean(dh[:int(75 * sr_h)] ** 2))) + 1e-12
                sig_h = dh[int(80 * sr_h):min(len(dh), int(185 * sr_h))]
                if len(sig_h) > 100:
                    hf_snrs.append(float(np.max(np.abs(sig_h)) / bg_h))
            except Exception:
                continue
        hf_pk = float(np.median(hf_snrs)) if hf_snrs else 1.0
        detections.append({
            'date_str': dstr,
            'datetime': t_det.datetime.isoformat(),
            'snr_lp_N': round(snr_n_val, 2),
            'snr_lp_S': round(snr_s_val, 2),
            'snr_hf_N': round(hf_pk, 2),
            'lp_to_hf_ratio': round(snr_n_val / (hf_pk + 0.1), 3),
            'baz_lp': round(baz, 1),
            'vel_lp_km_s': round(vel, 2),
            'semblance_14sta': round(semb, 3),
            'amp_ratio_N_over_S': round(amp_ratio, 2),
            'n_sta': len(avail_stas),
        })
    return detections


def cross_match_catalogs(det_df, usgs_cache, pham_csv, flag6_csv):
    """Tag each LP detection against USGS (teleseisms), Pham (2025), and Flag 6."""
    det_df = det_df.copy()
    if len(det_df) == 0:
        return det_df
    det_ts = pd.to_datetime(det_df['datetime'], format='mixed')

    # 1) USGS teleseism check (check P, S, and surface waves 2.5-4.2 km/s arrival at TIME centroid)
    det_df['usgs_match'] = False
    det_df['usgs_mag'] = np.nan
    det_df['usgs_place'] = ''
    if usgs_cache and os.path.exists(usgs_cache):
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
                dkm = abs(dm) / 1000.0
                # Surface wave arrival window [dkm/4.3, dkm/2.4] + body waves [dkm/12, dkm/4.5]
                parsed_u.append((dt, dkm, ev))
        parsed_u.sort(key=lambda x: x[0])
        u_times = [x[0] for x in parsed_u]
        for idx, t_d in enumerate(det_ts):
            td = t_d.to_pydatetime()
            ilo = bisect.bisect_left(u_times, td - timedelta(seconds=7200))
            ihi = bisect.bisect_right(u_times, td + timedelta(seconds=120))
            for ut, dkm, ev in parsed_u[ilo:ihi]:
                dt_s = (td - ut).total_seconds()
                # Match if within surface wave window (2.5-4.3 km/s +/- 240s) OR body wave window for M>=5.5
                t_surf_lo = dkm / 4.3 - 240.0
                t_surf_hi = dkm / 2.5 + 240.0
                t_body_lo = dkm / 13.0 - 120.0
                t_body_hi = dkm / 5.0 + 180.0
                if (t_surf_lo <= dt_s <= t_surf_hi) or (ev.get('mag', 0) >= 5.5 and t_body_lo <= dt_s <= t_body_hi):
                    det_df.at[idx, 'usgs_match'] = True
                    det_df.at[idx, 'usgs_mag'] = ev.get('mag')
                    det_df.at[idx, 'usgs_place'] = ev.get('place', '')
                    break

    # 2) Pham (2025) match (+/- 180s around origin + 60s)
    det_df['pham_match'] = False
    det_df['pham_evcode'] = ''
    det_df['pham_cluster'] = ''
    det_df['pham_Ms'] = np.nan
    if pham_csv and os.path.exists(pham_csv):
        pham = pd.read_csv(pham_csv)
        pham['dt'] = pd.to_datetime(pham['relocated_time'], utc=True).dt.tz_localize(None)
        p_ts = pham['dt'].astype('int64').to_numpy() / 1e9
        d_ts = det_ts.astype('int64').to_numpy() / 1e9
        for idx, dt_sec in enumerate(d_ts):
            diffs = np.abs((p_ts + 55.0) - dt_sec)
            k = int(np.argmin(diffs))
            if diffs[k] <= 180.0:
                det_df.at[idx, 'pham_match'] = True
                det_df.at[idx, 'pham_evcode'] = str(pham.iloc[k]['evcode'])
                det_df.at[idx, 'pham_cluster'] = str(pham.iloc[k]['location_cluster'])
                det_df.at[idx, 'pham_Ms'] = float(pham.iloc[k]['Ms_BB'])

    # 3) Flag 6 match (+/- 180s around Flag 6 array arrival time)
    det_df['flag6_match'] = False
    det_df['flag6_tier'] = ''
    if flag6_csv and os.path.exists(flag6_csv):
        f6 = pd.read_csv(flag6_csv)
        f6_dt = pd.to_datetime(f6['datetime'])
        f6_arr = f6_dt + pd.to_timedelta(np.where((f6['Vslow'] > 0) & (f6['Vslow'] < 1.5), f6['minR_km'] * f6['Vslow'], 0.0), unit='s')
        f_ts = f6_arr.astype('int64').to_numpy() / 1e9
        d_ts = det_ts.astype('int64').to_numpy() / 1e9
        for idx, dt_sec in enumerate(d_ts):
            diffs = np.abs(f_ts - dt_sec)
            k = int(np.argmin(diffs))
            if diffs[k] <= 180.0:
                det_df.at[idx, 'flag6_match'] = True
                det_df.at[idx, 'flag6_tier'] = str(f6.iloc[k]['tier'])

    return det_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', default='/scratch2/time/day_volumes')
    parser.add_argument('--usgs_cache', default='/scratch2/time/day_volumes/usgs_cache_2020_2021_m5_southm4.json')
    parser.add_argument('--pham_csv', default='/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/pham2025/TableS1.csv')
    parser.add_argument('--flag6_csv', default='/scratch2/time/day_volumes/flag6_rerun_high_confidence_catalog.csv')
    parser.add_argument('--output', default='/scratch2/time/day_volumes/longperiod_glacial_eq_scan_2020_2021.csv')
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()

    day_folders = sorted([d for d in glob.glob(os.path.join(args.project_folder, '20*')) if os.path.isdir(d)])
    print(f"Scanning {len(day_folders)} day volumes for 0.04-0.15 Hz coherent Rayleigh arrivals ({args.workers} workers)...")

    all_dets = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.project_folder,)) as ex:
        for day_res in ex.map(process_day, day_folders):
            if day_res:
                all_dets.extend(day_res)

    det_df = pd.DataFrame(all_dets)
    print(f"Raw coherent 14-station LP detections (semblance >= 0.42): {len(det_df)}")
    if len(det_df) > 0:
        # Save raw detections immediately before cross-matching so compute is never lost
        raw_path = args.output.replace('.csv', '_raw.csv')
        det_df.to_csv(raw_path, index=False)
        print(f"Saved raw detections backup to {raw_path}")
        det_df = cross_match_catalogs(det_df, args.usgs_cache, args.pham_csv, args.flag6_csv)
        # Regional glacial-earthquake candidate filter:
        # Non-USGS, regional Rayleigh speed 2.0-4.2 km/s, arriving from Thwaites/PIG/Amundsen sector (270..75 deg),
        # high semblance >= 0.50, and SubN stronger than SubS (amp_ratio >= 1.15)
        baz = det_df['baz_lp']
        in_sector = (baz >= 270.0) | (baz <= 75.0)
        det_df['is_glacial_eq_candidate'] = (
            (~det_df['usgs_match']) &
            in_sector &
            (det_df['vel_lp_km_s'].between(2.0, 4.2)) &
            (det_df['semblance_14sta'] >= 0.50) &
            (det_df['amp_ratio_N_over_S'] >= 1.15)
        )
        det_df.to_csv(args.output, index=False)

        n_usgs = int(det_df['usgs_match'].sum())
        n_pham = int(det_df['pham_match'].sum())
        cands = det_df[det_df['is_glacial_eq_candidate']]
        cands_2020 = cands[cands['date_str'].str.startswith('2020')]
        cands_2021 = cands[cands['date_str'].str.startswith('2021')]
        print(f"\n=== LONG-PERIOD (0.04-0.15 Hz) SCAN SUMMARY ===")
        print(f"  Total coherent LP detections:       {len(det_df)}")
        print(f"  Matched USGS teleseisms:            {n_usgs}")
        print(f"  Recovered Pham (2025) events:       {n_pham} / 55")
        print(f"  Regional Glacial-EQ Candidates:     {len(cands)} (2020: {len(cands_2020)}, 2021: {len(cands_2021)})")
        print(f"    - Also in Pham (2025):            {int(cands['pham_match'].sum())}")
        print(f"    - Also in Flag 6 (1-4 Hz):        {int(cands['flag6_match'].sum())}")
        print(f"    - NEW pure-LP (not Pham, not F6): {int((~cands['pham_match'] & ~cands['flag6_match']).sum())}")
        print(f"Saved LP catalog to {args.output}")


if __name__ == '__main__':
    main()
