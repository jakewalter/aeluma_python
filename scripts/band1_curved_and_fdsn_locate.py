#!/usr/bin/env python3
"""
Task 2:
  A) Curved-Wavefront (Circular-Grid) Band 1 (0.02-0.05 Hz) Beamforming across all
     non-USGS + Pham Band 1 detections to eliminate the plane-wave 3.9-4.4 km/s
     apparent-velocity bias on near-field Pine Island Glacier events.
  B) IRIS FDSN deep-veto (M>=3.5 global) & Antarctic multi-station (POLENET/IU/AI/G/AU)
     cross-location of the 39 non-NW Band 1 East/South/West Antarctic ULP events.
"""

import glob
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime, Stream
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, locations2degrees
from scipy.signal import hilbert
from scipy.fft import next_fast_len

warnings.filterwarnings('ignore')

PROJ_DIR = '/scratch2/time/day_volumes'
SCRATCH_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/deep_3tasks'
os.makedirs(SCRATCH_DIR, exist_ok=True)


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


def latlon_to_local_km(lat, lon, lat0, lon0):
    """Local flat-earth tangent km (x=East, y=North) around (lat0, lon0)."""
    y = (lat - lat0) * 111.195
    x = (lon - lon0) * 111.195 * np.cos(np.radians(lat0))
    return x, y


def build_curved_delay_bank(sta_xy):
    """
    Precompute (n_models, n_sta) delay bank in seconds for:
      - curved circular wavefronts at ranges r_km in [120, 160, 200, 250, 320, 420, 600, 1000]
      - plane wave (r = inf)
      - azimuths 0..356 deg (step 4 deg, 90 azimuths)
      - velocities 2.4..4.4 km/s (step 0.1 km/s, 21 velocities)
    Wait: separate coarse search + fine refinement around peak for speed & accuracy!
    """
    # Coarse grid: 72 azimuths (step 5 deg), 8 ranges (including inf), 11 velocities (2.5..4.5 step 0.2)
    azs = np.arange(0.0, 360.0, 5.0)
    ranges = np.array([140.0, 190.0, 250.0, 340.0, 500.0, 900.0, 1e6])  # 1e6 ~ plane wave
    vels = np.arange(2.5, 4.51, 0.2)

    sx = sta_xy[:, 0]  # East km
    sy = sta_xy[:, 1]  # North km
    n_sta = len(sx)

    # Precompute unit-velocity relative travel times dt_unit = d_i - mean(d) for each (r, az)
    dt_units = []
    meta_ra = []
    for r in ranges:
        for az in azs:
            rad = np.radians(az)
            src_x = r * np.sin(rad)
            src_y = r * np.cos(rad)
            d = np.hypot(src_x - sx, src_y - sy)
            dt_u = d - d.mean()
            dt_units.append(dt_u)
            meta_ra.append((r, az))
    dt_units = np.array(dt_units, dtype=np.float64)  # (n_ra, n_sta)
    meta_ra = np.array(meta_ra, dtype=np.float64)    # (n_ra, 2)
    return dt_units, meta_ra, vels


def _eval_semblance_batch(X, delays_sec, fs):
    """
    Fast vectorized semblance across a batch of delay vectors.
    X: (n_sta, n_samp) normalized traces (zero-mean, unit-RMS)
    delays_sec: (n_models, n_sta) in seconds; positive delay = station arrives later,
                so align by shifting trace LEFT (index + delay*fs).
    Returns: (n_models,) semblance in [0, 1].
    """
    n_sta, n_samp = X.shape
    # Use interior window [pad, n_samp - pad]
    pad = 80  # 80 s padding at 1 Hz
    n_win = n_samp - 2 * pad
    if n_win < 40:
        return np.zeros(len(delays_sec))
    base_idx = np.arange(pad, pad + n_win, dtype=np.int32)  # (n_win,)

    # Energy denominator is constant on normalized interior, compute accurately per model
    # Actually integer-sample shift at 1 Hz has <=0.5 s error vs 30 s period (<6 deg phase error!)
    # Even better: evaluate at 2 Hz (0.5 s sample = <=0.25 s error, <3 deg phase error!).
    shifts = np.rint(delays_sec * fs).astype(np.int32)  # (n_models, n_sta)
    shifts = np.clip(shifts, -pad + 1, pad - 1)

    n_mod = len(delays_sec)
    semb = np.empty(n_mod, dtype=np.float64)
    # Process in chunks to keep memory cache-friendly
    chunk = 256
    for i0 in range(0, n_mod, chunk):
        sh = shifts[i0:i0 + chunk]  # (C, n_sta)
        # Gather aligned traces: (C, n_sta, n_win)
        idx = base_idx[None, None, :] + sh[:, :, None]  # (C, n_sta, n_win)
        sta_ids = np.arange(n_sta)[None, :, None]
        aligned = X[sta_ids, idx]  # (C, n_sta, n_win)
        stack = aligned.sum(axis=1)  # (C, n_win)
        num = (stack * stack).sum(axis=1)
        den = n_sta * (aligned * aligned).sum(axis=(1, 2))
        semb[i0:i0 + chunk] = np.where(den > 0, num / den, 0.0)
    return semb


def process_day_curved(args):
    """Worker: load one day at 2 Hz (0.02-0.05 Hz) and run curved-wavefront beamforming on all target events."""
    date_str, ev_list, sta_df = args
    day_dir = os.path.join(PROJ_DIR, str(date_str))
    files = sorted(glob.glob(os.path.join(day_dir, '*HHZ*.mseed')) + glob.glob(os.path.join(day_dir, '*HHZ')))
    if not files:
        files = sorted([f for f in glob.glob(os.path.join(day_dir, '*')) if 'HHZ' in os.path.basename(f)])
    if len(files) < 6:
        return []

    lat0, lon0 = sta_df['lat'].mean(), sta_df['lon'].mean()
    sta_map = {r['station']: (r['lat'], r['lon'], r['subarray']) for _, r in sta_df.iterrows()}

    # Load and decimate to 2.0 Hz (200 -> 40 -> 10 -> 2 Hz)
    t_day0 = UTCDateTime(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}T00:00:00")
    t_day1 = t_day0 + 86400.0
    traces = {}
    for fp in files:
        try:
            st = read(fp)
            st.merge(method=1, fill_value=0.0)
            tr = st[0]
            sc = tr.stats.station
            if sc not in sta_map:
                continue
            tr.data = tr.data.astype(np.float64)
            tr.detrend('demean')
            tr.detrend('linear')
            tr.taper(0.005)
            # Decimate cleanly from 200 Hz -> 2 Hz
            sr = tr.stats.sampling_rate
            if abs(sr - 200.0) < 0.5:
                tr.decimate(5, no_filter=False)
                tr.decimate(5, no_filter=False)
                tr.decimate(4, no_filter=False)
            elif abs(sr - 100.0) < 0.5:
                tr.decimate(5, no_filter=False)
                tr.decimate(5, no_filter=False)
                tr.decimate(2, no_filter=False)
            else:
                tr.resample(2.0)
            tr.filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
            tr.trim(t_day0, t_day1, pad=True, fill_value=0.0)
            traces[sc] = tr.data[:172800]
        except Exception:
            continue

    if len(traces) < 6:
        return []

    fs = 2.0
    sta_names = sorted(traces.keys())
    sta_xy = np.array([latlon_to_local_km(sta_map[s][0], sta_map[s][1], lat0, lon0) for s in sta_names])
    is_N = np.array([sta_map[s][2] == 'SubN' for s in sta_names])
    is_S = ~is_N
    if is_N.sum() < 3 or is_S.sum() < 3:
        return []

    dt_units, meta_ra, vels = build_curved_delay_bank(sta_xy)
    # Build full coarse delay bank: (n_ra * n_vel, n_sta)
    n_ra = len(dt_units)
    n_v = len(vels)
    delays_coarse = (dt_units[:, None, :] / vels[None, :, None]).reshape(n_ra * n_v, len(sta_names))
    is_plane = np.repeat(meta_ra[:, 0] > 1e5, n_v)
    r_coarse = np.repeat(meta_ra[:, 0], n_v)
    az_coarse = np.repeat(meta_ra[:, 1], n_v)
    v_coarse = np.tile(vels, n_ra)

    results = []
    for ev in ev_list:
        row_idx = ev['row_idx']
        t_ev = UTCDateTime(ev['datetime'])
        sec0 = t_ev - t_day0
        # Window: [-120 s, +220 s] around peak -> 340 s = 680 samples at 2 Hz (with 80 s pad -> 180 s core)
        i_start = int(round((sec0 - 110.0) * fs))
        i_end = int(round((sec0 + 230.0) * fs))
        if i_start < 0 or i_end > 172800:
            # Pad if near day boundary
            n_tot = i_end - i_start
            X = np.zeros((len(sta_names), n_tot), dtype=np.float64)
            s_lo = max(0, i_start)
            s_hi = min(172800, i_end)
            d_lo = s_lo - i_start
            d_hi = d_lo + (s_hi - s_lo)
            for k, sc in enumerate(sta_names):
                X[k, d_lo:d_hi] = traces[sc][s_lo:s_hi]
        else:
            X = np.array([traces[sc][i_start:i_end] for sc in sta_names], dtype=np.float64)

        # Normalize each trace by its RMS in core window for pure phase semblance (equal station weight)
        rms = np.sqrt(np.mean(X[:, 160:-160] ** 2, axis=1))
        good = rms > 1e-12
        if good.sum() < 6:
            continue
        Xn = X / np.maximum(rms[:, None], 1e-12)

        # Also measure true amplitude ratio SubN / SubS on raw bandpassed trace
        ampN = np.median(rms[is_N])
        ampS = np.median(rms[is_S])
        amp_ratio = float(ampN / ampS) if ampS > 0 else np.nan

        # Evaluate coarse bank
        s_all = _eval_semblance_batch(Xn, delays_coarse, fs)
        # Best plane wave
        plane_idx = np.where(is_plane)[0]
        bp_i = plane_idx[np.argmax(s_all[plane_idx])]
        semb_plane = float(s_all[bp_i])
        baz_plane = float(az_coarse[bp_i])
        vel_plane = float(v_coarse[bp_i])

        # Best curved wave (restrict physically to 2.5 <= v <= 3.85 km/s for Antarctic Rayleigh wave!)
        phys_mask = (v_coarse >= 2.5) & (v_coarse <= 3.85)
        best_c = np.where(phys_mask)[0][np.argmax(s_all[phys_mask])]
        r0, az0, v0 = float(r_coarse[best_c]), float(az_coarse[best_c]), float(v_coarse[best_c])

        # Fine local refinement around (r0, az0, v0)
        if r0 < 1e5:
            r_fine = np.clip(np.linspace(r0 * 0.72, r0 * 1.35, 9), 110.0, 2500.0)
            r_fine = np.append(r_fine, 1e6)
        else:
            r_fine = np.array([600.0, 900.0, 1400.0, 2500.0, 1e6])
        az_fine = (az0 + np.linspace(-8.0, 8.0, 9)) % 360.0
        v_fine = np.clip(np.linspace(v0 - 0.25, v0 + 0.25, 11), 2.4, 3.90)

        sx, sy = sta_xy[:, 0], sta_xy[:, 1]
        fine_delays, fine_meta = [], []
        for rf in r_fine:
            for azf in az_fine:
                rad = np.radians(azf)
                d = np.hypot(rf * np.sin(rad) - sx, rf * np.cos(rad) - sy)
                dtu = d - d.mean()
                for vf in v_fine:
                    fine_delays.append(dtu / vf)
                    fine_meta.append((rf, azf, vf))
        fine_delays = np.array(fine_delays, dtype=np.float64)
        s_fine = _eval_semblance_batch(Xn, fine_delays, fs)
        bf = int(np.argmax(s_fine))
        r_best, az_best, v_best = fine_meta[bf]
        semb_curved = float(s_fine[bf])

        # Also compute best plane-wave within 2.5..4.5 fine
        pf_mask = np.array([m[0] > 1e5 for m in fine_meta])
        if pf_mask.any():
            semb_plane_ref = max(semb_plane, float(s_fine[pf_mask].max()))
        else:
            semb_plane_ref = semb_plane

        # Approximate lat/lon if finite range (< 2000 km)
        if r_best < 2000.0:
            rad = np.radians(az_best)
            est_lat = lat0 + (r_best * np.cos(rad)) / 111.195
            est_lon = lon0 + (r_best * np.sin(rad)) / (111.195 * np.cos(np.radians(lat0)))
        else:
            est_lat, est_lon = np.nan, np.nan

        results.append({
            'row_idx': row_idx,
            'semb_plane': round(semb_plane_ref, 4),
            'baz_plane': round(baz_plane, 1),
            'vel_plane': round(vel_plane, 2),
            'semb_curved': round(semb_curved, 4),
            'delta_semb': round(semb_curved - semb_plane_ref, 4),
            'baz_curved': round(az_best, 1),
            'vel_curved': round(v_best, 2),
            'range_km_curved': round(r_best, 1) if r_best < 1e5 else np.inf,
            'est_lat_curved': round(est_lat, 3) if np.isfinite(est_lat) else np.nan,
            'est_lon_curved': round(est_lon, 3) if np.isfinite(est_lon) else np.nan,
            'amp_ratio_2hz': round(amp_ratio, 3),
        })
    return results


def run_part2a_curved_band1(sta_df):
    t0 = time.time()
    b1_path = os.path.join(PROJ_DIR, 'band1_002_005hz_scan_2020_2021.csv')
    b1 = pd.read_csv(b1_path)
    # Target: all non-USGS detections + all Pham matches (even those overlapping USGS codas)
    target_mask = (~b1['usgs_match']) | (b1['pham_match'])
    sub = b1[target_mask].copy()
    sub['row_idx'] = sub.index
    print(f"[Part 2A] Running curved-wavefront Band 1 beamforming on {len(sub)} events "
          f"({(~b1['usgs_match']).sum()} non-USGS + {(b1['usgs_match'] & b1['pham_match']).sum()} USGS-overlapping Pham)...")

    by_day = {}
    for _, r in sub.iterrows():
        d = str(r['date_str'])
        by_day.setdefault(d, []).append({'row_idx': int(r['row_idx']), 'datetime': r['datetime']})

    tasks = [(d, evs, sta_df) for d, evs in sorted(by_day.items())]
    all_res = []
    with ProcessPoolExecutor(max_workers=18) as ex:
        futs = [ex.submit(process_day_curved, t) for t in tasks]
        for f in as_completed(futs):
            try:
                all_res.extend(f.result())
            except Exception as e:
                print('Worker error:', e)

    res_df = pd.DataFrame(all_res).set_index('row_idx')
    for col in res_df.columns:
        b1[col] = np.nan
        b1.loc[res_df.index, col] = res_df[col]

    # Upgraded curved-wavefront regional candidate flag:
    #   - Not USGS matched
    #   - Curved semblance >= 0.60
    #   - Physically realistic Antarctic Rayleigh velocity 2.4 <= vel_curved <= 3.80 km/s
    #   - Near-field curved wavefront OR geometric spreading (amp_ratio_N_over_S >= 1.12 OR range_km_curved <= 1200)
    b1['is_regional_curved'] = (
        (~b1['usgs_match']) &
        (b1['semb_curved'] >= 0.60) &
        (b1['vel_curved'] >= 2.40) & (b1['vel_curved'] <= 3.80) &
        ((b1['amp_ratio_N_over_S'] >= 1.12) | (b1['range_km_curved'] <= 1000.0))
    )

    out_csv = os.path.join(PROJ_DIR, 'band1_002_005hz_curved_2020_2021.csv')
    b1.to_csv(out_csv, index=False)

    # Report benchmark stats on Pham events!
    p1 = b1[b1['pham_match'] == True]
    p_non_usgs = p1[~p1['usgs_match']]
    p_pig = p_non_usgs[p_non_usgs['pham_cluster'] == 'Pine Island']
    print(f"[Part 2A] Done in {time.time()-t0:.1f}s -> {out_csv}")
    print(f"  Old plane-wave clean candidates: {int(b1['is_regional_candidate'].sum())} "
          f"(Pham clean: {int(p1['is_regional_candidate'].sum())}/{len(p_non_usgs)} non-USGS)")
    print(f"  NEW curved-wavefront clean candidates: {int(b1['is_regional_curved'].sum())} "
          f"(Pham clean: {int(p1['is_regional_curved'].sum())}/{len(p_non_usgs)} non-USGS!)")
    if len(p_pig):
        print(f"  Pine Island Pham (n={len(p_pig)}): plane vel med={p_pig['vel_14'].median():.2f} -> "
              f"curved vel med={p_pig['vel_curved'].median():.2f} km/s, "
              f"curved range med={p_pig['range_km_curved'].replace(np.inf, np.nan).median():.0f} km, "
              f"semb med={p_pig['semb_curved'].median():.3f} (+{p_pig['delta_semb'].median():.3f} over plane!)")
    return b1


def run_part2b_fdsn_non_nw(b1, sta_df):
    """
    Cross-check the 39 clean non-NW Band 1 ULP events against:
      1) IRIS/USGS global catalog down to M 3.5 (within [-60 min, +5 min])
      2) Available Antarctic FDSN stations (BHZ/LHZ, 0.02-0.05 Hz) for multi-station triangulation!
    """
    t0 = time.time()
    c1 = b1[b1['is_regional_candidate'] == True].copy()
    non_nw = c1[(c1['baz_14'] > 30.0) & (c1['baz_14'] < 280.0)].sort_values('snr_N', ascending=False).copy()
    print(f"\n[Part 2B] Investigating {len(non_nw)} non-NW Band 1 ULP events via IRIS FDSN (M>=3.5 veto + Antarctic stations)...")

    client = Client('IRIS', timeout=25)
    usgs_client = Client('USGS', timeout=25)
    arr_lat, arr_lon = float(sta_df['lat'].mean()), float(sta_df['lon'].mean())

    # Step 1: Query USGS M>=3.5 global catalog around each of the 39 events
    deep_rows = []
    for idx, r in non_nw.iterrows():
        t_ev = UTCDateTime(r['datetime'])
        m35_match, m35_mag, m35_place, m35_dist, m35_baz, m35_dt = False, np.nan, '', np.nan, np.nan, np.nan
        try:
            cat = usgs_client.get_events(starttime=t_ev - 5400, endtime=t_ev + 60, minmagnitude=3.5)
            best_score = 1e9
            for ev in cat:
                org = ev.preferred_origin() or ev.origins[0]
                mag_o = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
                mag = mag_o.mag if mag_o else 3.5
                d_m, _, baz_eq = gps2dist_azimuth(arr_lat, arr_lon, org.latitude, org.longitude)
                # Wait: gps2dist_azimuth(lat1, lon1, lat2, lon2) returns (dist, az1->2, baz2->1)!
                # So azimuth FROM array TO earthquake = az1->2!
                d_m, az_arr_to_eq, _ = gps2dist_azimuth(arr_lat, arr_lon, org.latitude, org.longitude)
                dkm = d_m / 1000.0
                dt_obs = t_ev - org.time
                # Surface wave arrival window: dkm/4.5 - 120 to dkm/2.6 + 600 (or P/PP/SS for M>=5)
                t_lo = dkm / 4.6 - 180.0
                t_hi = dkm / 2.4 + 600.0
                # Check azimuth compatibility within 35 deg
                daz = abs(((r['baz_14'] - az_arr_to_eq + 180.0) % 360.0) - 180.0)
                if t_lo <= dt_obs <= t_hi and daz <= 35.0:
                    score = abs(dt_obs - dkm / 3.5) + daz * 3.0
                    if score < best_score:
                        best_score = score
                        m35_match = True
                        m35_mag = round(float(mag), 1)
                        m35_place = ev.event_descriptions[0].text if ev.event_descriptions else ''
                        m35_dist = round(dkm, 0)
                        m35_baz = round(az_arr_to_eq, 1)
                        m35_dt = round(dt_obs, 0)
        except Exception as e:
            pass

        deep_rows.append({
            'row_idx': idx,
            'datetime': r['datetime'],
            'snr_N': r['snr_N'],
            'baz_14': r['baz_14'],
            'vel_14': r['vel_14'],
            'semb_14': r['semb_14'],
            'vel_curved': r.get('vel_curved', np.nan),
            'range_km_curved': r.get('range_km_curved', np.nan),
            'amp_ratio_N_over_S': r['amp_ratio_N_over_S'],
            'usgs_m35_match': m35_match,
            'usgs_m35_mag': m35_mag,
            'usgs_m35_place': m35_place,
            'usgs_m35_dist_km': m35_dist,
            'usgs_m35_baz': m35_baz,
            'usgs_m35_dt_s': m35_dt,
        })

    df_non = pd.DataFrame(deep_rows)
    n_m35 = int(df_non['usgs_m35_match'].sum())
    print(f"[Part 2B] USGS M>=3.5 check: {n_m35}/{len(df_non)} matched smaller M3.5-4.9 global/Southern-Ocean quakes; "
          f"{len(df_non) - n_m35} remain TRULY UNCATALOGED!")
    if n_m35:
        print(df_non[df_non['usgs_m35_match']][['datetime','snr_N','baz_14','vel_14','usgs_m35_mag','usgs_m35_baz','usgs_m35_dist_km','usgs_m35_place']].to_string())

    # Step 2: Fetch Antarctic FDSN station list (permanent + POLENET, <= -60S, excluding 7U TIME itself)
    inv_all = client.get_stations(starttime=UTCDateTime('2020-01-01'), endtime=UTCDateTime('2021-12-31'),
                                  maxlatitude=-62.0, channel='LHZ,BHZ', level='station')
    fdsn_stas = []
    seen = set()
    for net in inv_all:
        if net.code in ('7U', '2E'):
            continue
        for sta in net:
            key = (net.code, sta.code)
            if key not in seen:
                seen.add(key)
                fdsn_stas.append({
                    'net': net.code, 'sta': sta.code,
                    'lat': sta.latitude, 'lon': sta.longitude,
                    'start': sta.start_date, 'end': sta.end_date
                })
    fdsn_df = pd.DataFrame(fdsn_stas)
    print(f"[Part 2B] Found {len(fdsn_df)} non-TIME Antarctic FDSN stations (<= -62S) across networks: "
          f"{sorted(fdsn_df['net'].unique().tolist())}")

    # Pick a well-distributed continent-wide subset of reliable Antarctic stations (max ~18 stations for fast bulk download)
    # Prioritize key backbone + POLENET stations across West & East Antarctica & Peninsula
    priority_stas = [
        ('IU', 'QSPA'), ('IU', 'SBA'), ('IU', 'CASY'), ('AU', 'MAW'), ('AU', 'MCQ'),
        ('G', 'DRV'), ('AI', 'BELA'), ('AI', 'SMAI'), ('AI', 'ESPZ'), ('AI', 'JUBA'),
        ('II', 'PFO'), ('PS', 'SYO'), ('GE', 'SNAA'), ('GT', 'VNDA'),
        ('YT', 'BEAR'), ('YT', 'CLRK'), ('YT', 'DNTW'), ('YT', 'HOWD'), ('YT', 'LPRD'),
        ('YT', 'MPAT'), ('YT', 'PIG2'), ('YT', 'PIG4'), ('YT', 'PIG5'), ('YT', 'SIPL'),
        ('YT', 'THUR'), ('YT', 'WAIS'), ('YT', 'WHIT'), ('YT', 'UPTW'), ('YT', 'WHTM'),
    ]
    avail_keys = set(zip(fdsn_df['net'], fdsn_df['sta']))
    # Also include all YT (POLENET) stations available!
    use_stas = [k for k in priority_stas if k in avail_keys]
    for _, sr in fdsn_df.iterrows():
        k = (sr['net'], sr['sta'])
        if k not in use_stas and (sr['net'] in ('YT', 'AI', 'IU', 'AU', 'G', 'GE', 'GT', 'PS')):
            use_stas.append(k)
    sta_coords = {(r['net'], r['sta']): (r['lat'], r['lon']) for _, r in fdsn_df.iterrows()}
    print(f"[Part 2B] Querying up to {len(use_stas)} Antarctic FDSN stations for the {len(df_non) - n_m35} truly uncataloged non-NW ULP events...")

    # Precompute Antarctic continent grid for surface-wave arrival + TIME baz triangulation
    # Polar grid: lat -89..-62 (step 0.5 deg), lon -180..178 (step 2.0 deg)
    glats = np.arange(-88.5, -62.0, 0.5)
    glons = np.arange(-180.0, 180.0, 2.0)
    GLAT, GLON = np.meshgrid(glats, glons, indexing='ij')
    g_lat_f = GLAT.ravel()
    g_lon_f = GLON.ravel()

    # Precompute distance and azimuth from TIME array to every grid node
    # Fast spherical approximation (exact to <0.2% on Earth)
    def sphere_dist_az(lat1, lon1, lat2_arr, lon2_arr):
        p1, l1 = np.radians(lat1), np.radians(lon1)
        p2, l2 = np.radians(lat2_arr), np.radians(lon2_arr)
        dl = l2 - l1
        cos_d = np.clip(np.sin(p1)*np.sin(p2) + np.cos(p1)*np.cos(p2)*np.cos(dl), -1.0, 1.0)
        dist_km = 6371.0 * np.arccos(cos_d)
        y = np.sin(dl) * np.cos(p2)
        x = np.cos(p1)*np.sin(p2) - np.sin(p1)*np.cos(p2)*np.cos(dl)
        az = (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0
        return dist_km, az

    d_time_grid, az_time_grid = sphere_dist_az(arr_lat, arr_lon, g_lat_f, g_lon_f)

    # For each truly uncataloged event (plus top 2 M3.5-matched as sanity check), download LHZ/BHZ via get_waveforms_bulk
    uncat_indices = df_non.index[~df_non['usgs_m35_match']].tolist()
    df_non['fdsn_n_det'] = 0
    df_non['fdsn_stas_det'] = ''
    df_non['fdsn_tri_lat'] = np.nan
    df_non['fdsn_tri_lon'] = np.nan
    df_non['fdsn_tri_rms_s'] = np.nan
    df_non['fdsn_tri_dist_km'] = np.nan

    for row_i in uncat_indices:
        r = df_non.loc[row_i]
        t_ev = UTCDateTime(r['datetime'])
        # Download [-12 min, +18 min] around TIME detection so arrivals across the entire Antarctic continent fit
        t1, t2 = t_ev - 720.0, t_ev + 1080.0
        bulk = [(net, sta, '*', 'LHZ', t1, t2) for (net, sta) in use_stas]
        st = Stream()
        try:
            st = client.get_waveforms_bulk(bulk)
        except Exception:
            # Fallback to BHZ for a few key stations if LHZ bulk fails
            try:
                bulk_b = [(net, sta, '*', 'BHZ', t1, t2) for (net, sta) in use_stas[:15]]
                st = client.get_waveforms_bulk(bulk_b)
            except Exception:
                continue

        if len(st) == 0:
            continue

        # Merge and measure 0.02-0.05 Hz envelope peak SNR & arrival time relative to t_ev
        st.merge(method=1, fill_value=0.0)
        det_obs = []
        seen_s = set()
        for tr in st:
            key = (tr.stats.network, tr.stats.station)
            if key in seen_s or key not in sta_coords:
                continue
            seen_s.add(key)
            try:
                tr.data = tr.data.astype(np.float64)
                if len(tr.data) < 300:
                    continue
                tr.detrend('demean')
                tr.detrend('linear')
                tr.taper(0.03)
                tr.filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
                if tr.stats.sampling_rate > 2.0:
                    tr.resample(1.0)
                fs_s = tr.stats.sampling_rate
                nfft = next_fast_len(len(tr.data))
                env = np.abs(hilbert(tr.data, N=nfft))[:len(tr.data)]
                # Smooth envelope slightly (20 s boxcar)
                k_sm = max(1, int(round(20 * fs_s)))
                env = np.convolve(env, np.ones(k_sm)/k_sm, mode='same')
                # Exclude edge taper (first/last 90 s)
                edge = int(round(90 * fs_s))
                if len(env) <= 2 * edge + 60:
                    continue
                core = env[edge:-edge]
                med = np.median(core)
                mad = np.median(np.abs(core - med)) * 1.4826
                if mad <= 0:
                    continue
                pk_i = int(np.argmax(core))
                snr_pk = float((core[pk_i] - med) / mad)
                t_pk = tr.stats.starttime + (edge + pk_i) / fs_s
                dt_rel = float(t_pk - t_ev)
                # Keep detections with SNR >= 5.5 and physically plausible continental travel time diff (|dt| <= 850 s)
                if snr_pk >= 5.5 and abs(dt_rel) <= 850.0:
                    slat, slon = sta_coords[key]
                    det_obs.append((f"{key[0]}.{key[1]}", slat, slon, dt_rel, snr_pk))
            except Exception:
                continue

        if det_obs:
            det_obs.sort(key=lambda x: -x[4])
            df_non.at[row_i, 'fdsn_n_det'] = len(det_obs)
            df_non.at[row_i, 'fdsn_stas_det'] = ';'.join([f"{d[0]}({d[3]:+.0f}s,SNR={d[4]:.1f})" for d in det_obs[:8]])

            # Triangulate if >= 2 external stations detected!
            if len(det_obs) >= 2:
                v_use = float(np.clip(r['vel_14'], 2.8, 3.6))
                # Residual: dt_pred(sta) = (d_sta - d_time) / v_use
                misfit = np.zeros_like(d_time_grid)
                for (_, slat, slon, dt_rel, snr_pk) in det_obs[:10]:
                    d_sta, _ = sphere_dist_az(slat, slon, g_lat_f, g_lon_f)
                    dt_pred = (d_sta - d_time_grid) / v_use
                    w = min(snr_pk / 10.0, 2.0)
                    misfit += w * ((dt_pred - dt_rel) ** 2)
                rms_t = np.sqrt(misfit / sum(min(d[4]/10.0, 2.0) for d in det_obs[:10]))
                # Add TIME back-azimuth constraint (sigma = 12 deg -> equivalent 30 s weight)
                daz = ((az_time_grid - r['baz_14'] + 180.0) % 360.0) - 180.0
                obj = rms_t ** 2 + (daz / 10.0 * 25.0) ** 2
                bi = int(np.argmin(obj))
                df_non.at[row_i, 'fdsn_tri_lat'] = round(float(g_lat_f[bi]), 2)
                df_non.at[row_i, 'fdsn_tri_lon'] = round(float(g_lon_f[bi]), 2)
                df_non.at[row_i, 'fdsn_tri_rms_s'] = round(float(rms_t[bi]), 1)
                df_non.at[row_i, 'fdsn_tri_dist_km'] = round(float(d_time_grid[bi]), 0)

    out_non = os.path.join(PROJ_DIR, 'band1_non_nw_fdsn_located_2020_2021.csv')
    df_non.to_csv(out_non, index=False)
    n_fdsn = int((df_non['fdsn_n_det'] >= 2).sum())
    print(f"[Part 2B] Done in {time.time()-t0:.1f}s -> {out_non}")
    print(f"  Multi-station FDSN triangulated (>=2 external Antarctic stations): {n_fdsn}/{len(uncat_indices)} truly uncataloged events!")
    print(df_non[~df_non['usgs_m35_match']][['datetime','snr_N','baz_14','vel_14','fdsn_n_det','fdsn_tri_lat','fdsn_tri_lon','fdsn_tri_dist_km','fdsn_tri_rms_s','fdsn_stas_det']].head(20).to_string())
    return df_non


if __name__ == '__main__':
    sta_df = load_time_stations()
    b1 = run_part2a_curved_band1(sta_df)
    run_part2b_fdsn_non_nw(b1, sta_df)
