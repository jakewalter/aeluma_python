#!/usr/bin/env python3
"""
Manuscript #2 — Phase 2, Task 1:
11-Year (2015-2025) Multi-Network Southern Ocean / Balleny Fracture Zone Slow-Transform Population Scan.

Strategy:
  1. Fetch USGS global catalog (M >= 4.8) for teleseism exclusion + full regional USGS catalog
     (M >= 3.5, lat -72..-50, lon 145..180 and -180..-145) for 2015-01-01 to 2025-12-31.
  2. Build 0.02-0.05 Hz LHZ templates at IU.SBA and IU.SNZO from BOTH:
       - 2021-11-25 18:47:45 UTC (Ms 4.17 slow transform earthquake, uncataloged)
       - 2020-07-14 01:42:05 UTC (USGS M 5.2 normal Balleny transform earthquake)
  3. Stream 11 years (2015-2025) of 1-Hz LHZ continuous data for IU.SBA and IU.SNZO in 60-day
     chunks (parallel threads, polite to IRIS) and run BOTH:
       (a) Dual-station template-matched filter (FFT NCC on SBA + SNZO with physical moveout
           dt = t_SNZO - t_SBA in [110, 340] s)
       (b) Dual-station 20-50 s Rayleigh envelope coincidence detector (catching any Balleny /
           Macquarie / western PAR event regardless of polarity/mechanism)
     while flagging any match to global USGS M >= 4.8 teleseisms or regional USGS M >= 3.5 events.
  4. For ALL top uncataloged candidates AND a rich calibration suite of USGS Balleny/PAR events
     (M 4.2-6.2), pull multi-network LH? (IU.SBA, IU.SNZO, G.DRV, II.TAU, IU.QSPA, IU.CASY)
     and BHZ (IU.SBA) to measure:
       - 2-path relocated (lat, lon, t0, MAD)
       - Multi-station median Ms (20 s)
       - Slow-Source Spectral Index SSI = log10(LP_um / P_HF_um) at IU.SBA (1-4 Hz P vs 20-50 s LP)
       - Independent source-duration metric R_spec = A(25-50 s) / A(10-20 s) at IU.SBA
       - Love/Rayleigh ratio T/Z at G.DRV & IU.SBA (distinguishing 4-lobed transform DC vs CSF)
  5. Save complete catalogs to scratch/ms2_phase2/task1_balleny_11yr/.
"""

import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from obspy import UTCDateTime, Stream
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from scipy.signal import hilbert, fftconvolve, find_peaks

warnings.filterwarnings('ignore')

OUT_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/ms2_phase2/task1_balleny_11yr'
os.makedirs(OUT_DIR, exist_ok=True)

START_YEAR = 2015
END_YEAR = 2025

# Backbone stations for continuous scan & 6-station relocation/mechanism confirmation
BACKBONE = [
    ('IU', 'SBA',  -77.8492,  166.7572),
    ('IU', 'SNZO', -41.3087,  174.7043),
    ('G',  'DRV',  -66.6650,  140.0020),
    ('II', 'TAU',  -42.9099,  147.3204),
    ('IU', 'QSPA', -89.9289,  144.4382),
    ('IU', 'CASY', -66.2792,  110.5364),
]

# Precomputed 2-path relocation grid covering Macquarie, Balleny FZ, and western PAR
LATS_G = np.arange(-72.0, -51.5, 0.5)
LONS_G = np.concatenate([np.arange(148.0, 180.0, 1.0), np.arange(-180.0, -155.0, 1.0)])
LG_LA, LG_LO = np.meshgrid(LATS_G, LONS_G, indexing='ij')
GLAT = LG_LA.ravel()
GLON = LG_LO.ravel()


def fetch_usgs_catalogs():
    """Fetch 2015-2025 regional Balleny/Macquarie/PAR USGS events and global M>=4.8 teleseisms."""
    reg_csv = os.path.join(OUT_DIR, 'usgs_regional_2015_2025.csv')
    glob_csv = os.path.join(OUT_DIR, 'usgs_global_m48_2015_2025.csv')
    if os.path.exists(reg_csv) and os.path.exists(glob_csv):
        return pd.read_csv(reg_csv), pd.read_csv(glob_csv)

    usgs = Client('USGS', timeout=60)
    reg_rows, glob_rows = [], []
    print("[1/5] Fetching 2015-2025 USGS regional & global catalogs...", flush=True)
    for yr in range(START_YEAR, END_YEAR + 1):
        t1 = UTCDateTime(f"{yr}-01-01T00:00:00")
        t2 = UTCDateTime(f"{yr}-12-31T23:59:59")
        # Regional east of dateline (145..180) and west of dateline (-180..-145)
        for lo1, lo2 in [(145, 180), (-180, -145)]:
            try:
                cat = usgs.get_events(starttime=t1, endtime=t2, minlatitude=-74, maxlatitude=-50,
                                      minlongitude=lo1, maxlongitude=lo2, minmagnitude=3.5)
                for ev in cat:
                    o = ev.preferred_origin() or ev.origins[0]
                    m = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
                    reg_rows.append({
                        'time': str(o.time), 'epoch': float(o.time.timestamp),
                        'lat': float(o.latitude), 'lon': float(o.longitude),
                        'depth_km': float(o.depth / 1000.0) if o.depth is not None else np.nan,
                        'mag': float(m.mag) if m else np.nan,
                        'mag_type': m.magnitude_type if m else '',
                        'desc': ev.event_descriptions[0].text if ev.event_descriptions else ''
                    })
            except Exception as e:
                if '204' not in str(e):
                    print(f"  USGS reg {yr} [{lo1},{lo2}]: {e}", flush=True)
        # Global M >= 4.8 for teleseism veto
        try:
            cat_g = usgs.get_events(starttime=t1, endtime=t2, minmagnitude=4.8)
            for ev in cat_g:
                o = ev.preferred_origin() or ev.origins[0]
                m = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
                glob_rows.append({
                    'time': str(o.time), 'epoch': float(o.time.timestamp),
                    'lat': float(o.latitude), 'lon': float(o.longitude),
                    'mag': float(m.mag) if m else np.nan,
                })
        except Exception as e:
            print(f"  USGS glob {yr}: {e}", flush=True)

    df_reg = pd.DataFrame(reg_rows).drop_duplicates(subset=['epoch']).sort_values('epoch').reset_index(drop=True)
    df_glob = pd.DataFrame(glob_rows).drop_duplicates(subset=['epoch']).sort_values('epoch').reset_index(drop=True)
    df_reg.to_csv(reg_csv, index=False)
    df_glob.to_csv(glob_csv, index=False)
    print(f"  Saved {len(df_reg)} regional (M>=3.5) and {len(df_glob)} global (M>=4.8) USGS events.", flush=True)
    return df_reg, df_glob


def get_clean_lhz(client, net, sta, t1, t2):
    """Fetch 1 Hz LHZ trace with best available location code (00, 10, '')."""
    for loc in ('00', '10', ''):
        try:
            st = client.get_waveforms(net, sta, loc, 'LHZ', t1, t2)
            if len(st) > 0:
                st.merge(method=1, fill_value=0.0)
                tr = st[0]
                if tr.stats.npts > 300:
                    tr.data = tr.data.astype(np.float64)
                    tr.detrend('demean')
                    if abs(tr.stats.sampling_rate - 1.0) > 0.01:
                        tr.interpolate(1.0)
                    return tr
        except Exception:
            continue
    return None


def build_templates():
    """Extract 180-s 0.02-0.05 Hz LHZ Rayleigh templates at IU.SBA and IU.SNZO."""
    iris = Client('IRIS', timeout=30)
    specs = [
        ('T_slow_20211125', UTCDateTime('2021-11-25T18:47:45'), -64.0, 169.0),
        ('T_norm_20200714', UTCDateTime('2020-07-14T01:42:05'), -62.14, 165.33),
    ]
    tmpls = {}
    for name, t0, ela, elo in specs:
        tmpls[name] = {}
        for net, sta, sla, slo, vel in [('IU', 'SBA', -77.8492, 166.7572, 3.55),
                                        ('IU', 'SNZO', -41.3087, 174.7043, 3.85)]:
            dk = gps2dist_azimuth(ela, elo, sla, slo)[0] / 1000.0
            t_arr = t0 + dk / vel
            tr = get_clean_lhz(iris, net, sta, t_arr - 240, t_arr + 300)
            tr.taper(0.05)
            tr.filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
            seg = tr.slice(t_arr - 60, t_arr + 120).data.copy()
            seg -= np.mean(seg)
            seg /= max(np.linalg.norm(seg), 1e-12)
            tmpls[name][sta] = {'wav': seg, 't_arr_rel': dk / vel}
    print("[2/5] Built 180-s 0.02-0.05 Hz LHZ templates at IU.SBA & IU.SNZO.", flush=True)
    return tmpls


def norm_xcorr(sig, tmpl):
    """Fast normalized cross-correlation (returns array aligned with template start index)."""
    m = len(tmpl)
    t_rev = tmpl[::-1]
    num = fftconvolve(sig, t_rev, mode='valid')
    cs = np.concatenate([[0.0], np.cumsum(sig)])
    cs2 = np.concatenate([[0.0], np.cumsum(sig * sig)])
    sum_x = cs[m:] - cs[:-m]
    sum_x2 = cs2[m:] - cs2[:-m]
    var_x = np.maximum(sum_x2 - (sum_x * sum_x) / m, 1e-18)
    ncc = num / np.sqrt(var_x)
    return np.nan_to_num(ncc, nan=0.0, posinf=0.0, neginf=0.0)


def process_chunk(chunk_idx, t1, t2, tmpls):
    """Download one 60-day chunk of IU.SBA & IU.SNZO LHZ and detect all Balleny/PAR Rayleigh coincidences."""
    iris = Client('IRIS', timeout=45)
    t_pad1 = t1 - 600
    t_pad2 = t2 + 600
    tr_sba = get_clean_lhz(iris, 'IU', 'SBA', t_pad1, t_pad2)
    tr_snz = get_clean_lhz(iris, 'IU', 'SNZO', t_pad1, t_pad2)
    if tr_sba is None or tr_snz is None:
        return []

    # Common 1-Hz grid over [t1, t2]
    n_pts = int(round(t2 - t1))
    if n_pts < 3600:
        return []

    def prep(tr):
        tr = tr.copy()
        tr.taper(0.002)
        tr.filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
        # Re-grid strictly onto [t1, t1 + n_pts - 1]
        arr = np.zeros(n_pts, dtype=np.float64)
        s0 = int(round(tr.stats.starttime - t1))
        d = tr.data
        i_src0 = max(0, -s0)
        i_dst0 = max(0, s0)
        ln = min(len(d) - i_src0, n_pts - i_dst0)
        if ln > 0:
            arr[i_dst0:i_dst0 + ln] = d[i_src0:i_src0 + ln]
        return arr

    x_sba = prep(tr_sba)
    x_snz = prep(tr_snz)
    if np.count_nonzero(x_sba) < 3600 or np.count_nonzero(x_snz) < 3600:
        return []

    # Compute envelopes & rolling robust noise scale (6-hr median MAD)
    e_sba = np.abs(hilbert(x_sba))
    e_snz = np.abs(hilbert(x_snz))

    def robust_snr(env):
        # Compute 1-hour block medians to handle seasonal storm noise cleanly!
        blk = 3600
        nb = max(1, len(env) // blk)
        meds = np.array([np.median(env[i * blk:(i + 1) * blk]) for i in range(nb)])
        # Smooth with 12-hr running median (so real events don't inflate noise)
        bg = pd.Series(meds).rolling(12, center=True, min_periods=1).median().to_numpy()
        bg_full = np.repeat(bg, blk)
        if len(bg_full) < len(env):
            bg_full = np.pad(bg_full, (0, len(env) - len(bg_full)), mode='edge')
        bg_full = np.maximum(bg_full[:len(env)], np.median(env[env > 0]) * 0.2 if np.any(env > 0) else 1.0)
        return env / (bg_full * 1.4826)

    snr_sba = robust_snr(e_sba)
    snr_snz = robust_snr(e_snz)

    # Compute dual-station NCC for both templates (shifted so index corresponds to peak arrival ~ +60 s from start)
    cc_slow_sba = norm_xcorr(x_sba, tmpls['T_slow_20211125']['SBA']['wav'])
    cc_slow_snz = norm_xcorr(x_snz, tmpls['T_slow_20211125']['SNZO']['wav'])
    cc_norm_sba = norm_xcorr(x_sba, tmpls['T_norm_20200714']['SBA']['wav'])
    cc_norm_snz = norm_xcorr(x_snz, tmpls['T_norm_20200714']['SNZO']['wav'])

    # Pad NCC arrays by +60 s at start so index i corresponds to wave arrival at t1 + i
    def align60(arr):
        out = np.zeros(n_pts, dtype=np.float64)
        ln = min(len(arr), n_pts - 60)
        if ln > 0:
            out[60:60 + ln] = arr[:ln]
        return out

    c1_sba, c1_snz = align60(cc_slow_sba), align60(cc_slow_snz)
    c2_sba, c2_snz = align60(cc_norm_sba), align60(cc_norm_snz)

    # Candidate triggers on IU.SBA: either SNR >= 7.0 OR |NCC| >= 0.48 (minimum 300 s separation)
    # Build composite detection score on SBA
    pks_env, _ = find_peaks(snr_sba, height=7.0, distance=300)
    pks_cc1, _ = find_peaks(np.abs(c1_sba), height=0.48, distance=300)
    pks_cc2, _ = find_peaks(np.abs(c2_sba), height=0.48, distance=300)
    all_pks = np.sort(np.unique(np.concatenate([pks_env, pks_cc1, pks_cc2])))

    # Deduplicate SBA peaks within 240 s (keep highest snr_sba)
    merged = []
    for p in all_pks:
        if not merged or (p - merged[-1]) > 240:
            merged.append(int(p))
        elif snr_sba[p] > snr_sba[merged[-1]]:
            merged[-1] = int(p)

    # Check IU.SNZO coincidence in Balleny / Macquarie / western PAR moveout window: dt in [+100, +350] s!
    dets = []
    for i_sba in merged:
        j0 = i_sba + 100
        j1 = min(n_pts - 1, i_sba + 350)
        if j1 <= j0 + 20:
            continue
        sub_snr = snr_snz[j0:j1]
        j_best_rel = int(np.argmax(sub_snr))
        snz_snr_pk = float(sub_snr[j_best_rel])
        dt_env = 100 + j_best_rel

        # Best template NCC in the moveout window (allowing both polarities)
        cc_slow_s = float(c1_sba[i_sba])
        cc_norm_s = float(c2_sba[i_sba])
        sub_c1 = c1_snz[j0:j1]
        sub_c2 = c2_snz[j0:j1]
        k1 = int(np.argmax(np.abs(sub_c1)))
        k2 = int(np.argmax(np.abs(sub_c2)))
        cc_slow_n = float(sub_c1[k1])
        cc_norm_n = float(sub_c2[k2])

        sba_snr_pk = float(snr_sba[i_sba])
        mean_cc_slow = 0.5 * (abs(cc_slow_s) + abs(cc_slow_n))
        mean_cc_norm = 0.5 * (abs(cc_norm_s) + abs(cc_norm_n))
        max_mean_cc = max(mean_cc_slow, mean_cc_norm)

        # Keep strong dual-station coincidences OR high dual-station template matches!
        keep = (
            (sba_snr_pk >= 7.5 and snz_snr_pk >= 7.5) or
            (max_mean_cc >= 0.52 and sba_snr_pk >= 5.0 and snz_snr_pk >= 5.0)
        )
        if not keep:
            continue

        # Also check that SNZO wasn't ALREADY roaring BEFORE SBA (teleseism from North/NW arrives at SNZO FIRST!)
        pre_snz = float(np.max(snr_snz[max(0, i_sba - 450):max(1, i_sba + 40)]))
        if pre_snz > snz_snr_pk * 0.90 and pre_snz > 10.0:
            continue

        t_sba_utc = t1 + i_sba
        dets.append({
            't_sba_utc': str(t_sba_utc),
            't_sba_epoch': float(t_sba_utc.timestamp),
            'dt_snzo_sba_s': int(dt_env),
            'snr_sba': round(sba_snr_pk, 2),
            'snr_snzo': round(snz_snr_pk, 2),
            'pre_snz_snr': round(pre_snz, 2),
            'cc_slow_sba': round(cc_slow_s, 3),
            'cc_slow_snz': round(cc_slow_n, 3),
            'cc_norm_sba': round(cc_norm_s, 3),
            'cc_norm_snz': round(cc_norm_n, 3),
            'max_mean_cc': round(max_mean_cc, 3),
        })
    return dets


def crossmatch_usgs(df_det, df_reg, df_glob):
    """Cross-match detections against regional (Balleny/Macquarie/PAR) and global USGS M>=4.8 catalogs."""
    reg_ep = df_reg['epoch'].to_numpy()
    glob_ep = df_glob['epoch'].to_numpy()

    match_class, usgs_time, usgs_mag, usgs_lat, usgs_lon, usgs_dt = [], [], [], [], [], []
    for _, r in df_det.iterrows():
        ts = r['t_sba_epoch']
        # 1. Check regional USGS catalog: origin should be 250-750 s BEFORE SBA arrival!
        dt_r = ts - reg_ep
        in_r = np.where((dt_r >= 150) & (dt_r <= 850))[0]
        if len(in_r) > 0:
            # Pick largest mag in window (or closest to 450 s)
            best = in_r[int(np.argmax(df_reg.iloc[in_r]['mag'].to_numpy()))]
            row = df_reg.iloc[best]
            match_class.append('USGS_REGIONAL')
            usgs_time.append(row['time']); usgs_mag.append(row['mag'])
            usgs_lat.append(row['lat']); usgs_lon.append(row['lon'])
            usgs_dt.append(round(float(ts - row['epoch']), 1))
            continue

        # 2. Check global USGS M >= 4.8 teleseisms: origin within [0, 4200] s before SBA arrival
        dt_g = ts - glob_ep
        in_g = np.where((dt_g >= 0) & (dt_g <= 4200))[0]
        matched_tele = False
        if len(in_g) > 0:
            for idx in in_g:
                row = df_glob.iloc[idx]
                dk_sba = gps2dist_azimuth(row['lat'], row['lon'], -77.8492, 166.7572)[0] / 1000.0
                # Expected Rayleigh travel time at 3.2-4.2 km/s
                t_min = dk_sba / 4.35 - 120
                t_max = dk_sba / 2.85 + 240
                if t_min <= (ts - row['epoch']) <= t_max:
                    match_class.append('USGS_TELESEISM')
                    usgs_time.append(row['time']); usgs_mag.append(row['mag'])
                    usgs_lat.append(row['lat']); usgs_lon.append(row['lon'])
                    usgs_dt.append(round(float(ts - row['epoch']), 1))
                    matched_tele = True
                    break
        if not matched_tele:
            match_class.append('UNCATALOGED')
            usgs_time.append(''); usgs_mag.append(np.nan)
            usgs_lat.append(np.nan); usgs_lon.append(np.nan); usgs_dt.append(np.nan)

    df_det['match_class'] = match_class
    df_det['usgs_time'] = usgs_time
    df_det['usgs_mag'] = usgs_mag
    df_det['usgs_lat'] = usgs_lat
    df_det['usgs_lon'] = usgs_lon
    df_det['usgs_dt_sba'] = usgs_dt
    return df_det


def verify_and_measure_event(ev_dict):
    """
    For one candidate (uncataloged OR USGS Balleny calibration quake):
      - Fetch 6-station LH? (IU.SBA, IU.SNZO, G.DRV, II.TAU, IU.QSPA, IU.CASY) + responses
      - Run 2-path L1 relocation (v_ant, v_oc) & reject remote teleseisms whose 6-station moveout fails
      - Compute multi-station Ms(20 s)
      - Compute Love/Rayleigh T/Z at G.DRV & IU.SBA
      - Fetch BHZ at IU.SBA & compute exact SSI = log10(LP_um / P_HF_um) AND R_spec = A(25-50s)/A(10-20s)!
    """
    iris = Client('IRIS', timeout=30)
    t_sba = UTCDateTime(ev_dict['t_sba_utc'])
    t_est0 = t_sba - 450.0  # approximate origin ~450 s before SBA Rayleigh

    obs = []
    sba_lhz = None
    drv_tz, sba_tz = np.nan, np.nan

    for net, sta, sla, slo in BACKBONE:
        try:
            st = None
            inv = None
            for loc in ('00', '10', ''):
                try:
                    st_try = iris.get_waveforms(net, sta, loc, 'LH?', t_est0 - 180, t_est0 + 1500)
                    if len(st_try) > 0:
                        inv = iris.get_stations(starttime=t_est0 - 180, endtime=t_est0 + 1500,
                                                network=net, station=sta, location=loc, channel='LH?', level='response')
                        st = st_try
                        break
                except Exception:
                    continue
            if st is None or inv is None:
                continue
            st.merge(method=1, fill_value=0.0)
            for tr in st:
                tr.data = tr.data.astype(np.float64)
                tr.detrend('demean')
                tr.taper(0.03)
            st.remove_response(inventory=inv, output='DISP', pre_filt=(0.008, 0.014, 0.4, 0.48))
            st_z = st.select(component='Z')
            if len(st_z) == 0:
                continue
            trz = st_z[0].copy()
            if sta == 'SBA':
                sba_lhz = trz.copy()

            trz_lp = trz.copy().filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
            # Search Rayleigh arrival window: [t_est0 + 120, t_est0 + 1150]
            sig = trz_lp.slice(t_est0 + 120, t_est0 + 1150)
            noi = trz_lp.slice(t_est0 - 160, t_est0 + 80)
            if sig.stats.npts < 100 or noi.stats.npts < 40:
                continue
            env = np.abs(hilbert(sig.data))
            ipk = int(np.argmax(env))
            t_pk = sig.stats.starttime + ipk / sig.stats.sampling_rate
            pk_um = float(np.max(np.abs(sig.data)) * 1e6)
            mad_um = float(np.median(np.abs(noi.data)) * 1.4826 * 1e6)
            snr = pk_um / max(mad_um, 1e-12)
            if snr < 5.0:
                continue

            # Measure horizontal amplitude too (for rough T/Z after locating)
            obs.append({
                'net': net, 'sta': sta, 'lat': sla, 'lon': slo,
                't_pk': float(t_pk.timestamp), 'snr': snr, 'az_um': pk_um,
                'st': st, 'inv': inv, 'trz_lp': trz_lp
            })
        except Exception:
            continue

    if len(obs) < 4:
        return None

    # 2-path L1 relocation over Macquarie/Balleny/PAR grid
    n_o = len(obs)
    d_mat = np.zeros((len(GLAT), n_o))
    is_oc = np.array([1 if o['lat'] > -62.0 else 0 for o in obs])
    t_obs = np.array([o['t_pk'] for o in obs])
    for j, o in enumerate(obs):
        # Fast spherical distance (accurate to <0.2%)
        la1, lo1 = np.radians(GLAT), np.radians(GLON)
        la2, lo2 = np.radians(o['lat']), np.radians(o['lon'])
        dl = la2 - la1; dlo = lo2 - lo1
        a = np.sin(dl / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo / 2) ** 2
        d_mat[:, j] = 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    best = (1e9, None)
    for v_ant in (3.40, 3.55, 3.70):
        for v_oc in (3.70, 3.85, 4.00):
            vel_v = np.where(is_oc == 1, v_oc, v_ant)
            tt = d_mat / vel_v[None, :]
            t0_mat = t_obs[None, :] - tt
            t0_med = np.median(t0_mat, axis=1)
            res = np.abs(t0_mat - t0_med[:, None])
            # L1 score (robust to 1 outlier)
            mad = np.median(res, axis=1)
            # Prefer more inliers <= 25 s, then smallest MAD
            inl = np.sum(res <= 25.0, axis=1)
            score = mad - 3.0 * inl
            ib = int(np.argmin(score))
            if score[ib] < best[0]:
                best = (score[ib], (float(GLAT[ib]), float(GLON[ib]), float(t0_med[ib]),
                                    v_ant, v_oc, float(mad[ib]), int(inl[ib]), res[ib]))

    elat, elon, et0, v_ant, v_oc, mad_s, n_inl, res_v = best[1]
    t0_utc = UTCDateTime(et0)

    # Check if location is NOT pinned to the grid boundary AND has tight multi-station L1 fit (MAD <= 18 s, >=4 inliers)
    on_edge = (elat <= -71.5 or elat >= -52.0 or (148.0 <= elon <= 148.5) or (-156.0 <= elon <= -155.0))
    if mad_s > 22.0 or n_inl < 4:
        return None

    # Compute Ms(20 s) across inlier stations + Love/Rayleigh T/Z at DRV & SBA
    ms_vals = []
    for j, o in enumerate(obs):
        if res_v[j] > 35.0:
            continue
        dk, az, baz = gps2dist_azimuth(elat, elon, o['lat'], o['lon'])
        dk_km = dk / 1000.0
        deg = dk_km / 111.195
        # Prague-Moscow 20-s Ms: log10(A_um / T) + 1.66*log10(deg) + 3.3
        tr20 = o['st'].select(component='Z')[0].copy().filter('bandpass', freqmin=1/24.0, freqmax=1/16.0, corners=4, zerophase=True)
        seg20 = tr20.slice(UTCDateTime(o['t_pk']) - 90, UTCDateTime(o['t_pk']) + 120)
        if seg20.stats.npts > 30:
            a20 = float(np.max(np.abs(seg20.data)) * 1e6)
            if a20 > 0 and deg > 2.0:
                ms_vals.append(np.log10(a20 / 20.0) + 1.66 * np.log10(deg) + 3.3)

        # Rotate horizontals for T/Z at DRV and SBA
        if o['sta'] in ('DRV', 'SBA'):
            try:
                st_r = o['st'].copy()
                st_r.rotate('->ZNE', inventory=o['inv'])
                st_r.rotate('NE->RT', back_azimuth=baz)
                tr_t = st_r.select(component='T')[0].filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
                seg_t = tr_t.slice(UTCDateTime(o['t_pk']) - 120, UTCDateTime(o['t_pk']) + 120)
                if seg_t.stats.npts > 30:
                    tz = float(np.max(np.abs(seg_t.data)) * 1e6) / max(o['az_um'], 1e-9)
                    if o['sta'] == 'DRV': drv_tz = round(tz, 2)
                    if o['sta'] == 'SBA': sba_tz = round(tz, 2)
            except Exception:
                pass

    ms_med = float(np.median(ms_vals)) if ms_vals else np.nan

    # Measure R_spec = A(25-50 s) / A(10-20 s) on IU.SBA LHZ
    r_spec_sba = np.nan
    if sba_lhz is not None:
        dk_sba = gps2dist_azimuth(elat, elon, -77.8492, 166.7572)[0] / 1000.0
        t_sba_arr = t0_utc + dk_sba / v_ant
        b25 = sba_lhz.copy().filter('bandpass', freqmin=0.02, freqmax=0.04, corners=4, zerophase=True).slice(t_sba_arr - 120, t_sba_arr + 150)
        b10 = sba_lhz.copy().filter('bandpass', freqmin=0.05, freqmax=0.10, corners=4, zerophase=True).slice(t_sba_arr - 120, t_sba_arr + 150)
        if b25.stats.npts > 30 and b10.stats.npts > 30:
            a25 = float(np.max(np.abs(b25.data)) * 1e6)
            a10 = float(np.max(np.abs(b10.data)) * 1e6)
            if a10 > 0:
                r_spec_sba = round(a25 / a10, 3)

    # Measure exact broadband SSI = log10(LP_um / P_HF_um) on IU.SBA BHZ!
    p_hf_um, p_hf_snr, lp_um_sba, lp_snr_sba, ssi_sba = np.nan, np.nan, np.nan, np.nan, np.nan
    dk_sba = gps2dist_azimuth(elat, elon, -77.8492, 166.7572)[0] / 1000.0
    tp_sba = dk_sba / 8.0
    tr_sba = dk_sba / v_ant
    for loc in ('00', '10', ''):
        try:
            st_b = iris.get_waveforms('IU', 'SBA', loc, 'BHZ', t0_utc - 120, t0_utc + tr_sba + 240)
            if len(st_b) == 0:
                continue
            inv_b = iris.get_stations(starttime=t0_utc - 120, endtime=t0_utc + tr_sba + 240,
                                      network='IU', station='SBA', location=loc, channel='BHZ', level='response')
            st_b.merge(method=1, fill_value=0.0)
            trb = st_b[0]; trb.data = trb.data.astype(np.float64); trb.detrend('demean'); trb.taper(0.02)
            trb.remove_response(inventory=inv_b, output='DISP', pre_filt=(0.01, 0.018, 6.0, 8.0))
            tr_hf = trb.copy().filter('bandpass', freqmin=1.0, freqmax=4.0, corners=4, zerophase=True)
            tr_lp = trb.copy().filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)

            s_hf = tr_hf.slice(t0_utc + tp_sba - 35, t0_utc + tp_sba + 95).data
            n_hf = tr_hf.slice(t0_utc - 100, t0_utc + tp_sba - 45).data
            s_lp = tr_lp.slice(t0_utc + tr_sba - 120, t0_utc + tr_sba + 160).data
            n_lp = tr_lp.slice(t0_utc - 100, t0_utc + tp_sba - 45).data
            if len(s_hf) > 40 and len(n_hf) > 40 and len(s_lp) > 40:
                p_hf_um = float(np.max(np.abs(s_hf)) * 1e6)
                p_hf_snr = p_hf_um / max(float(np.median(np.abs(n_hf)) * 1.4826 * 1e6), 1e-12)
                lp_um_sba = float(np.max(np.abs(s_lp)) * 1e6)
                lp_snr_sba = lp_um_sba / max(float(np.median(np.abs(n_lp)) * 1.4826 * 1e6), 1e-12)
                ssi_sba = round(float(np.log10(max(lp_um_sba, 1e-9) / max(p_hf_um, 1e-9))), 3)
            break
        except Exception:
            continue

    res = dict(ev_dict)
    res.update({
        'reloc_t0': str(t0_utc),
        'reloc_lat': round(elat, 2),
        'reloc_lon': round(elon, 2),
        'v_ant': v_ant, 'v_oc': v_oc,
        'mad_s': round(mad_s, 2),
        'n_sta': n_o, 'n_inliers': n_inl,
        'on_edge': bool(on_edge),
        'Ms_20': round(ms_med, 2) if np.isfinite(ms_med) else np.nan,
        'dist_sba_km': round(dk_sba, 0),
        'P_HF_um_SBA': round(p_hf_um, 5) if np.isfinite(p_hf_um) else np.nan,
        'P_HF_snr_SBA': round(p_hf_snr, 1) if np.isfinite(p_hf_snr) else np.nan,
        'LP_um_SBA': round(lp_um_sba, 4) if np.isfinite(lp_um_sba) else np.nan,
        'LP_snr_SBA': round(lp_snr_sba, 1) if np.isfinite(lp_snr_sba) else np.nan,
        'SSI_SBA': ssi_sba,
        'R_spec_25_50_over_10_20': r_spec_sba,
        'TZ_DRV': drv_tz,
        'TZ_SBA': sba_tz,
    })
    return res


def main():
    t_start = time.time()
    df_reg, df_glob = fetch_usgs_catalogs()
    tmpls = build_templates()

    # Step 3: 11-year continuous scan in 60-day chunks (67 chunks across 2015-2025)
    raw_csv = os.path.join(OUT_DIR, 'raw_dualstation_detections_2015_2025.csv')
    if os.path.exists(raw_csv):
        df_det = pd.read_csv(raw_csv)
        print(f"[3/5] Loaded cached {len(df_det)} raw detections from {raw_csv}", flush=True)
    else:
        chunks = []
        t_cur = UTCDateTime(f"{START_YEAR}-01-01T00:00:00")
        t_end = UTCDateTime(f"{END_YEAR}-12-31T23:59:59")
        idx = 0
        while t_cur < t_end:
            t_nxt = min(t_cur + 60 * 86400, t_end)
            chunks.append((idx, t_cur, t_nxt))
            t_cur = t_nxt
            idx += 1

        print(f"[3/5] Scanning {len(chunks)} 60-day chunks (2015-2025) on IU.SBA + IU.SNZO (4 threads)...", flush=True)
        all_dets = []
        done = 0
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(process_chunk, ci, a, b, tmpls): (ci, a) for ci, a, b in chunks}
            for f in as_completed(futs):
                done += 1
                try:
                    ds = f.result()
                    all_dets.extend(ds)
                except Exception as e:
                    print(f"  Chunk err {futs[f]}: {e}", flush=True)
                if done % 10 == 0 or done == len(chunks):
                    print(f"  Progress: {done}/{len(chunks)} chunks | {len(all_dets)} coincidences ({time.time()-t_start:.0f}s)", flush=True)

        df_det = pd.DataFrame(all_dets).sort_values('t_sba_epoch').reset_index(drop=True)
        # Deduplicate across chunk boundaries (within 180 s)
        keep_idx = []
        last_ep = -1e9
        for i, r in df_det.iterrows():
            if r['t_sba_epoch'] - last_ep > 180.0:
                keep_idx.append(i); last_ep = r['t_sba_epoch']
        df_det = df_det.iloc[keep_idx].reset_index(drop=True)
        df_det = crossmatch_usgs(df_det, df_reg, df_glob)
        df_det.to_csv(raw_csv, index=False)
        print(f"  Saved {len(df_det)} raw coincidences! Breakdown:", flush=True)
        print(df_det['match_class'].value_counts().to_string(), flush=True)

    # Step 4: Select top UNCATALOGED candidates + rich USGS Balleny/PAR calibration set for full 6-station verification & SSI!
    uncat = df_det[df_det['match_class'] == 'UNCATALOGED'].copy()
    # Rank uncataloged by combined template CC & dual-station SNR
    uncat['rank_score'] = uncat['max_mean_cc'] * 20.0 + np.minimum(uncat['snr_sba'], uncat['snr_snzo'])
    uncat_top = uncat.sort_values('rank_score', ascending=False).head(80)

    # Also take up to 50 USGS_REGIONAL events spanning the Balleny FZ & Macquarie/PAR for direct SSI calibration!
    reg_m = df_det[df_det['match_class'] == 'USGS_REGIONAL'].copy()
    # Prioritize Balleny FZ (-68..-59, 155..178) plus diverse magnitudes
    in_bal = (reg_m['usgs_lat'] >= -68) & (reg_m['usgs_lat'] <= -59) & (reg_m['usgs_lon'] >= 155) & (reg_m['usgs_lon'] <= 178)
    reg_sel = pd.concat([
        reg_m[in_bal].sort_values('usgs_mag', ascending=False).head(45),
        reg_m[~in_bal].sort_values('usgs_mag', ascending=False).head(15)
    ]).drop_duplicates(subset=['t_sba_epoch'])

    todo = pd.concat([uncat_top, reg_sel], ignore_index=True)
    print(f"\n[4/5] Verifying {len(uncat_top)} top UNCATALOGED + {len(reg_sel)} USGS_REGIONAL events on 6 stations + IU.SBA BHZ SSI...", flush=True)

    verified = []
    done = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(verify_and_measure_event, row.to_dict()) for _, row in todo.iterrows()]
        for f in as_completed(futs):
            done += 1
            try:
                res = f.result()
                if res is not None:
                    verified.append(res)
            except Exception as e:
                pass
            if done % 20 == 0 or done == len(todo):
                print(f"  Verified {done}/{len(todo)} -> {len(verified)} tightly located ({time.time()-t_start:.0f}s)", flush=True)

    df_ver = pd.DataFrame(verified)
    if len(df_ver) > 0:
        # Second-pass check against USGS regional catalog using the EXACT relocated t0 (catches any USGS M>=3.5 with weird moveout)
        reg_ep = df_reg['epoch'].to_numpy()
        for i, r in df_ver.iterrows():
            if r['match_class'] == 'UNCATALOGED':
                t0e = float(UTCDateTime(r['reloc_t0']).timestamp)
                dt_min = np.min(np.abs(reg_ep - t0e))
                if dt_min < 120.0:
                    j = int(np.argmin(np.abs(reg_ep - t0e)))
                    df_ver.at[i, 'match_class'] = 'USGS_REGIONAL'
                    df_ver.at[i, 'usgs_time'] = df_reg.iloc[j]['time']
                    df_ver.at[i, 'usgs_mag'] = df_reg.iloc[j]['mag']
                    df_ver.at[i, 'usgs_lat'] = df_reg.iloc[j]['lat']
                    df_ver.at[i, 'usgs_lon'] = df_reg.iloc[j]['lon']

        df_ver = df_ver.sort_values('SSI_SBA', ascending=False).reset_index(drop=True)
        out_csv = os.path.join(OUT_DIR, 'balleny_11yr_verified_ssi_catalog.csv')
        df_ver.to_csv(out_csv, index=False)

        print(f"\n[5/5] TASK 1 COMPLETE ({time.time()-t_start:.0f}s)! Saved {len(df_ver)} verified events to {out_csv}", flush=True)
        print("\nClass breakdown (verified, MAD <= 22s, >=4 inliers):")
        print(df_ver['match_class'].value_counts().to_string())
        print("\nTop 25 highest-SSI events (Slow-Rupture Transform Population!):")
        cols = ['reloc_t0', 'match_class', 'reloc_lat', 'reloc_lon', 'mad_s', 'n_inliers', 'Ms_20',
                'usgs_mag', 'P_HF_snr_SBA', 'LP_snr_SBA', 'SSI_SBA', 'R_spec_25_50_over_10_20', 'TZ_DRV', 'TZ_SBA']
        print(df_ver[cols].head(25).to_string(index=False))
        print("\nSummary SSI statistics by class (excluding edge-pinned):")
        clean = df_ver[~df_ver['on_edge']]
        print(clean.groupby('match_class')[['Ms_20', 'SSI_SBA', 'R_spec_25_50_over_10_20', 'P_HF_snr_SBA']].median().to_string())
    else:
        print("No verified events found!", flush=True)


if __name__ == '__main__':
    main()
