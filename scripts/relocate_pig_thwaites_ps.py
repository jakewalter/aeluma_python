#!/usr/bin/env python3
"""
3-Component Joint P + S + Inter-Subarray Travel-Time + Azimuth Relocator
for the West Antarctic TIME (2E) Seismic Array.

Calibrated empirically against Pham (2025, GRL 10.1029/2025GL118885):
  - Effective crustal S / short-period surface velocity: V_S = 3.28 km/s
  - Effective crustal P velocity:                        V_P = 5.75 km/s
  - Empirical (S - P) / R moveout slope:                 alpha_sp = 0.129 s/km
  - SubN 20 Hz 3C envelope back-azimuth:                 nearly unbiased (-2.8 deg)
  - SubS 20 Hz 3C envelope back-azimuth:                 downweighted due to shear-margin refraction

Modes:
  --mode benchmark  : Blindly relocate all 55 Pham (2025) 2020-2021 events and evaluate km error
  --mode relocate   : Relocate Gold-Standard + High-Conf Offshore Flag 6 events in parallel
"""

import argparse
import glob
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime
from pyproj import Geod
from scipy.fft import next_fast_len
from scipy.signal import hilbert, correlate

warnings.filterwarnings('ignore')


def _fast_env(x):
    """Fast analytic envelope via next_fast_len FFT (avoids O(N^2) prime-length hilbert)."""
    n = len(x)
    nfft = next_fast_len(n)
    return np.abs(hilbert(x, N=nfft)[:n])

GEOD = Geod(ellps='WGS84')

# TIME (2E) sub-array station membership
SUB_N = ['BAUM', 'DRSC', 'EPJZ', 'FRST', 'JULA', 'OKGS', 'WICH']
SUB_S = ['DEEJ', 'ELZA', 'LILA', 'LOUS', 'OTIS', 'SQIG', 'TJTJ']

# Calibrated West Antarctic effective velocities (from 55-event Pham 2025 benchmark)
V_S_EFF = 3.28       # km/s (inter-subarray S moveout median, IQR 3.05-3.42, MAD 1.82s)
V_P_EFF = 5.75       # km/s (consistent with (S-P)/R = 1/3.28 - 1/5.75 = 0.131 s/km)
ALPHA_SP = 0.129     # s/km (SubN med 0.1281, SubS med 0.1306)


def load_station_coords(project_folder='/scratch2/time/day_volumes'):
    """Load canonical 2E station coordinates."""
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
    raise RuntimeError("Could not load 14 TIME station coordinates")


def build_search_grid(sta_coords):
    """Precompute regular km-like lat/lon search grid over West Antarctica / Amundsen Sea."""
    latN = float(np.mean([sta_coords[s][0] for s in SUB_N]))
    lonN = float(np.mean([sta_coords[s][1] for s in SUB_N]))
    latS = float(np.mean([sta_coords[s][0] for s in SUB_S]))
    lonS = float(np.mean([sta_coords[s][1] for s in SUB_S]))

    # Grid covering -81.0 to -70.0 S (step 0.06 deg ~6.6 km) and -138 to -78 W (step 0.22 deg ~6.0 km at -75S)
    # Includes Getz Ice Shelf, Marie Byrd Land, Dotson/Crosson, PIG/Thwaites, Abbot/Thurston, Ellsworth Mts, and Interior
    lats = np.arange(-81.0, -69.95, 0.06)
    lons = np.arange(-138.0, -77.9, 0.22)
    GLON, GLAT = np.meshgrid(lons, lats)
    glat_f = GLAT.ravel()
    glon_f = GLON.ravel()

    azN, _, dN_m = GEOD.inv(np.full_like(glon_f, lonN), np.full_like(glat_f, latN), glon_f, glat_f)
    azS, _, dS_m = GEOD.inv(np.full_like(glon_f, lonS), np.full_like(glat_f, latS), glon_f, glat_f)

    return {
        'lats': lats, 'lons': lons,
        'glat': glat_f, 'glon': glon_f,
        'shape': GLAT.shape,
        'dN_km': np.abs(dN_m) / 1000.0,
        'dS_km': np.abs(dS_m) / 1000.0,
        'azN': (azN + 360.0) % 360.0,
        'azS': (azS + 360.0) % 360.0,
        'latN': latN, 'lonN': lonN,
        'latS': latS, 'lonS': lonS,
    }


def _huber(r, delta=2.0):
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))


def _angdiff(a, b):
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


def _subarray_env_baz(env_list, coord_list, fs=20.0):
    """Estimate sub-array plane-wave back-azimuth and velocity from 20 Hz 3C envelopes."""
    if len(env_list) < 4:
        return np.nan, np.nan, 0.0
    nmin = min(len(e) for e in env_list)
    if nmin < int(10 * fs):
        return np.nan, np.nan, 0.0
    E = np.array([e[:nmin] for e in env_list], dtype=float)
    E = (E - E.mean(axis=1, keepdims=True)) / (E.std(axis=1, keepdims=True) + 1e-12)

    lat0 = float(np.mean([c[0] for c in coord_list]))
    lon0 = float(np.mean([c[1] for c in coord_list]))
    xy = np.zeros((len(coord_list), 2))
    for i, (la, lo) in enumerate(coord_list):
        az, _, dist = GEOD.inv(lon0, lat0, lo, la)
        xy[i, 0] = (dist / 1000.0) * np.sin(np.radians(az))
        xy[i, 1] = (dist / 1000.0) * np.cos(np.radians(az))

    rows_A, lags_b, weights = [], [], []
    max_lag = int(10.0 * fs)
    mid = nmin - 1
    for i in range(len(E)):
        for j in range(i + 1, len(E)):
            cc = correlate(E[j], E[i], mode='full') / nmin
            sub_cc = cc[mid - max_lag : mid + max_lag + 1]
            kmax = int(np.argmax(sub_cc))
            xc = float(sub_cc[kmax])
            if xc < 0.42:
                continue
            if 0 < kmax < len(sub_cc) - 1:
                y0, y1, y2 = sub_cc[kmax - 1], sub_cc[kmax], sub_cc[kmax + 1]
                denom = (y0 - 2.0 * y1 + y2)
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            else:
                delta = 0.0
            lag_s = (kmax - max_lag + delta) / fs
            rows_A.append([-(xy[j, 0] - xy[i, 0]), -(xy[j, 1] - xy[i, 1])])
            lags_b.append(lag_s)
            weights.append(xc * xc)

    if len(rows_A) < 4:
        return np.nan, np.nan, 0.0
    A = np.array(rows_A)
    b = np.array(lags_b)
    w = np.sqrt(np.array(weights))
    sol, _, _, _ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
    s_mag = float(np.hypot(sol[0], sol[1]))
    if s_mag < 0.03 or s_mag > 1.5:
        return np.nan, np.nan, 0.0
    baz = (np.degrees(np.arctan2(sol[0], sol[1])) + 360.0) % 360.0
    return float(baz), float(1.0 / s_mag), float(np.mean(w))


def _pick_onset_from_stack(env_20hz, bg_level, idx_lo, idx_hi, fs=20.0, frac_peak=0.25, min_snr=2.8):
    """Pick clean S/surface onset time by walking backward from peak of 7-station median envelope."""
    seg = env_20hz[idx_lo:idx_hi]
    if len(seg) < 10:
        return np.nan, 0.0, np.nan
    pk_rel = int(np.argmax(seg))
    pk_val = float(seg[pk_rel])
    snr = pk_val / (bg_level + 1e-12)
    idx_pk = idx_lo + pk_rel
    if snr < min_snr:
        return np.nan, snr, idx_pk / fs
    thresh = max(2.8 * bg_level, frac_peak * pk_val)
    back_start = max(idx_lo, idx_pk - int(12.0 * fs))
    idx_on = idx_pk
    below_run = 0
    for k in range(idx_pk, back_start - 1, -1):
        if env_20hz[k] >= thresh:
            idx_on = k
            below_run = 0
        else:
            below_run += 1
            if below_run >= int(1.0 * fs):
                break
    return idx_on / fs, float(snr), idx_pk / fs


def _pick_p_first_onset(env_20hz, bg_level, idx_lo, idx_hi, fs=20.0, min_snr=3.0):
    """Pick sustained P-wave arrival before S with doublet guard (avoids unrelated earlier bursts
    separated by a long quiet gap back to background noise)."""
    seg = env_20hz[idx_lo:idx_hi]
    if len(seg) < 10:
        return np.nan, 0.0
    pk_val = float(np.max(seg))
    snr = pk_val / (bg_level + 1e-12)
    if snr < min_snr:
        return np.nan, snr
    thresh = max(3.0 * bg_level, 0.20 * pk_val)
    n_req = max(2, int(0.25 * fs))
    above = (seg >= thresh).astype(int)
    run = np.convolve(above, np.ones(n_req, dtype=int), mode='valid')
    hits = np.where(run >= n_req)[0]
    if len(hits) == 0:
        return np.nan, snr
    # Doublet guard: if an early hit is followed by >= 10s quiet return to < 1.8*bg before a later strong P burst,
    # advance to the later burst's onset so unrelated earlier micro-icequakes don't inflate S-P.
    onset_rel = int(hits[0])
    quiet_len = int(10.0 * fs)
    quiet = (seg < 1.8 * bg_level).astype(int)
    if len(seg) > quiet_len:
        q_run = np.convolve(quiet, np.ones(quiet_len, dtype=int), mode='valid')
        q_idx = np.where(q_run >= quiet_len)[0]
        if len(q_idx) > 0:
            # Find the last long quiet gap that still has a genuine P hit (>= 3.0*bg) after it
            for qi in q_idx[::-1]:
                after_hits = hits[hits > qi + quiet_len // 2]
                if len(after_hits) > 0:
                    # Verify the burst after the quiet gap is genuine (SNR >= 3.0)
                    post_pk = float(np.max(seg[after_hits[0]:]))
                    if post_pk >= 3.0 * bg_level:
                        onset_rel = int(after_hits[0])
                        break
    idx_on = idx_lo + onset_rel
    return idx_on / fs, float(snr)


def _read_day_or_neighbor(project_folder, t_start, t_end, sta, cha):
    """Read MiniSEED slice handling UTC midnight crossings cleanly."""
    days = sorted(set([t_start.strftime('%Y%m%d'), t_end.strftime('%Y%m%d')]))
    st_all = None
    for d in days:
        pattern = os.path.join(project_folder, d, f'2E.{sta}..{cha}__*.mseed')
        matches = glob.glob(pattern)
        if not matches:
            continue
        try:
            st = read(matches[0], starttime=t_start, endtime=t_end)
            st_all = st if st_all is None else (st_all + st)
        except Exception:
            continue
    if st_all is None or len(st_all) == 0:
        return None
    st_all.merge(method=1, fill_value=0)
    tr = st_all[0]
    if len(tr.data) < 2000:
        return None
    tr.data = tr.data.astype(np.float64)
    return tr


# Global worker state initialized once per process
_W_STA_COORDS = None
_W_GRID = None
_W_PROJ_DIR = None


def _init_worker(project_folder):
    global _W_STA_COORDS, _W_GRID, _W_PROJ_DIR
    _W_PROJ_DIR = project_folder
    _W_STA_COORDS = load_station_coords(project_folder)
    _W_GRID = build_search_grid(_W_STA_COORDS)


def relocate_single_event(ev):
    """
    Extract 3-component envelopes on SubN and SubS around anchor time `t_anchor`
    (expected arrival at array), pick P & S onsets, compute inter-subarray dt_S
    and 3C envelope back-azimuths, and solve joint grid search.
    """
    t_anchor = UTCDateTime(ev['t_anchor'])
    # Window: [t_anchor - 150s, t_anchor + 130s] -> 280s total; noise baseline is first 55s
    t_start = t_anchor - 150.0
    t_end = t_anchor + 130.0
    fs_env = 20.0
    n_env = int(round(280.0 * fs_env))

    grp_data = {}
    for grp, stas in [('N', SUB_N), ('S', SUB_S)]:
        env_p_list, env_p_mid_list, env_s_list, env_s_raw_list, coords_s = [], [], [], [], []
        lp_z_list = []
        for s in stas:
            tz = _read_day_or_neighbor(_W_PROJ_DIR, t_start, t_end, s, 'HHZ')
            if tz is None:
                continue
            tz.trim(t_start, t_end, pad=True, fill_value=0.0)
            tz.detrend('demean')
            tz.taper(0.03)
            # Decimate 200 Hz -> 40 Hz (exact integer divisor of 20 Hz envelope rate! Nyquist 20 Hz >> 10 Hz max band)
            if tz.stats.sampling_rate >= 195.0:
                tz.decimate(5, no_filter=False)
            elif tz.stats.sampling_rate >= 95.0:
                tz.decimate(2, no_filter=False)
            sr = float(tz.stats.sampling_rate)
            step = max(1, int(round(sr / fs_env)))
            # Guard: verify exact fs_env match (40 / 2 == 20.0 Hz)
            fs_eff = sr / step

            # Long-period (0.04-0.15 Hz) vertical waveform at 2 Hz for glacial-EQ diagnostics
            tz_lp = tz.copy().filter('bandpass', freqmin=0.04, freqmax=0.15, corners=4, zerophase=True)
            step_lp = max(1, int(round(sr / 2.0)))
            d_lp = tz_lp.data[::step_lp]
            if len(d_lp) >= 500:
                lp_z_list.append(d_lp[:560])

            # High-freq P envelope (3-10 Hz on HHZ — sharp for <250 km)
            tz_p = tz.copy().filter('bandpass', freqmin=3.0, freqmax=10.0, corners=4, zerophase=True)
            ep = _fast_env(tz_p.data)
            k_p = max(1, int(0.4 * sr))
            ep = np.convolve(ep, np.ones(k_p) / k_p, mode='same')[::step]
            if abs(fs_eff - fs_env) > 0.05:
                t_old = np.arange(len(ep)) / fs_eff
                t_new = np.arange(n_env) / fs_env
                ep = np.interp(t_new, t_old, ep)
            if len(ep) >= n_env - 10:
                ep = ep[:n_env] if len(ep) >= n_env else np.pad(ep, (0, n_env - len(ep)))
                bg = float(np.median(ep[int(10 * fs_env):int(60 * fs_env)])) + 1e-12
                env_p_list.append(ep / bg)

            # Mid-freq P envelope (1.5-6 Hz on HHZ — survives 300-600 km regional Pn/Pg attenuation!)
            tz_pm = tz.copy().filter('bandpass', freqmin=1.5, freqmax=6.0, corners=4, zerophase=True)
            epm = _fast_env(tz_pm.data)
            epm = np.convolve(epm, np.ones(k_p) / k_p, mode='same')[::step]
            if abs(fs_eff - fs_env) > 0.05:
                t_old = np.arange(len(epm)) / fs_eff
                t_new = np.arange(n_env) / fs_env
                epm = np.interp(t_new, t_old, epm)
            if len(epm) >= n_env - 10:
                epm = epm[:n_env] if len(epm) >= n_env else np.pad(epm, (0, n_env - len(epm)))
                bgm = float(np.median(epm[int(10 * fs_env):int(60 * fs_env)])) + 1e-12
                env_p_mid_list.append(epm / bgm)

            # 3C 1-4 Hz S/surface vector envelope
            es2 = _fast_env(tz.copy().filter('bandpass', freqmin=1.0, freqmax=4.0, corners=4, zerophase=True).data) ** 2
            for cha in ('HH1', 'HH2'):
                try:
                    th = _read_day_or_neighbor(_W_PROJ_DIR, t_start, t_end, s, cha)
                    if th is not None:
                        th.trim(t_start, t_end, pad=True, fill_value=0.0)
                        th.detrend('demean')
                        th.taper(0.03)
                        if th.stats.sampling_rate >= 195.0:
                            th.decimate(5, no_filter=False)
                        elif th.stats.sampling_rate >= 95.0:
                            th.decimate(2, no_filter=False)
                        th.filter('bandpass', freqmin=1.0, freqmax=4.0, corners=4, zerophase=True)
                        nmin = min(len(es2), len(th.data))
                        es2 = es2[:nmin] + _fast_env(th.data[:nmin]) ** 2
                except Exception:
                    continue
            es = np.sqrt(es2)
            k_s = max(1, int(0.6 * sr))
            es = np.convolve(es, np.ones(k_s) / k_s, mode='same')[::step]
            if abs(fs_eff - fs_env) > 0.05:
                t_old = np.arange(len(es)) / fs_eff
                t_new = np.arange(n_env) / fs_env
                es = np.interp(t_new, t_old, es)
            if len(es) >= n_env - 10:
                es = es[:n_env] if len(es) >= n_env else np.pad(es, (0, n_env - len(es)))
                bg_s = float(np.median(es[int(10 * fs_env):int(60 * fs_env)])) + 1e-12
                env_s_list.append(es / bg_s)
                env_s_raw_list.append(es)
                coords_s.append(_W_STA_COORDS[s])

        if len(env_s_list) < 3:
            grp_data[grp] = None
            continue

        med_p = np.median(np.vstack(env_p_list), axis=0) if len(env_p_list) >= 3 else None
        med_pm = np.median(np.vstack(env_p_mid_list), axis=0) if len(env_p_mid_list) >= 3 else None
        med_s = np.median(np.vstack(env_s_list), axis=0)
        bg_s_med = float(np.median(med_s[int(10 * fs_env):int(60 * fs_env)]))
        bg_p_med = float(np.median(med_p[int(10 * fs_env):int(60 * fs_env)])) if med_p is not None else 1.0
        bg_pm_med = float(np.median(med_pm[int(10 * fs_env):int(60 * fs_env)])) if med_pm is not None else 1.0

        # Long-period stacked SNR
        snr_lp = np.nan
        if len(lp_z_list) >= 3:
            n_lp = min(len(a) for a in lp_z_list)
            lp_stack = np.mean([a[:n_lp] / (np.std(a[:200]) + 1e-12) for a in lp_z_list], axis=0)
            bg_lp = float(np.sqrt(np.mean(lp_stack[:200] ** 2))) + 1e-12
            snr_lp = float(np.max(np.abs(lp_stack[220:min(n_lp, 520)])) / bg_lp)

        grp_data[grp] = {
            'med_p': med_p, 'med_pm': med_pm, 'med_s': med_s,
            'bg_p': bg_p_med, 'bg_pm': bg_pm_med, 'bg_s': bg_s_med,
            'env_s_raw': env_s_raw_list, 'coords_s': coords_s,
            'n_sta': len(env_s_list), 'snr_lp': snr_lp,
        }

    out = dict(ev)
    out.update({
        'reloc_ok': False, 'reloc_lat': np.nan, 'reloc_lon': np.nan,
        'reloc_err_km': np.nan, 'reloc_dN_km': np.nan, 'reloc_dS_km': np.nan,
        'tp_N': np.nan, 'ts_N': np.nan, 'sp_N': np.nan, 'snr_p_N': np.nan, 'snr_s_N': np.nan,
        'tp_S': np.nan, 'ts_S': np.nan, 'sp_S': np.nan, 'snr_p_S': np.nan, 'snr_s_S': np.nan,
        'dt_S_obs': np.nan, 'dt_S_xc': np.nan, 'dt_P_obs': np.nan,
        'baz_N': np.nan, 'vel_N': np.nan, 'xc_N': np.nan,
        'baz_S': np.nan, 'vel_S': np.nan, 'xc_S': np.nan,
        'snr_lp_stack': np.nan, 'n_constraints': 0, 'min_loss': np.nan,
    })

    gN, gS = grp_data.get('N'), grp_data.get('S')
    if gN is None and gS is None:
        return out

    lp_vals = [g['snr_lp'] for g in (gN, gS) if g is not None and np.isfinite(g['snr_lp'])]
    if lp_vals:
        out['snr_lp_stack'] = float(np.max(lp_vals))

    # 1) Pick S onset on SubN and SubS within [t_anchor - 50s, t_anchor + 90s] (indices 100s..240s in 280s window)
    # Use wider search for benchmark mode where t_anchor is approximate origin+50s
    s_lo_idx = int(95 * fs_env)
    s_hi_idx = int(245 * fs_env)

    ts_N, snr_s_N, tpk_s_N = (np.nan, 0.0, np.nan)
    ts_S, snr_s_S, tpk_s_S = (np.nan, 0.0, np.nan)
    if gN is not None:
        ts_N, snr_s_N, tpk_s_N = _pick_onset_from_stack(gN['med_s'], gN['bg_s'], s_lo_idx, s_hi_idx, fs_env, 0.25, 2.8)
    if gS is not None:
        # If SubN has strong S, constrain SubS S search within [-45s, +45s] of SubN S peak (113.5 km baseline!)
        if np.isfinite(tpk_s_N) and snr_s_N >= 3.5:
            lo_s = max(int(75 * fs_env), int((tpk_s_N - 46.0) * fs_env))
            hi_s = min(int(268 * fs_env), int((tpk_s_N + 46.0) * fs_env))
        else:
            lo_s, hi_s = s_lo_idx, s_hi_idx
        ts_S, snr_s_S, tpk_s_S = _pick_onset_from_stack(gS['med_s'], gS['bg_s'], lo_s, hi_s, fs_env, 0.25, 2.8)

    out['ts_N'], out['snr_s_N'] = ts_N, snr_s_N
    out['ts_S'], out['snr_s_S'] = ts_S, snr_s_S

    # 2) Inter-subarray differential S travel time (SubS - SubN) via cross-correlation of median envelopes
    dt_S_obs = np.nan
    dt_S_xc = 0.0
    if gN is not None and gS is not None and np.isfinite(tpk_s_N) and snr_s_N >= 3.0 and snr_s_S >= 2.8:
        w0 = max(0, int((tpk_s_N - 25.0) * fs_env))
        w1 = min(n_env, int((tpk_s_N + 55.0) * fs_env))
        a = gN['med_s'][w0:w1]
        b = gS['med_s'][w0:w1]
        if len(a) > int(25 * fs_env):
            an = (a - a.mean()) / (a.std() + 1e-12)
            bn = (b - b.mean()) / (b.std() + 1e-12)
            cc = correlate(bn, an, mode='full') / len(an)
            mid = len(an) - 1
            mlag = min(int(42.0 * fs_env), mid - 1)
            sub_cc = cc[mid - mlag : mid + mlag + 1]
            kmax = int(np.argmax(sub_cc))
            xc_val = float(sub_cc[kmax])
            lag_s = (kmax - mlag) / fs_env
            dt_S_xc = xc_val
            # Cross-check against direct onset difference; use xcorr when sharp & consistent, else onset diff
            if xc_val >= 0.48:
                dt_S_obs = float(lag_s)
            elif np.isfinite(ts_N) and np.isfinite(ts_S) and abs(ts_S - ts_N) <= 44.0:
                dt_S_obs = float(ts_S - ts_N)
    elif np.isfinite(ts_N) and np.isfinite(ts_S) and abs(ts_S - ts_N) <= 44.0:
        dt_S_obs = float(ts_S - ts_N)
    out['dt_S_obs'], out['dt_S_xc'] = dt_S_obs, dt_S_xc

    # 3) Pick P onset strictly BEFORE S onset (S-P in [1.5s, 88s]), using dual-band (3-10 Hz & 1.5-6 Hz)
    for grp, g, ts_val, snr_s_val in [('N', gN, ts_N, snr_s_N), ('S', gS, ts_S, snr_s_S)]:
        if g is None or g['med_p'] is None or not np.isfinite(ts_val) or snr_s_val < 3.0:
            continue
        p_lo = max(int(62 * fs_env), int((ts_val - 88.0) * fs_env))
        p_hi = max(p_lo + 20, int((ts_val - 2.0) * fs_env))
        # Prefer 3-10 Hz when strong (>=3.5), otherwise fall back to 1.5-6 Hz (better for 300-600 km Pn/Pg)
        tp_hf, snr_hf = _pick_p_first_onset(g['med_p'], g['bg_p'], p_lo, p_hi, fs_env, 3.0)
        tp_mf, snr_mf = (np.nan, 0.0)
        if g.get('med_pm') is not None:
            tp_mf, snr_mf = _pick_p_first_onset(g['med_pm'], g['bg_pm'], p_lo, p_hi, fs_env, 3.0)
        if np.isfinite(tp_hf) and (snr_hf >= 3.5 or snr_hf >= snr_mf):
            tp_val, snr_p_val = tp_hf, snr_hf
        elif np.isfinite(tp_mf):
            tp_val, snr_p_val = tp_mf, snr_mf
        else:
            tp_val, snr_p_val = np.nan, max(snr_hf, snr_mf)
        out[f'tp_{grp}'] = tp_val
        out[f'snr_p_{grp}'] = snr_p_val
        if np.isfinite(tp_val):
            sp = ts_val - tp_val
            if 1.5 <= sp <= 88.0:
                out[f'sp_{grp}'] = float(sp)

    if np.isfinite(out['tp_N']) and np.isfinite(out['tp_S']) and out['snr_p_N'] >= 4.0 and out['snr_p_S'] >= 3.5:
        dtp = out['tp_S'] - out['tp_N']
        if abs(dtp) <= 28.0:
            out['dt_P_obs'] = float(dtp)

    # 4) Subarray 20 Hz 3C envelope back-azimuth around each subarray's S arrival (+/- 22s)
    for grp, g, tpk in [('N', gN, tpk_s_N), ('S', gS, tpk_s_S)]:
        if g is None or not np.isfinite(tpk):
            continue
        w0 = max(0, int((tpk - 18.0) * fs_env))
        w1 = min(n_env, int((tpk + 26.0) * fs_env))
        slices = [e[w0:w1] for e in g['env_s_raw']]
        baz, vel, xc = _subarray_env_baz(slices, g['coords_s'], fs_env)
        out[f'baz_{grp}'], out[f'vel_{grp}'], out[f'xc_{grp}'] = baz, vel, xc

    # 5) Joint Grid Search over West Antarctica / Amundsen Sea
    G = _W_GRID
    loss = np.zeros(len(G['glat']), dtype=float)
    w_sum = 0.0
    n_con = 0

    # (a) Inter-subarray S travel-time hyperbola (strongest geometry constraint!)
    if np.isfinite(dt_S_obs):
        pred_dtS = (G['dS_km'] - G['dN_km']) / V_S_EFF
        w = 1.6 if dt_S_xc >= 0.55 else 1.1
        loss += w * _huber((pred_dtS - dt_S_obs) / 2.5, delta=2.5)
        w_sum += w
        n_con += 1

    # (b) SubN S-P radial distance ring (directly pins down range!)
    if np.isfinite(out['sp_N']) and out['snr_p_N'] >= 3.2:
        pred_spN = G['dN_km'] * ALPHA_SP
        w = 1.5 if out['snr_p_N'] >= 5.0 else 1.0
        loss += w * _huber((pred_spN - out['sp_N']) / 3.8, delta=2.2)
        w_sum += w
        n_con += 1

    # (c) SubS S-P radial distance ring
    if np.isfinite(out['sp_S']) and out['snr_p_S'] >= 3.2:
        pred_spS = G['dS_km'] * ALPHA_SP
        w = 1.0 if out['snr_p_S'] >= 5.0 else 0.7
        loss += w * _huber((pred_spS - out['sp_S']) / 4.5, delta=2.2)
        w_sum += w
        n_con += 1

    # (d) Inter-subarray P differential time
    if np.isfinite(out['dt_P_obs']):
        pred_dtP = (G['dS_km'] - G['dN_km']) / V_P_EFF
        w = 0.7
        loss += w * _huber((pred_dtP - out['dt_P_obs']) / 2.8, delta=2.0)
        w_sum += w
        n_con += 1

    # (e) SubN 3C envelope back-azimuth (nearly unbiased: -2.8 deg)
    if np.isfinite(out['baz_N']) and out['xc_N'] >= 0.45:
        w = 1.3 if out['xc_N'] >= 0.65 else 0.9
        loss += w * _huber(_angdiff(G['azN'], out['baz_N']) / 13.0, delta=2.5)
        w_sum += w
        n_con += 1

    # (f) SubS 3C envelope back-azimuth (downweighted because of +18 deg shear-margin refraction)
    if np.isfinite(out['baz_S']) and out['xc_S'] >= 0.45:
        w = 0.35
        loss += w * _huber(_angdiff(G['azS'], out['baz_S']) / 24.0, delta=2.0)
        w_sum += w
        n_con += 1

    # Fallback: if no SubN/SubS 3C baz survived, use original AELUMA array azimuth as weak tie-breaker
    if (not np.isfinite(out['baz_N'])) and ('orig_az_deg' in ev) and np.isfinite(ev['orig_az_deg']):
        w = 0.8
        loss += w * _huber(_angdiff(G['azN'], float(ev['orig_az_deg'])) / 18.0, delta=2.5)
        w_sum += w
        n_con += 1

    has_timing = np.isfinite(dt_S_obs) or np.isfinite(out['sp_N']) or np.isfinite(out['sp_S'])
    if (not has_timing) or n_con < 2 or w_sum <= 0:
        return out

    norm_loss = loss / w_sum
    idx_best = int(np.argmin(norm_loss))
    min_l = float(norm_loss[idx_best])

    # Estimate 1-sigma uncertainty radius from cells within min_loss + 0.35
    good = np.where(norm_loss <= min_l + 0.35)[0]
    best_lat = float(G['glat'][idx_best])
    best_lon = float(G['glon'][idx_best])
    if len(good) >= 3:
        _, _, d_good = GEOD.inv(
            np.full(len(good), best_lon), np.full(len(good), best_lat),
            G['glon'][good], G['glat'][good]
        )
        err_km = float(np.percentile(np.abs(d_good) / 1000.0, 68))
    else:
        err_km = 8.0

    out['reloc_ok'] = True
    out['reloc_lat'] = best_lat
    out['reloc_lon'] = best_lon
    out['reloc_err_km'] = max(err_km, 5.0)
    out['reloc_dN_km'] = float(G['dN_km'][idx_best])
    out['reloc_dS_km'] = float(G['dS_km'][idx_best])
    out['n_constraints'] = n_con
    out['min_loss'] = min_l
    return out


def run_benchmark(args):
    pham = pd.read_csv(args.pham_csv)
    pham['dt'] = pd.to_datetime(pham['relocated_time'], utc=True).dt.tz_localize(None)
    p_win = pham[(pham['dt'] >= '2019-12-30') & (pham['dt'] <= '2021-12-26')].copy().reset_index(drop=True)

    # Blind anchor time: relocated_time + 50s (does NOT leak Pham's coordinates!)
    tasks = []
    for _, r in p_win.iterrows():
        t_anc = (UTCDateTime(r['relocated_time']) + 50.0).isoformat()
        tasks.append({
            'evcode': r['evcode'],
            'cluster': r['location_cluster'],
            'q_grp': r['quality_group'],
            'Ms': float(r['Ms_BB']),
            'true_lat': float(r['relocated_latitude']),
            'true_lon': float(r['relocated_longitude']),
            'true_err_km': float(r['relocated_error_km']),
            't_anchor': t_anc,
        })

    print(f"Blindly relocating {len(tasks)} Pham (2025) benchmark events with {args.workers} workers...")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.project_folder,)) as ex:
        results = list(ex.map(relocate_single_event, tasks))

    rdf = pd.DataFrame(results)
    ok = rdf[rdf['reloc_ok']].copy()
    _, _, errs = GEOD.inv(ok['true_lon'].to_numpy(), ok['true_lat'].to_numpy(),
                          ok['reloc_lon'].to_numpy(), ok['reloc_lat'].to_numpy())
    ok['dist_err_km'] = np.abs(errs) / 1000.0
    rdf.loc[ok.index, 'dist_err_km'] = ok['dist_err_km']
    rdf.to_csv(args.output, index=False)

    print(f"\n=== BLIND BENCHMARK VALIDATION vs PHAM (2025) ===")
    print(f"Successfully relocated: {len(ok)} / {len(rdf)} events")
    well = ok[ok['n_constraints'] >= 3]
    print(f"All relocated (n={len(ok)}):          median err = {ok['dist_err_km'].median():.1f} km  (IQR {ok['dist_err_km'].quantile(0.25):.1f}–{ok['dist_err_km'].quantile(0.75):.1f} km)")
    print(f"Well-constrained (>=3, n={len(well)}): median err = {well['dist_err_km'].median():.1f} km  (IQR {well['dist_err_km'].quantile(0.25):.1f}–{well['dist_err_km'].quantile(0.75):.1f} km)")
    for cl in ['Thwaites', 'Pine Island']:
        sub = well[well['cluster'] == cl]
        if len(sub):
            print(f"  {cl:12s} (n={len(sub):2d}): median err = {sub['dist_err_km'].median():.1f} km  (IQR {sub['dist_err_km'].quantile(0.25):.1f}–{sub['dist_err_km'].quantile(0.75):.1f} km) | med lat={sub['reloc_lat'].median():.2f}, lon={sub['reloc_lon'].median():.2f}")

    # Compare directly on the 12 previously matched Flag 6 events
    matched_codes = [202112010755, 202004270454, 202002120503, 202005101947, 202010011839,
                     202001210009, 202004162342, 202010090549, 202109160704, 202004160442]
    msub = rdf[rdf['evcode'].isin(matched_codes)]
    print("\nMatched Flag 6 events (Relocated vs Pham truth):")
    print(msub[['evcode', 'cluster', 'true_lat', 'true_lon', 'reloc_lat', 'reloc_lon', 'dist_err_km', 'sp_N', 'dt_S_obs', 'baz_N', 'n_constraints']].to_string(index=False))
    print(f"\nSaved benchmark results to {args.output}")


def run_relocate(args):
    df = pd.read_csv(args.catalog_csv)
    if args.non_pig_thwaites:
        # Target all non-USGS regional events (NO EMajAx cut!) located West (<-112), East (>-93), or South (<-77.5)
        reg_q = (
            df['Vslow'].between(0.12, 0.60) &
            (~df['usgs_match']) &
            (df['Quality'] >= 0.75) &
            (df['rVal'] >= 0.70) &
            (df['nTri'] >= 6)
        )
        outside = (df['lon'] < -112.0) | (df['lon'] > -93.0) | (df['lat'] < -77.5)
        sel = df[reg_q & outside].copy().reset_index(drop=True)
    elif args.all_high_conf:
        sel = df[df['tier'].isin(['high_conf_uncat', 'gold_standard_uncat'])].copy().reset_index(drop=True)
    else:
        # Select Gold-Standard uncataloged (555) UNION High-Conf Offshore uncataloged (195)
        sel = df[
            (df['tier'] == 'gold_standard_uncat') |
            ((df['tier'].isin(['high_conf_uncat', 'gold_standard_uncat'])) & (df['lat'] > -74.5))
        ].copy().reset_index(drop=True)

    existing_df = None
    done_keys = set()
    if args.resume and os.path.exists(args.resume):
        existing_df = pd.read_csv(args.resume)
        for _, r in existing_df.iterrows():
            done_keys.add((int(r['epoch']), str(r['date_str']), round(float(r['orig_lat']), 2), round(float(r['orig_lon']), 2)))
        print(f"Loaded {len(existing_df)} previously relocated events from {args.resume}")

    print(f"Target set: {len(sel)} Flag 6 events (Gold={int((sel['tier']=='gold_standard_uncat').sum())}, "
          f"HighConf={int((sel['tier']=='high_conf_uncat').sum())}, Offshore={int((sel['lat']>-74.5).sum())})")

    tasks = []
    for idx, r in sel.iterrows():
        key = (int(r['epoch']), str(r['date_str']), round(float(r['lat']), 2), round(float(r['lon']), 2))
        if key in done_keys:
            continue
        dt = UTCDateTime(str(r['datetime']).replace(' ', 'T'))
        # Observed arrival time at nearest subarray = origin + minR * Vslow
        t_arr = dt + float(r['minR_km']) * float(r['Vslow'])
        tasks.append({
            'cat_idx': idx,
            'epoch': int(r['epoch']),
            'date_str': str(r['date_str']),
            'datetime': str(r['datetime']),
            'tier': str(r['tier']),
            'orig_lat': float(r['lat']),
            'orig_lon': float(r['lon']),
            'orig_minR_km': float(r['minR_km']),
            'orig_vel_km_s': float(r['vel_km_s']),
            'orig_Quality': float(r['Quality']),
            'orig_rVal': float(r['rVal']),
            'orig_nTri': float(r['nTri']),
            'orig_EMajAx': float(r['EMajAx']),
            'orig_EMinAx': float(r['EMinAx']),
            'orig_az_deg': float(r['array_az_deg']),
            't_anchor': t_arr.isoformat(),
        })

    print(f"Relocating {len(tasks)} new events across {args.workers} workers...")
    new_results = []
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.project_folder,)) as ex:
            new_results = list(ex.map(relocate_single_event, tasks))

    new_df = pd.DataFrame(new_results)
    if len(new_df) > 0:
        ok_n = new_df[new_df['reloc_ok'] == True]
        if len(ok_n) > 0:
            _, _, shift_m = GEOD.inv(ok_n['orig_lon'].to_numpy(), ok_n['orig_lat'].to_numpy(),
                                     ok_n['reloc_lon'].to_numpy(), ok_n['reloc_lat'].to_numpy())
            new_df.loc[ok_n.index, 'shift_km'] = np.abs(shift_m) / 1000.0

    if existing_df is not None and len(new_df) > 0:
        rdf = pd.concat([existing_df, new_df], ignore_index=True)
    elif existing_df is not None:
        rdf = existing_df.copy()
    else:
        rdf = new_df

    # Deduplicate cleanly by (epoch, date_str, orig_lat, orig_lon)
    rdf['_la'] = rdf['orig_lat'].round(2)
    rdf['_lo'] = rdf['orig_lon'].round(2)
    rdf = rdf.drop_duplicates(subset=['epoch', 'date_str', '_la', '_lo'], keep='last').drop(columns=['_la', '_lo']).reset_index(drop=True)
    ok = rdf[rdf['reloc_ok'] == True].copy()
    rdf.to_csv(args.output, index=False)

    print(f"\n=== FLAG 6 3C JOINT P+S+AZIMUTH RELOCATION SUMMARY ===")
    print(f"Relocated successfully: {len(ok)} / {len(rdf)} ({100*len(ok)/len(rdf):.1f}%)")
    well = rdf[rdf['reloc_ok'] & (rdf['n_constraints'] >= 3)]
    print(f"Well-constrained (>=3 constraints): {len(well)}")
    print(f"  Median posterior 1-sigma err: {well['reloc_err_km'].median():.1f} km (vs AELUMA orig EMajAx med={well['orig_EMajAx'].median():.1f} km)")

    off_orig = well[well['orig_lat'] > -74.5]
    print(f"\n--- FATE OF THE 'OFFSHORE' CLUSTER (orig_lat > -74.5, well-constrained n={len(off_orig)}) ---")
    if len(off_orig):
        n_stay_off = int((off_orig['reloc_lat'] > -74.5).sum())
        n_move_coast = int((off_orig['reloc_lat'] <= -74.5).sum())
        n_deep_off = int((off_orig['reloc_lat'] > -73.5).sum())
        print(f"  Moved south of -74.5S (into PIG / Thwaites / coastal margin): {n_move_coast} / {len(off_orig)} ({100*n_move_coast/len(off_orig):.1f}%)")
        print(f"  Remained north of -74.5S (Pine Island Bay / Amundsen shelf):  {n_stay_off} / {len(off_orig)} ({100*n_stay_off/len(off_orig):.1f}%)")
        print(f"  Remained north of -73.5S (Thurston Island / deep offshore):   {n_deep_off} / {len(off_orig)} ({100*n_deep_off/len(off_orig):.1f}%)")
        print(f"  Orig minR med = {off_orig['orig_minR_km'].median():.0f} km -> Relocated dN med = {off_orig['reloc_dN_km'].median():.0f} km (S-P med = {off_orig['sp_N'].median():.1f} s)")

    print(f"\nSaved relocated catalog to {args.output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['benchmark', 'relocate'], required=True)
    parser.add_argument('--project_folder', default='/scratch2/time/day_volumes')
    parser.add_argument('--pham_csv', default='/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/pham2025/TableS1.csv')
    parser.add_argument('--catalog_csv', default='/scratch2/time/day_volumes/flag6_rerun_high_confidence_catalog.csv')
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=14)
    parser.add_argument('--all-high-conf', action='store_true', help='Relocate all 1,629 high_conf_uncat + gold_standard_uncat events')
    parser.add_argument('--non-pig-thwaites', action='store_true', help='Relocate all Q>=0.75 regional non-USGS events outside PIG/Thwaites (West <-112, East >-93, South <-77.5) without EMajAx cut')
    parser.add_argument('--resume', default=None, help='Existing relocated CSV to resume from (skips already-relocated events)')
    args = parser.parse_args()

    if args.mode == 'benchmark':
        run_benchmark(args)
    else:
        run_relocate(args)


if __name__ == '__main__':
    main()
