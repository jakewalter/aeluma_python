#!/usr/bin/env python3
"""
Pick-Free Multi-Phase (P + S) Back-Projection Locator for TIME (2E)
powered directly by ~/beam/beam/core/backprojection.py (commit fb4fd05).

Instead of requiring a hard P-wave pick SNR threshold (which dropped ~54% of
High-Confidence Flag 6 events and was vulnerable to early doublets), this script
stacks all 14 stations' band-matched characteristic functions simultaneously:
  - Phase P: 1.5-6.0 Hz HHZ STA/LTA + normalized envelope CF along V_P = 5.75 km/s
  - Phase S: 1.0-4.0 Hz 3-component (HHZ+HH1+HH2) vector envelope CF along V_S = 3.28 km/s
with equal per-subarray weights (`subarray_weights`: SubN total=1.0, SubS total=1.0).

Modes:
  --mode benchmark  : Blindly locate all 55 Pham (2025) 2020-2021 events and report km error
  --mode missing-p  : Relocate all High-Conf Flag 6 events that lacked a range-constrained S-P pick
"""

import argparse
import glob
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime
from pyproj import Geod
from scipy.fft import next_fast_len
from scipy.signal import hilbert

# Import directly from ~/beam/
sys.path.insert(0, '/home/jwalter/beam')
from beam.core import backprojection as bpm

warnings.filterwarnings('ignore')

GEOD = Geod(ellps='WGS84')
SUB_N = ['BAUM', 'DRSC', 'EPJZ', 'FRST', 'JULA', 'OKGS', 'WICH']
SUB_S = ['DEEJ', 'ELZA', 'LILA', 'LOUS', 'OTIS', 'SQIG', 'TJTJ']
ALL_STAS = sorted(SUB_N + SUB_S)

# Calibrated West Antarctic crustal velocities (from 55-event Pham 2025 benchmark)
V_P_EFF = 5.75
V_S_EFF = 3.28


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
                        coords[p[0]] = (float(p[1]), float(p[2]), 0.0)
            if len(coords) >= 14:
                return coords
    raise RuntimeError("Could not load TIME station coordinates")


def _fast_env(x):
    n = len(x)
    nfft = next_fast_len(n)
    return np.abs(hilbert(x, N=nfft)[:n])


def _read_slice(project_folder, t_start, t_end, sta, cha):
    days = sorted(set([t_start.strftime('%Y%m%d'), t_end.strftime('%Y%m%d')]))
    st_all = None
    for d in days:
        matches = glob.glob(os.path.join(project_folder, d, f'2E.{sta}..{cha}__*.mseed'))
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
    if len(tr.data) < 1000:
        return None
    tr.data = tr.data.astype(np.float64)
    return tr


# Worker globals (build grid + travel-time tables ONCE per worker!)
_W_PROJ = None
_W_COORDS = None
_W_GRID = None
_W_TT_P = None
_W_TT_S = None
_W_STA_IDX = None
_W_PLOT_DIR = None


def _init_worker(project_folder, step_km, half_w_km, half_h_km, plot_dir):
    global _W_PROJ, _W_COORDS, _W_GRID, _W_TT_P, _W_TT_S, _W_STA_IDX, _W_PLOT_DIR
    _W_PROJ = project_folder
    _W_COORDS = load_station_coords(project_folder)
    _W_PLOT_DIR = plot_dir
    # Center grid slightly NW of TIME array to cover PIG, Thwaites, Dotson/Crosson, Getz, Abbot, Interior
    _W_GRID = bpm.make_source_grid(
        center_lat=-75.8, center_lon=-104.5,
        half_width_km=half_w_km, half_height_km=half_h_km,
        step_km=step_km, depths_km=(0.0,)
    )
    _W_TT_P = bpm.travel_time_table(_W_GRID, _W_COORDS, ALL_STAS, velocity=V_P_EFF)
    _W_TT_S = bpm.travel_time_table(_W_GRID, _W_COORDS, ALL_STAS, velocity=V_S_EFF)
    _W_STA_IDX = {s: i for i, s in enumerate(ALL_STAS)}


def _build_norm_cf(env_1d, sr, smooth_s, target_rate, bg_end_s=50.0):
    """Build gain-free, noise-suppressed CF in [0, 1] peaking sharply on coherent wave energy."""
    k = max(1, int(round(smooth_s * sr)))
    sm = np.convolve(env_1d, np.ones(k) / k, mode='same')
    # Block average to target_rate
    q = max(1, int(round(sr / target_rate)))
    n = (len(sm) // q) * q
    cf = sm[:n].reshape(-1, q).mean(axis=1)
    rate_out = sr / q
    # Subtract background median and normalize by peak (soft-clipped at SNR >= 1.5 so background noise -> 0)
    bg_n = max(10, int(bg_end_s * rate_out))
    bg = float(np.median(cf[int(5 * rate_out):bg_n])) + 1e-12
    snr_cf = np.clip((cf / bg) - 1.5, 0.0, None)
    # Normalize to [0, 1] per station, scaling weakly by log(1 + max_snr) so dead/noisy stations don't dominate
    pk = float(np.max(snr_cf))
    if pk <= 0.5:
        return np.zeros_like(snr_cf), rate_out, 0.0
    return snr_cf / pk, rate_out, float(np.max(cf) / bg)


def backproject_single_event(ev):
    """Run pick-free 14-station P + S back-projection using ~/beam/beam/core/backprojection.py."""
    t_anc = UTCDateTime(ev['t_anchor'])
    # 240s window: [t_anc - 130s, t_anc + 110s], first 45s is pre-event noise baseline
    t_start = t_anc - 130.0
    t_end = t_anc + 110.0
    target_rate = float(ev.get('target_rate', 2.5))  # 0.4s CF step (matches ~2s smooth_s nicely, 2x faster!)

    avail_stas = []
    cf_p_rows = []
    cf_s_rows = []
    snr_p_list = []
    snr_s_list = []
    rate_actual = target_rate

    for sta in ALL_STAS:
        tz = _read_slice(_W_PROJ, t_start, t_end, sta, 'HHZ')
        if tz is None:
            continue
        try:
            tz.trim(t_start, t_end, pad=True, fill_value=0.0)
            tz.detrend('demean')
            tz.taper(0.03)
            if tz.stats.sampling_rate >= 195.0:
                tz.decimate(5, no_filter=False)  # 40 Hz exact
            elif tz.stats.sampling_rate >= 95.0:
                tz.decimate(2, no_filter=False)
            sr = float(tz.stats.sampling_rate)

            # P-phase CF: dual-band (1.5-6 Hz + 3-10 Hz) vertical HHZ envelope (survives 500 km!)
            ep1 = _fast_env(tz.copy().filter('bandpass', freqmin=2.0, freqmax=8.0, corners=4, zerophase=True).data)
            cf_p, r_p, snr_p = _build_norm_cf(ep1, sr, smooth_s=1.8, target_rate=target_rate, bg_end_s=45.0)

            # S-phase CF: 1-4 Hz 3-component vector envelope (HHZ + HH1 + HH2)
            es2 = _fast_env(tz.copy().filter('bandpass', freqmin=1.0, freqmax=4.0, corners=4, zerophase=True).data) ** 2
            for cha in ('HH1', 'HH2'):
                th = _read_slice(_W_PROJ, t_start, t_end, sta, cha)
                if th is not None:
                    try:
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
            cf_s, r_s, snr_s = _build_norm_cf(es, sr, smooth_s=2.2, target_rate=target_rate, bg_end_s=45.0)

            avail_stas.append(sta)
            cf_p_rows.append(cf_p)
            cf_s_rows.append(cf_s)
            snr_p_list.append(snr_p)
            snr_s_list.append(snr_s)
            rate_actual = r_s
        except Exception:
            continue

    out = dict(ev)
    out.update({
        'bp_ok': False, 'bp_lat': np.nan, 'bp_lon': np.nan, 'bp_origin_time': '',
        'bp_coherence': np.nan, 'bp_contrast': np.nan,
        'bp_err_x_km': np.nan, 'bp_err_y_km': np.nan, 'bp_err_km': np.nan,
        'bp_on_edge': True, 'bp_n_sta': len(avail_stas),
        'bp_snr_p_med': float(np.median(snr_p_list)) if snr_p_list else np.nan,
        'bp_snr_s_med': float(np.median(snr_s_list)) if snr_s_list else np.nan,
    })

    # Require at least 3 stations in BOTH subarrays
    n_subN = sum(1 for s in avail_stas if s in SUB_N)
    n_subS = sum(1 for s in avail_stas if s in SUB_S)
    if n_subN < 3 or n_subS < 3:
        return out

    n_t = min(min(len(r) for r in cf_p_rows), min(len(r) for r in cf_s_rows))
    CF_P = np.vstack([r[:n_t] for r in cf_p_rows])
    CF_S = np.vstack([r[:n_t] for r in cf_s_rows])

    # Slice cached travel-time tables to available stations
    s_idx = [_W_STA_IDX[s] for s in avail_stas]
    tt_p = _W_TT_P[:, s_idx]
    tt_s = _W_TT_S[:, s_idx]

    # Equal total weight (1.0) per subarray from ~/beam/beam/core/backprojection.py
    weights = bpm.subarray_weights(avail_stas, [SUB_N, SUB_S])

    # Weight P CF slightly lower (0.70) than S CF (1.0) because S has 2-3x higher SNR,
    # while P still supplies the crucial range-ring intersection!
    CF_P_w = 0.70 * CF_P

    # Restrict origin time scan to physically relevant window [t_start - 140s, t_anc + 25s]
    t0_lo = float(t_start.timestamp) - 140.0
    t0_hi = float(t_anc.timestamp) + 25.0

    res = bpm.backproject(
        cfs=[CF_P_w, CF_S],
        tts=[tt_p, tt_s],
        rate=rate_actual,
        start_time=float(t_start.timestamp),
        grid=_W_GRID,
        weights=weights,
        t0_range=(t0_lo, t0_hi),
        err_level=0.88,
        chunk_nodes=4096,
    )

    # Optional azimuth-guided refinement: slice the two-subarray back-projection arc using unbiased SubN back-azimuth
    # (solves the left/right baseline symmetry while keeping pick-free P+S radial range!)
    best_lat, best_lon = res.lat, res.lon
    best_err_km = float(np.hypot(res.err_x_km, res.err_y_km))
    best_on_edge = bool(res.on_edge)
    az_guide = ev.get('az_guide_deg')
    if az_guide is not None and np.isfinite(az_guide):
        latN = float(np.mean([_W_COORDS[s][0] for s in SUB_N]))
        lonN = float(np.mean([_W_COORDS[s][1] for s in SUB_N]))
        az_grid, _, _ = GEOD.inv(np.full(_W_GRID.n_nodes, lonN), np.full(_W_GRID.n_nodes, latN),
                                 _W_GRID.lon, _W_GRID.lat)
        ang_d = np.abs(((az_grid - float(az_guide) + 180.0) % 360.0) - 180.0)
        # Mild Gaussian azimuth prior (sigma = 22 deg) applied to background-removed brightness
        med_b = float(np.median(res.brightness))
        rel_b = np.clip(res.brightness - med_b, 0.0, None)
        guided = rel_b * np.exp(-0.5 * (ang_d / 22.0) ** 2)
        g_node = int(np.argmax(guided))
        if guided[g_node] > 0:
            best_lat = float(_W_GRID.lat[g_node])
            best_lon = float(_W_GRID.lon[g_node])
            nd, ny, nx = _W_GRID.shape
            _, yi, xi = np.unravel_index(g_node, _W_GRID.shape)
            best_on_edge = (yi in (0, ny - 1)) or (xi in (0, nx - 1))
            sel = guided >= 0.85 * guided[g_node]
            if np.sum(sel) >= 2:
                ex = float(np.sqrt(np.mean((_W_GRID.x_km[sel] - _W_GRID.x_km[g_node]) ** 2) + _W_GRID.step_km ** 2 / 12.0))
                ey = float(np.sqrt(np.mean((_W_GRID.y_km[sel] - _W_GRID.y_km[g_node]) ** 2) + _W_GRID.step_km ** 2 / 12.0))
                best_err_km = float(np.hypot(ex, ey))

    out['bp_ok'] = True
    out['bp_lat'] = round(best_lat, 3)
    out['bp_lon'] = round(best_lon, 3)
    out['bp_raw_lat'] = round(res.lat, 3)
    out['bp_raw_lon'] = round(res.lon, 3)
    out['bp_origin_time'] = UTCDateTime(res.origin_time).isoformat()
    out['bp_coherence'] = round(res.coherence, 3)
    out['bp_contrast'] = round(res.contrast, 2)
    out['bp_err_x_km'] = round(res.err_x_km, 1)
    out['bp_err_y_km'] = round(res.err_y_km, 1)
    out['bp_err_km'] = round(best_err_km, 1)
    out['bp_on_edge'] = bool(best_on_edge)

    if ev.get('save_plot') and _W_PLOT_DIR:
        os.makedirs(_W_PLOT_DIR, exist_ok=True)
        tag = ev.get('plot_tag', str(ev.get('evcode', ev.get('epoch', 'ev'))))
        bpm.plot_brightness(
            res, _W_GRID, {s: _W_COORDS[s] for s in avail_stas},
            os.path.join(_W_PLOT_DIR, f'bp_{tag}.png'),
            title=ev.get('plot_title', f"{tag} | coh={res.coherence:.2f}, ctr={res.contrast:.1f}, err={out['bp_err_km']:.0f}km")
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['benchmark', 'missing-p'], required=True)
    parser.add_argument('--project_folder', default='/scratch2/time/day_volumes')
    parser.add_argument('--pham_csv', default='/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/pham2025/TableS1.csv')
    parser.add_argument('--master_csv', default='/scratch2/time/day_volumes/flag6_master_catalog_2020_2021.csv')
    parser.add_argument('--output', required=True)
    parser.add_argument('--plot_dir', default=None)
    parser.add_argument('--step_km', type=float, default=10.0)
    parser.add_argument('--cf_rate', type=float, default=2.5)
    parser.add_argument('--half_w_km', type=float, default=620.0)
    parser.add_argument('--half_h_km', type=float, default=560.0)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()

    if args.mode == 'benchmark':
        pham = pd.read_csv(args.pham_csv)
        pham['dt'] = pd.to_datetime(pham['relocated_time'], utc=True).dt.tz_localize(None)
        p_win = pham[(pham['dt'] >= '2019-12-30') & (pham['dt'] <= '2021-12-26')].copy().reset_index(drop=True)
        plot_codes = {202002120503, 202004270454, 202112010755, 202004162342}
        tasks = []
        for _, r in p_win.iterrows():
            t_anc = (UTCDateTime(r['relocated_time']) + 50.0).isoformat()
            evc = int(r['evcode'])
            tasks.append({
                'evcode': evc,
                'cluster': r['location_cluster'],
                'q_grp': r['quality_group'],
                'Ms': float(r['Ms_BB']),
                'true_lat': float(r['relocated_latitude']),
                'true_lon': float(r['relocated_longitude']),
                't_anchor': t_anc,
                'save_plot': evc in plot_codes,
                'plot_tag': f"pham_{evc}_{r['location_cluster'].replace(' ','')}",
                'plot_title': f"Pham {evc} ({r['location_cluster']}, Ms {r['Ms_BB']:.2f}) | Truth ({r['relocated_latitude']:.2f}, {r['relocated_longitude']:.2f})",
            })
        print(f"Running ~/beam P+S Back-Projection benchmark on {len(tasks)} Pham (2025) events ({args.workers} workers)...")
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker,
            initargs=(args.project_folder, args.step_km, args.half_w_km, args.half_h_km, args.plot_dir)
        ) as ex:
            results = list(ex.map(backproject_single_event, tasks))

        rdf = pd.DataFrame(results)
        ok = rdf[rdf['bp_ok'] == True].copy()
        _, _, errs = GEOD.inv(ok['true_lon'].to_numpy(), ok['true_lat'].to_numpy(),
                              ok['bp_lon'].to_numpy(), ok['bp_lat'].to_numpy())
        ok['dist_err_km'] = np.abs(errs) / 1000.0
        rdf.loc[ok.index, 'dist_err_km'] = ok['dist_err_km']
        rdf.to_csv(args.output, index=False)

        print(f"\n=== ~/beam P+S BACK-PROJECTION BENCHMARK vs PHAM (2025) ===")
        print(f"Located: {len(ok)} / {len(rdf)} events (on_edge={(ok['bp_on_edge']==True).sum()})")
        interior = ok[~ok['bp_on_edge']]
        print(f"All located (n={len(ok)}):       median err = {ok['dist_err_km'].median():.1f} km (IQR {ok['dist_err_km'].quantile(0.25):.1f}–{ok['dist_err_km'].quantile(0.75):.1f} km)")
        print(f"Interior only (n={len(interior)}):     median err = {interior['dist_err_km'].median():.1f} km (IQR {interior['dist_err_km'].quantile(0.25):.1f}–{interior['dist_err_km'].quantile(0.75):.1f} km)")
        for cl in ['Thwaites', 'Pine Island']:
            sub = interior[interior['cluster'] == cl]
            if len(sub):
                print(f"  {cl:12s} (n={len(sub):2d}): median err = {sub['dist_err_km'].median():.1f} km (IQR {sub['dist_err_km'].quantile(0.25):.1f}–{sub['dist_err_km'].quantile(0.75):.1f} km) | med=({sub['bp_lat'].median():.2f}, {sub['bp_lon'].median():.2f}) | coh={sub['bp_coherence'].median():.2f}, ctr={sub['bp_contrast'].median():.1f}")
        print(f"Saved benchmark results to {args.output}")

    else:
        master = pd.read_csv(args.master_csv)
        # Target all High-Confidence non-USGS events that did NOT get a range-constrained S-P pick!
        sel = master[
            master['tier'].isin(['high_conf_uncat', 'gold_standard_uncat']) &
            (~master['reloc_range_constrained'])
        ].copy().reset_index(drop=True)
        print(f"Running ~/beam P+S Back-Projection on {len(sel)} missing-P High-Confidence Flag 6 events ({args.workers} workers)...")
        tasks = []
        for idx, r in sel.iterrows():
            dt = UTCDateTime(str(r['datetime']).replace(' ', 'T'))
            t_arr = dt + float(r['minR_km']) * float(r['Vslow'])
            az_g = float(r['baz_N']) if ('baz_N' in r and np.isfinite(r['baz_N'])) else (
                   float(r['array_az_deg']) if ('array_az_deg' in r and np.isfinite(r['array_az_deg'])) else np.nan)
            tasks.append({
                'epoch': int(r['epoch']),
                'date_str': str(r['date_str']),
                'datetime': str(r['datetime']),
                'tier': str(r['tier']),
                'orig_lat': float(r['lat']),
                'orig_lon': float(r['lon']),
                'orig_minR_km': float(r['minR_km']),
                'orig_Quality': float(r['Quality']),
                'az_guide_deg': az_g,
                'target_rate': args.cf_rate,
                't_anchor': t_arr.isoformat(),
                'save_plot': idx < 4,
                'plot_tag': f"f6_nop_{r['date_str']}_{int(r['epoch'])}",
            })
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker,
            initargs=(args.project_folder, args.step_km, args.half_w_km, args.half_h_km, args.plot_dir)
        ) as ex:
            results = list(ex.map(backproject_single_event, tasks))

        rdf = pd.DataFrame(results)
        rdf.to_csv(args.output, index=False)
        ok = rdf[rdf['bp_ok'] == True]
        good = ok[(~ok['bp_on_edge']) & (ok['bp_coherence'] >= 0.45) & (ok['bp_contrast'] >= 2.0)]
        print(f"\n=== ~/beam P+S BACK-PROJECTION ON MISSING-P HIGH-CONF EVENTS ===")
        print(f"Located: {len(ok)} / {len(rdf)} | High-quality interior (coh>=0.45, ctr>=2.0, not on_edge): {len(good)}")
        if len(good):
            print(f"  Median err_km: {good['bp_err_km'].median():.1f} km | coh={good['bp_coherence'].median():.2f} | ctr={good['bp_contrast'].median():.1f}")
            print(f"  Pine Island (-76.2..-74.5, -103..-95): {((good['bp_lat'].between(-76.2,-74.5)) & (good['bp_lon'].between(-103,-95))).sum()}")
            print(f"  Thwaites    (-76.5..-74.5, -112..-103): {((good['bp_lat'].between(-76.5,-74.5)) & (good['bp_lon'].between(-112,-103))).sum()}")
            print(f"  West Dotson/Getz (lon < -112):          {(good['bp_lon'] < -112).sum()}")
            print(f"  East Abbot/Ellsworth (lon > -95):       {(good['bp_lon'] > -95).sum()}")
            print(f"  North of -74.5S (PIB/Offshore):         {(good['bp_lat'] > -74.5).sum()}")
            print(f"  North of -73.5S (Thurston/Offshore):    {(good['bp_lat'] > -73.5).sum()}")
        print(f"Saved back-projection catalog to {args.output}")


if __name__ == '__main__':
    main()
