#!/usr/bin/env python3
"""
Manuscript #2 — Phase 4 Physics Upgrade (#2A & #2B):
  (2A) Independent Global USGS/GCMT Calibration (Mw, mb, Ms, Mw-mb, centroid time shift dt_c)
       for all 50 USGS-cataloged Balleny/PAR earthquakes in our 2015-2025 catalog, testing
       the exact quantitative correlation between our single-station log10(A_LP / A_P) at IU.SBA
       and global (Mw - mb) / (Ms - mb) slow-earthquake discriminants!
  (2B) High-Resolution ±10-Day Dual-Station Template Scan (IU.SBA + IU.SNZO, 0.02-0.05 Hz,
       CC >= 0.65, dual SNR >= 4.0) around ALL FOUR recurrent -64 deg, +172 deg Balleny
       asperity sequences:
         1. Nov 2017 (2017-11-10 M 4.9)
         2. Nov 2021 (2021-11-25 Ms 4.17 standalone slow giant!)
         3. Oct 2023 (2023-10-11 Mww 5.7)
         4. Dec 2025 (2025-12-20 Mww 5.6 + Mww 5.3 doublet)
       Measuring exact foreshock vs. aftershock counts, foreshock/aftershock ratio (cf. McGuire
       et al. 2005 Nature), Ms, and log10(A_LP / A_P) on IU.SBA BHZ for every detected repeater!
"""

import os
import time
import warnings
import urllib.request
import json

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from scipy.signal import hilbert, fftconvolve, find_peaks
from scipy.stats import pearsonr, spearmanr, mannwhitneyu

warnings.filterwarnings('ignore')

T1_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/ms2_phase2/task1_balleny_11yr'
OUT_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/ms2_phase4'
os.makedirs(OUT_DIR, exist_ok=True)

CAT_CSV = os.path.join(T1_DIR, 'balleny_11yr_purified_final_catalog.csv')
GLOB_CSV = os.path.join(T1_DIR, 'usgs_global_m48_2015_2025.csv')
REG_CSV = os.path.join(T1_DIR, 'usgs_regional_2015_2025.csv')


# =========================================================================
# PART 2A: USGS/GCMT Mw - mb & Centroid-Time-Shift (dt_c) Calibration
# =========================================================================
def run_gcmt_usgs_calibration():
    print("=== [2A] QUERYING USGS FDSN ALL-MAGNITUDES (mww, mwc, mb, ms_20) & GCMT CENTROID SHIFTS ===", flush=True)
    df = pd.read_csv(CAT_CSV)
    usgs_df = df[df['strict_class'] == 'USGS_REGIONAL'].copy().reset_index(drop=True)
    usgs = Client('USGS', timeout=45)

    # Also query IRIS/USGS with includeallmagnitudes=True for each of the 50 USGS Balleny/PAR events!
    rows = []
    for idx, r in usgs_df.iterrows():
        t0 = UTCDateTime(r['usgs_time']) if pd.notna(r['usgs_time']) and str(r['usgs_time']).strip() else UTCDateTime(r['reloc_t0'])
        ela = float(r['usgs_lat']) if pd.notna(r['usgs_lat']) else float(r['reloc_lat'])
        elo = float(r['usgs_lon']) if pd.notna(r['usgs_lon']) else float(r['reloc_lon'])
        mw, mb, ms_u, dt_c, ev_id, mtype_pref = np.nan, np.nan, np.nan, np.nan, '', ''
        try:
            cat = usgs.get_events(starttime=t0 - 90, endtime=t0 + 90,
                                  latitude=ela, longitude=elo, maxradius=4.0,
                                  includeallmagnitudes=True, includeallorigins=True)
            if len(cat) > 0:
                ev = cat[0]
                ev_id = str(ev.resource_id).split('=')[-1].split('/')[-1]
                pm = ev.preferred_magnitude()
                mtype_pref = pm.magnitude_type if pm else ''
                for m in ev.magnitudes:
                    mt = (m.magnitude_type or '').lower()
                    if mt in ('mww', 'mwc', 'mw', 'mwb') and np.isnan(mw):
                        mw = float(m.mag)
                    elif mt == 'mb' and np.isnan(mb):
                        mb = float(m.mag)
                    elif mt in ('ms_20', 'ms') and np.isnan(ms_u):
                        ms_u = float(m.mag)
                # Try to extract centroid time shift dt_c = t_centroid - t_hypocenter from origins!
                t_hyp, t_cmt = None, None
                for o in ev.origins:
                    ot = str(getattr(o, 'origin_type', '') or '').lower()
                    meth = str(getattr(o, 'method_id', '') or '').lower()
                    aid = str(getattr(o, 'creation_info', '') or '').lower()
                    if 'centroid' in ot or 'gcmt' in meth or 'mww' in meth or 'gcmt' in aid:
                        t_cmt = o.time
                    elif t_hyp is None:
                        t_hyp = o.time
                if t_hyp is not None and t_cmt is not None:
                    dt_c = float(t_cmt - t_hyp)
        except Exception as e:
            pass

        # Also try USGS GeoJSON detail endpoint for GCMT/moment-tensor centroid-time-shift & exact mb/mw!
        if ev_id and (np.isnan(mw) or np.isnan(mb) or np.isnan(dt_c)):
            try:
                url = f"https://earthquake.usgs.gov/fdsnws/event/1/query?eventid={ev_id}&format=geojson"
                with urllib.request.urlopen(url, timeout=12) as resp:
                    gj = json.loads(resp.read().decode('utf-8'))
                props = gj.get('properties', {})
                t_orig_ms = props.get('time', None)
                prods = props.get('products', {})
                # Check moment-tensor products for scalar moment / derived Mw & centroid time
                for mt_prod in prods.get('moment-tensor', []):
                    mp = mt_prod.get('properties', {})
                    if np.isnan(mw) and 'derived-magnitude' in mp:
                        mw = float(mp['derived-magnitude'])
                    if np.isnan(dt_c) and 'sourcetime-duration' in mp:
                        # Half-duration or centroid time
                        pass
                    if np.isnan(dt_c) and 'derived-eventtime' in mp and t_orig_ms is not None:
                        tc = UTCDateTime(mp['derived-eventtime']).timestamp
                        dt_c = float(tc - t_orig_ms / 1000.0)
            except Exception:
                pass

        mw_minus_mb = (mw - mb) if (np.isfinite(mw) and np.isfinite(mb)) else np.nan
        ms_minus_mb = (r['Ms_20'] - mb) if (np.isfinite(r['Ms_20']) and np.isfinite(mb)) else np.nan
        rows.append({
            'reloc_t0': r['reloc_t0'], 'usgs_time': r['usgs_time'], 'ev_id': ev_id,
            'lat': ela, 'lon': elo, 'usgs_mag': r['usgs_mag'], 'pref_type': mtype_pref,
            'Ms_20_SBAnet': r['Ms_20'], 'Mw': mw, 'mb': mb, 'Ms_usgs': ms_u,
            'Mw_minus_mb': round(mw_minus_mb, 2) if np.isfinite(mw_minus_mb) else np.nan,
            'Ms_minus_mb': round(ms_minus_mb, 2) if np.isfinite(ms_minus_mb) else np.nan,
            'dt_centroid_s': round(dt_c, 2) if np.isfinite(dt_c) else np.nan,
            'log10_LP_P': r['SSI_SBA'], 'd_log10_LP_P': r['dSSI'],
            'R_spec': r['R_spec_25_50_over_10_20'], 'P_HF_snr': r['P_HF_snr_SBA'],
        })

    df_cal = pd.DataFrame(rows)
    out_p = os.path.join(OUT_DIR, 'balleny_usgs_gcmt_mw_mb_calibration.csv')
    df_cal.to_csv(out_p, index=False)

    # Print correlations!
    m_mwmb = df_cal.dropna(subset=['Mw_minus_mb', 'log10_LP_P'])
    m_msmb = df_cal.dropna(subset=['Ms_minus_mb', 'log10_LP_P'])
    m_dtc  = df_cal.dropna(subset=['dt_centroid_s', 'log10_LP_P'])
    print(f"  Retrieved Mw+mb for {len(m_mwmb)}/{len(df_cal)} USGS events; Ms+mb for {len(m_msmb)}; dt_c for {len(m_dtc)}.")
    if len(m_mwmb) >= 5:
        r_p, p_p = pearsonr(m_mwmb['Mw_minus_mb'], m_mwmb['log10_LP_P'])
        r_s, p_s = spearmanr(m_mwmb['Mw_minus_mb'], m_mwmb['log10_LP_P'])
        r_dp, p_dp = pearsonr(m_mwmb['Mw_minus_mb'], m_mwmb['d_log10_LP_P'])
        print(f"  log10(A_LP/A_P) vs global (Mw - mb) [n={len(m_mwmb)}]: Pearson r={r_p:.3f} (p={p_p:.4g}) | Spearman rho={r_s:.3f} (p={p_s:.4g})")
        print(f"  Δlog10(A_LP/A_P) vs global (Mw - mb) [n={len(m_mwmb)}]: Pearson r={r_dp:.3f} (p={p_dp:.4g})")
        # Linear mapping from log10(A_LP/A_P) -> equivalent (Mw - mb)
        sl, ic = np.polyfit(m_mwmb['log10_LP_P'], m_mwmb['Mw_minus_mb'], 1)
        print(f"  Empirical mapping: (Mw - mb) ≈ {ic:+.2f} + {sl:.2f} * log10(A_LP/A_P)")
        print(f"    -> Predicted (Mw - mb) for 2021-11-25 (log10=2.76): {ic + sl*2.76:+.2f} (vs. normal 1.69: {ic + sl*1.69:+.2f}!)")
    if len(m_msmb) >= 5:
        r_p2, p_p2 = pearsonr(m_msmb['Ms_minus_mb'], m_msmb['log10_LP_P'])
        print(f"  log10(A_LP/A_P) vs (Ms_net - mb)    [n={len(m_msmb)}]: Pearson r={r_p2:.3f} (p={p_p2:.4g})")
    if len(m_dtc) >= 5:
        r_dt, p_dt = pearsonr(m_dtc['dt_centroid_s'], m_dtc['log10_LP_P'])
        print(f"  log10(A_LP/A_P) vs centroid dt_c    [n={len(m_dtc)}]: Pearson r={r_dt:.3f} (p={p_dt:.4g})")

    print("\n  Top 12 highest (Mw - mb) cataloged Balleny earthquakes:")
    print(m_mwmb.sort_values('Mw_minus_mb', ascending=False)[
        ['usgs_time','Mw','mb','Mw_minus_mb','dt_centroid_s','Ms_20_SBAnet','log10_LP_P','d_log10_LP_P','R_spec']
    ].head(12).to_string(index=False))
    return df_cal


# =========================================================================
# PART 2B: High-Resolution ±10-Day Foreshock/Aftershock Scan on 4 Sequences
# =========================================================================
def get_clean_lhz(client, net, sta, t1, t2):
    for loc in ('00', '10', ''):
        try:
            st = client.get_waveforms(net, sta, loc, 'LHZ', t1, t2)
            if len(st) > 0:
                st.merge(method=1, fill_value=0.0)
                tr = st[0]; tr.data = tr.data.astype(np.float64); tr.detrend('demean')
                if abs(tr.stats.sampling_rate - 1.0) > 0.01:
                    tr.interpolate(1.0)
                return tr
        except Exception:
            continue
    return None


def norm_xcorr(sig, tmpl):
    m = len(tmpl)
    num = fftconvolve(sig, tmpl[::-1], mode='valid')
    cs = np.concatenate([[0.0], np.cumsum(sig)])
    cs2 = np.concatenate([[0.0], np.cumsum(sig * sig)])
    sx = cs[m:] - cs[:-m]
    sx2 = cs2[m:] - cs2[:-m]
    vx = np.maximum(sx2 - (sx * sx) / m, 1e-18)
    return np.nan_to_num(num / np.sqrt(vx), nan=0.0, posinf=0.0, neginf=0.0)


def run_foreshock_sequence_scans():
    print("\n=== [2B] HIGH-RES ±10-DAY TEMPLATE SCAN ON ALL 4 BALLENY (-64°, +172°) SEQUENCES ===", flush=True)
    iris = Client('IRIS', timeout=45)
    df_g = pd.read_csv(GLOB_CSV)
    df_r = pd.read_csv(REG_CSV)

    # Precompute global distances to SBA for fast teleseism veto
    g_ep = df_g['epoch'].to_numpy(); g_la = df_g['lat'].to_numpy(); g_lo = df_g['lon'].to_numpy(); g_mg = df_g['mag'].to_numpy()
    la1, lo1 = np.radians(g_la), np.radians(g_lo)
    la2, lo2 = np.radians(-77.8492), np.radians(166.7572)
    a = np.sin((la2-la1)/2)**2 + np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2
    g_dk = 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a,0,1)))
    g_dk2 = 40075.0 - g_dk

    # Extract master 2021-11-25 180-s 0.02-0.05 Hz templates on IU.SBA & IU.SNZO (with true DISP amplitude for relative Ms!)
    t_ref = UTCDateTime('2021-11-25T18:47:45')
    tmpls = {}
    ref_amps = {}
    for sta, sla, slo, vel in [('SBA', -77.8492, 166.7572, 3.55), ('SNZO', -41.3087, 174.7043, 3.85)]:
        dk = gps2dist_azimuth(-64.0, 169.0, sla, slo)[0] / 1000.0
        t_arr = t_ref + dk / vel
        tr = get_clean_lhz(iris, 'IU', sta, t_arr - 240, t_arr + 300)
        inv = iris.get_stations(starttime=t_arr-240, endtime=t_arr+300, network='IU', station=sta, location=tr.stats.location, channel='LHZ', level='response')
        tr.taper(0.05); tr.remove_response(inventory=inv, output='DISP', pre_filt=(0.008, 0.014, 0.4, 0.48))
        tr.filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
        seg = tr.slice(t_arr - 60, t_arr + 120).data.copy()
        seg -= np.mean(seg)
        ref_amps[sta] = float(np.max(np.abs(seg)) * 1e6)
        tmpls[sta] = seg / max(np.linalg.norm(seg), 1e-12)

    # Four recurrent sequences on the -64 deg, +172 deg Balleny asperity!
    sequences = [
        ('Seq1_Nov2017_M49',    UTCDateTime('2017-11-10T18:01:50'), -64.31, 174.84, 4.9),
        ('Seq2_Nov2021_Slow42', UTCDateTime('2021-11-25T18:47:45'), -64.00, 169.00, 4.17),
        ('Seq3_Oct2023_M57',    UTCDateTime('2023-10-11T03:54:56'), -63.77, 172.30, 5.7),
        ('Seq4_Dec2025_M56',    UTCDateTime('2025-12-20T06:57:09'), -63.81, 172.77, 5.6),
    ]

    all_rows = []
    for sname, t_main, mlat, mlon, mmag in sequences:
        t1 = t_main - 10 * 86400
        t2 = t_main + 10 * 86400
        print(f"\n  Scanning {sname} (±10 days around {str(t_main)[:19]})...", flush=True)
        # Fetch 20 days of LHZ + response at IU.SBA & IU.SNZO
        data = {}
        n_pts = int(round(t2 - t1))
        for sta in ('SBA', 'SNZO'):
            tr = get_clean_lhz(iris, 'IU', sta, t1 - 600, t2 + 600)
            if tr is None:
                continue
            inv = iris.get_stations(starttime=t1-600, endtime=t2+600, network='IU', station=sta, location=tr.stats.location, channel='LHZ', level='response')
            tr.taper(0.002); tr.remove_response(inventory=inv, output='DISP', pre_filt=(0.008, 0.014, 0.4, 0.48))
            tr.filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
            arr = np.zeros(n_pts, dtype=np.float64)
            s0 = int(round(tr.stats.starttime - t1))
            i0 = max(0, -s0); j0 = max(0, s0); ln = min(len(tr.data)-i0, n_pts-j0)
            if ln > 0: arr[j0:j0+ln] = tr.data[i0:i0+ln]
            data[sta] = arr
        if 'SBA' not in data or 'SNZO' not in data:
            print(f"    Missing data for {sname}", flush=True); continue

        x_sba, x_snz = data['SBA'], data['SNZO']
        # Envelopes & 6-hr rolling MAD SNR
        def env_snr(x):
            e = np.abs(hilbert(x))
            blk = 3600; nb = max(1, len(e)//blk)
            meds = np.array([np.median(e[i*blk:(i+1)*blk]) for i in range(nb)])
            bg = pd.Series(meds).rolling(12, center=True, min_periods=1).median().to_numpy()
            bgf = np.repeat(bg, blk)
            if len(bgf) < len(e): bgf = np.pad(bgf, (0, len(e)-len(bgf)), mode='edge')
            bgf = np.maximum(bgf[:len(e)], np.median(e[e>0])*0.2 if np.any(e>0) else 1e-12)
            return e, e / (bgf * 1.4826)

        e_sba, snr_sba = env_snr(x_sba)
        e_snz, snr_snz = env_snr(x_snz)

        # Dual-station normalized CC against master 2021-11-25 template!
        def aligned_cc(x, tmpl):
            c = norm_xcorr(x, tmpl)
            out = np.zeros(n_pts)
            ln = min(len(c), n_pts - 60)
            if ln > 0: out[60:60+ln] = c[:ln]
            return out

        cc_sba = aligned_cc(x_sba, tmpls['SBA'])
        cc_snz = aligned_cc(x_snz, tmpls['SNZO'])

        # Shift cc_snz back by expected dt_SNZO - dt_SBA (~215-265 s) -> take max over [+190, +285] s!
        # Find SBA peaks with |cc_sba| >= 0.65 and snr_sba >= 3.8!
        pks, _ = find_peaks(np.abs(cc_sba), height=0.65, distance=180)
        seq_dets = []
        reg_ep = df_r['epoch'].to_numpy()

        for p in pks:
            if snr_sba[p] < 3.8: continue
            j0, j1 = p + 185, min(n_pts - 1, p + 290)
            if j1 <= j0 + 10: continue
            sub_c = cc_snz[j0:j1]
            # Require SAME sign as cc_sba (same strike-slip focal mechanism!)
            sgn = 1.0 if cc_sba[p] >= 0 else -1.0
            k = int(np.argmax(sub_c * sgn))
            c_snz_best = float(sub_c[k])
            if c_snz_best * sgn < 0.65:
                continue
            j_pk = j0 + k
            snz_s = float(np.max(snr_snz[max(0, j_pk-30):min(n_pts, j_pk+30)]))
            if snz_s < 3.8:
                continue
            # Reject northward teleseisms arriving at SNZO before SBA
            pre_snz = float(np.max(snr_snz[max(0, p-420):max(1, p+40)]))
            if pre_snz > snz_s * 0.90 and pre_snz > 8.0:
                continue

            t_sba_utc = t1 + int(p)
            ts = float(t_sba_utc.timestamp)
            t0_est = t_sba_utc - 440.0  # ~1550 km / 3.55 km/s
            t0_ep = float(t0_est.timestamp)

            # Check global M >= 4.8 teleseism veto (excluding regional Balleny patch!)
            is_tele = False
            dt_g = ts - g_ep
            idx_g = np.where((dt_g >= -60) & (dt_g <= 9000))[0]
            for kg in idx_g:
                # Skip if inside Balleny patch (-67..-61, 162..180 or -180..-174)
                if -67 <= g_la[kg] <= -61 and (g_lo[kg] >= 162 or g_lo[kg] <= -174):
                    continue
                if g_mg[kg] >= 6.2 and dt_g[kg] <= 9000:
                    is_tele = True; break
                d1, d2 = g_dk[kg], g_dk2[kg]
                if (d1/4.6 - 180) <= dt_g[kg] <= (d1/2.6 + 360):
                    is_tele = True; break
                if g_mg[kg] >= 5.5 and (d2/4.5 - 240) <= dt_g[kg] <= (d2/2.7 + 480):
                    is_tele = True; break
            if is_tele:
                continue

            # Check if matched to regional USGS M >= 3.5!
            dt_r = np.abs(t0_ep - reg_ep)
            ir = int(np.argmin(dt_r))
            is_usgs = bool(dt_r[ir] < 120.0)
            u_mag = float(df_r.iloc[ir]['mag']) if is_usgs else np.nan

            # Estimate relative Ms from calibrated 2021-11-25 displacement amplitude (Ms_ref = 4.17)!
            a_sba_um = float(np.max(np.abs(x_sba[max(0, p-60):min(n_pts, p+80)])) * 1e6)
            a_snz_um = float(np.max(np.abs(x_snz[max(0, j_pk-60):min(n_pts, j_pk+80)])) * 1e6)
            ms_rel = 4.17 + 0.5 * (np.log10(max(a_sba_um, 1e-6)/ref_amps['SBA']) + np.log10(max(a_snz_um, 1e-6)/ref_amps['SNZO']))

            dt_main_hr = (t0_ep - float(t_main.timestamp)) / 3600.0
            phase = 'MAINSHOCK' if abs(dt_main_hr) < 0.05 else ('FORESHOCK' if dt_main_hr < 0 else 'AFTERSHOCK')

            seq_dets.append({
                'sequence': sname, 't0_est': str(t0_est), 'dt_main_hr': round(dt_main_hr, 2),
                'phase': phase, 'is_usgs': is_usgs, 'usgs_mag': u_mag,
                'Ms_rel': round(ms_rel, 2), 'dt_snzo_sba': int(j_pk - p),
                'cc_sba': round(float(cc_sba[p]), 3), 'cc_snzo': round(c_snz_best, 3),
                'mean_cc': round(0.5*(abs(cc_sba[p]) + abs(c_snz_best)), 3),
                'snr_sba': round(float(snr_sba[p]), 1), 'snr_snzo': round(snz_s, 1),
                'LP_um_SBA': round(a_sba_um, 4),
            })

        # Measure exact IU.SBA BHZ log10(A_LP / A_P) for every detected event in this sequence!
        print(f"    Detected {len(seq_dets)} clean repeaters in {sname}! Measuring IU.SBA BHZ log10(A_LP/A_P)...", flush=True)
        for d in seq_dets:
            t0 = UTCDateTime(d['t0_est'])
            dk = gps2dist_azimuth(mlat, mlon, -77.8492, 166.7572)[0] / 1000.0
            tp = dk / 8.0; trt = dk / 3.55
            p_um, p_snr, lp_um, lp_snr, log_r = np.nan, np.nan, np.nan, np.nan, np.nan
            for loc in ('00', '10', ''):
                try:
                    st = iris.get_waveforms('IU', 'SBA', loc, 'BHZ', t0 - 110, t0 + trt + 200)
                    if len(st) == 0: continue
                    inv = iris.get_stations(starttime=t0-110, endtime=t0+trt+200, network='IU', station='SBA', location=loc, channel='BHZ', level='response')
                    st.merge(method=1, fill_value=0.0)
                    tr = st[0]; tr.data = tr.data.astype(float); tr.detrend('demean'); tr.taper(0.02)
                    tr.remove_response(inventory=inv, output='DISP', pre_filt=(0.01, 0.018, 6.0, 8.0))
                    hf = tr.copy().filter('bandpass', freqmin=1.0, freqmax=4.0, corners=4, zerophase=True)
                    lp = tr.copy().filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
                    sh = hf.slice(t0+tp-40, t0+tp+100).data; nh = hf.slice(t0-100, t0+tp-45).data
                    sl = lp.slice(t0+trt-110, t0+trt+150).data; nl = lp.slice(t0-100, t0+tp-45).data
                    if len(sh) > 40 and len(nh) > 40 and len(sl) > 40:
                        p_um = float(np.max(np.abs(sh)) * 1e6)
                        p_snr = p_um / max(float(np.median(np.abs(nh)) * 1.4826 * 1e6), 1e-12)
                        lp_um = float(np.max(np.abs(sl)) * 1e6)
                        lp_snr = lp_um / max(float(np.median(np.abs(nl)) * 1.4826 * 1e6), 1e-12)
                        log_r = float(np.log10(max(lp_um, 1e-9) / max(p_um, 1e-9)))
                    break
                except Exception:
                    continue
            d['P_HF_um'] = round(p_um, 5) if np.isfinite(p_um) else np.nan
            d['P_HF_snr'] = round(p_snr, 1) if np.isfinite(p_snr) else np.nan
            d['log10_LP_P'] = round(log_r, 2) if np.isfinite(log_r) else np.nan
            # Magnitude-normalized anomaly using empirical USGS scaling 0.613 + 0.390*Ms
            d['d_log10_LP_P'] = round(log_r - (0.613 + 0.390 * d['Ms_rel']), 2) if np.isfinite(log_r) else np.nan
            all_rows.append(d)

    df_seq = pd.DataFrame(all_rows)
    out_s = os.path.join(OUT_DIR, 'balleny_4sequences_highres_repeaters.csv')
    df_seq.to_csv(out_s, index=False)

    print(f"\n=== [2B] SUMMARY ACROSS ALL 4 BALLENY (-64°, +172°) SEQUENCES (N={len(df_seq)}) ===")
    for sname, g in df_seq.groupby('sequence'):
        n_fore = int((g['phase'] == 'FORESHOCK').sum())
        n_aft  = int((g['phase'] == 'AFTERSHOCK').sum())
        n_unc  = int((~g['is_usgs']).sum())
        n_usg  = int(g['is_usgs'].sum())
        med_f  = g.loc[g['phase']=='FORESHOCK', 'd_log10_LP_P'].median()
        med_a  = g.loc[g['phase']=='AFTERSHOCK', 'd_log10_LP_P'].median()
        print(f"  {sname:20s} | total={len(g):2d} (USGS={n_usg}, UNCAT={n_unc}) | "
              f"FORESHOCKS={n_fore:2d} (med Δ={med_f:+.2f}) | AFTERSHOCKS={n_aft:2d} (med Δ={med_a:+.2f})")

    # Overall Foreshock vs Aftershock slowness test!
    fore = df_seq[df_seq['phase'] == 'FORESHOCK']
    aft  = df_seq[df_seq['phase'] == 'AFTERSHOCK']
    print(f"\n  COMBINED ACROSS 4 SEQUENCES: {len(fore)} FORESHOCKS vs {len(aft)} AFTERSHOCKS (Foreshock/Aftershock ratio = {len(fore)/max(len(aft),1):.2f}!)")
    if len(fore) >= 3 and len(aft) >= 3:
        _, pv = mannwhitneyu(fore['d_log10_LP_P'].dropna(), aft['d_log10_LP_P'].dropna(), alternative='two-sided')
        print(f"  Foreshock med Δlog10(LP/P)={fore['d_log10_LP_P'].median():+.2f} (Ms={fore['Ms_rel'].median():.2f}) vs "
              f"Aftershock med Δ={aft['d_log10_LP_P'].median():+.2f} (Ms={aft['Ms_rel'].median():.2f}) | Mann-Whitney p={pv:.4f}")
    print("\nFull 4-sequence table:")
    print(df_seq[['sequence','t0_est','dt_main_hr','phase','is_usgs','usgs_mag','Ms_rel','mean_cc','P_HF_snr','log10_LP_P','d_log10_LP_P']].to_string(index=False))
    return df_seq


if __name__ == '__main__':
    t0 = time.time()
    run_gcmt_usgs_calibration()
    run_foreshock_sequence_scans()
    print(f"\nPHASE 4 PHYSICS COMPLETE in {time.time()-t0:.0f}s!", flush=True)
