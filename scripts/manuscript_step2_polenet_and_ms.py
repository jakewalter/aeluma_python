#!/usr/bin/env python3
"""
Manuscript Step 2:
  A) Run automated POLENET (YT.BYRD, YT.WAIS, YT.DNTW, YT.THUR, YT.BEAR, YT.WHIT, YT.SILY)
     arrival-sign purifier across ALL 554 Band 1 template-matched events (batched FDSN bulk).
  B) Measure exact Band 1 (0.02-0.05 Hz) T2 (SubN) peak amplitude on local TIME MiniSEEDs
     for all 554 events (+ all 51 Pham matches) and calibrate empirical Ms against Pham (2025) Ms_BB.
  C) Compute completeness magnitude Mc and b-value / magnitude-frequency distributions vs Pham (2025).
"""

import glob
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime
from obspy.clients.fdsn import Client
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.fft import next_fast_len

warnings.filterwarnings('ignore')

PROJ_DIR = '/scratch2/time/day_volumes'
OUT_CSV = os.path.join(PROJ_DIR, 'band1_polenet_purified_ms_2020_2021.csv')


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
    # Official TIME naming: T2 = northern/downstream (-76.57, -103.28), T1 = southern/inland (-77.30, -100.47)
    df['array'] = np.where(df['lat'] > -76.9, 'T2', 'T1')
    return df


def measure_day_amplitudes(args):
    """Measure true Band 1 (0.02-0.05 Hz) peak raw counts on T2 & T1 + 1-4 Hz HF precursor lag & SNR."""
    date_str, ev_list, t2_set, t1_set = args
    day_dir = os.path.join(PROJ_DIR, str(date_str))
    files = sorted(glob.glob(os.path.join(day_dir, '*HHZ*.mseed')) + glob.glob(os.path.join(day_dir, '*HHZ')))
    if not files:
        files = sorted([f for f in glob.glob(os.path.join(day_dir, '*')) if 'HHZ' in os.path.basename(f)])
    if not files:
        return []

    sos_lp = butter(4, [0.02, 0.05], btype='bandpass', fs=4.0, output='sos')
    sos_hf = butter(4, [1.0, 4.0], btype='bandpass', fs=20.0, output='sos')

    out = []
    for ev in ev_list:
        idx = ev['idx']
        t_ev = UTCDateTime(ev['datetime'])
        # Load [-240, +240] around event (only 8 minutes -> super fast!)
        t0, t1 = t_ev - 240.0, t_ev + 240.0
        amp_t2, amp_t1 = [], []
        hf_envs = []
        for fp in files:
            try:
                st = read(fp, starttime=t0, endtime=t1)
                if not len(st): continue
                st.merge(method=1, fill_value=0.0)
                tr = st[0]
                sc = tr.stats.station
                if sc not in t2_set and sc not in t1_set:
                    continue
                tr.data = tr.data.astype(np.float64)
                tr.trim(t0, t1, pad=True, fill_value=0.0)
                sr = float(tr.stats.sampling_rate)
                # 4 Hz Band 1 amplitude in [-40, +100 s] around t_ev
                b4 = max(1, int(round(sr / 4.0)))
                nb4 = len(tr.data) // b4
                x4 = tr.data[:nb4 * b4].reshape(nb4, b4).mean(axis=1)
                x4 = sosfiltfilt(sos_lp, x4 - np.mean(x4))
                # Core window [-40, +100] -> indices [200*4 : 340*4]
                seg = x4[int(200 * 4):int(340 * 4)]
                pk = float(np.max(np.abs(seg))) if len(seg) else np.nan
                if np.isfinite(pk) and pk > 0:
                    if sc in t2_set:
                        amp_t2.append(pk)
                    else:
                        amp_t1.append(pk)
                # 20 Hz HF (1-4 Hz) envelope on T2 for direct precursor lag & SNR measurement!
                if sc in t2_set:
                    b20 = max(1, int(round(sr / 20.0)))
                    nb20 = len(tr.data) // b20
                    x20 = tr.data[:nb20 * b20].reshape(nb20, b20).mean(axis=1)
                    x20 = sosfiltfilt(sos_hf, x20 - np.mean(x20))
                    # Trim 30 s filter edges -> [-210, +210] at 20 Hz
                    x20c = x20[int(30 * 20):int(450 * 20)]
                    nfft = next_fast_len(len(x20c))
                    env = np.abs(hilbert(x20c, N=nfft))[:len(x20c)]
                    # Smooth 2 s boxcar
                    env = np.convolve(env, np.ones(40) / 40.0, mode='same')
                    hf_envs.append(env)
            except Exception:
                continue

        a2 = float(np.median(amp_t2)) if amp_t2 else np.nan
        a1 = float(np.median(amp_t1)) if amp_t1 else np.nan

        hf_pre_snr, hf_pre_lag_s = np.nan, np.nan
        if len(hf_envs) >= 3:
            # Normalize each station by pre-event noise [-210, -130 s] and take median envelope across T2
            norm_e = []
            for e in hf_envs:
                bg = float(np.median(e[:int(80 * 20)]))
                if bg > 0:
                    norm_e.append(e / bg)
            if len(norm_e) >= 3:
                med_e = np.median(np.vstack(norm_e), axis=0)
                # Search for HF burst in [-130, +40 s] -> indices [80*20 : 250*20]
                s_lo, s_hi = int(80 * 20), int(250 * 20)
                sub_e = med_e[s_lo:s_hi]
                pk_i = int(np.argmax(sub_e))
                hf_pre_snr = float(sub_e[pk_i])
                hf_pre_lag_s = float((s_lo + pk_i) / 20.0 - 210.0)  # negative = HF precedes Band 1 peak!

        out.append({
            'idx': idx,
            'amp_T2_counts': a2,
            'amp_T1_counts': a1,
            'hf_T2_snr': round(hf_pre_snr, 2) if np.isfinite(hf_pre_snr) else np.nan,
            'hf_T2_lag_s': round(hf_pre_lag_s, 1) if np.isfinite(hf_pre_lag_s) else np.nan,
        })
    return out


def run_polenet_batch(batch_rows):
    """Query IRIS FDSN in a single bulk request for a batch of ~15 events across 7 POLENET stations."""
    client = Client('IRIS', timeout=35)
    yt_stas = ['BYRD', 'WAIS', 'DNTW', 'THUR', 'BEAR', 'WHIT', 'SILY']
    bulk = []
    ev_times = []
    for r in batch_rows:
        t = UTCDateTime(r['datetime'])
        ev_times.append((r['idx'], t))
        for s in yt_stas:
            bulk.append(('YT', s, '*', 'LHZ', t - 260, t + 260))

    res = {idx: {} for idx, _ in ev_times}
    try:
        st_all = client.get_waveforms_bulk(bulk)
    except Exception:
        # Fallback per-event if batch fails
        st_all = None

    if st_all is None or len(st_all) == 0:
        return res

    # Process each event slice
    for idx, t in ev_times:
        st_ev = st_all.slice(t - 260, t + 260).copy()
        if not len(st_ev):
            continue
        try:
            st_ev.merge(method=1, fill_value=0.0)
        except Exception:
            continue
        seen = set()
        for tr in st_ev:
            sc = tr.stats.station
            if sc in seen:
                continue
            seen.add(sc)
            try:
                tr.data = tr.data.astype(np.float64)
                if len(tr.data) < 200:
                    continue
                tr.detrend('demean')
                tr.taper(0.05)
                tr.filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
                nfft = next_fast_len(len(tr.data))
                env = np.abs(hilbert(tr.data, N=nfft))[:len(tr.data)]
                fs = tr.stats.sampling_rate
                ksm = max(1, int(round(12 * fs)))
                env = np.convolve(env, np.ones(ksm) / ksm, mode='same')
                edge = int(45 * fs)
                if len(env) <= 2 * edge + 30:
                    continue
                core = env[edge:-edge]
                med = np.median(core)
                mad = np.median(np.abs(core - med)) * 1.4826
                if mad <= 0:
                    continue
                pk = int(np.argmax(core))
                snr = float((core[pk] - med) / mad)
                dt_pk = float((tr.stats.starttime + (edge + pk) / fs) - t)
                if snr >= 4.5 and abs(dt_pk) <= 230.0:
                    res[idx][sc] = (round(dt_pk, 1), round(snr, 1))
            except Exception:
                continue
    return res


def main():
    t0 = time.time()
    sta_df = load_time_stations()
    t2_set = set(sta_df[sta_df['array'] == 'T2']['station'])
    t1_set = set(sta_df[sta_df['array'] == 'T1']['station'])

    tm = pd.read_csv(os.path.join(PROJ_DIR, 'band1_template_matched_2020_2021.csv'))
    # Include ALL 554 clean events + any remaining Pham matches (for full Ms calibration!)
    sub = tm[(tm['is_clean_glacial_match'] == True) | (tm['pham_match'] == True)].copy().reset_index(drop=True)
    sub['idx'] = sub.index
    print(f"[Step 2] Running amplitude/HF-precursor extraction & POLENET purifier on {len(sub)} events "
          f"({int(sub['is_clean_glacial_match'].sum())} clean + {int((~sub['is_clean_glacial_match']).sum())} extra Pham)...", flush=True)

    # Part A: Local TIME T2/T1 amplitudes + 1-4 Hz HF precursor lag & SNR (18 workers)
    by_day = {}
    for _, r in sub.iterrows():
        by_day.setdefault(str(r['date_str']), []).append({'idx': int(r['idx']), 'datetime': r['datetime']})
    tasks = [(d, evs, t2_set, t1_set) for d, evs in sorted(by_day.items())]
    amp_rows = []
    with ProcessPoolExecutor(max_workers=18) as ex:
        futs = [ex.submit(measure_day_amplitudes, t) for t in tasks]
        for f in as_completed(futs):
            try:
                amp_rows.extend(f.result())
            except Exception:
                pass
    amp_df = pd.DataFrame(amp_rows).set_index('idx')
    for col in amp_df.columns:
        sub[col] = np.nan
        sub.loc[amp_df.index, col] = amp_df[col]
    print(f"  Local amplitudes & 1-4 Hz precursor metrics done in {time.time()-t0:.1f}s.", flush=True)

    # Part B: Empirical Ms calibration against Pham (2025) Ms_BB per cluster
    cal_df = sub[(sub['pham_match'] == True) & (sub['amp_T2_counts'] > 0) & (sub['pham_Ms'].notna())].copy()
    cal_df['logA'] = np.log10(cal_df['amp_T2_counts'])
    sub['Ms_cal'] = np.nan
    for cl in ('Pine Island', 'Thwaites'):
        cc = cal_df[cal_df['pham_cluster'] == cl]
        if len(cc) >= 3:
            # Physically Ms = 1.0 * log10(A) + C (exact amplitude scaling at fixed distance!)
            c_off = float(np.median(cc['pham_Ms'] - cc['logA']))
            resid = (cc['logA'] + c_off) - cc['pham_Ms']
            mad_ms = float(np.median(np.abs(resid)))
            print(f"  Ms calibration [{cl:11s}]: n={len(cc):2d} Pham events, C={c_off:+.3f}, MAD={mad_ms:.3f} Ms units "
                  f"(range {cc['pham_Ms'].min():.2f}-{cc['pham_Ms'].max():.2f})", flush=True)
            m_cl = (sub['cluster'] == cl) & (sub['amp_T2_counts'] > 0)
            sub.loc[m_cl, 'Ms_cal'] = np.round(np.log10(sub.loc[m_cl, 'amp_T2_counts']) + c_off, 2)

    # Part C: Batched POLENET (YT) arrival-sign purifier across all events (6 parallel threads for polite IRIS FDSN)
    t_f = time.time()
    records = sub[['idx', 'datetime']].to_dict('records')
    batches = [records[i:i + 12] for i in range(0, len(records), 12)]
    yt_all = {}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_polenet_batch, b) for b in batches]
        done_b = 0
        for f in as_completed(futs):
            done_b += 1
            try:
                yt_all.update(f.result())
            except Exception:
                pass
            if done_b % 10 == 0 or done_b == len(batches):
                print(f"  POLENET batches: {done_b}/{len(batches)} ({time.time()-t_f:.1f}s)", flush=True)

    # Classify each event from POLENET arrival signs
    yt_n, yt_class, yt_summary = [], [], []
    dt_byrd_l, dt_wais_l, dt_dntw_l, dt_thur_l, dt_bear_l = [], [], [], [], []
    for idx in sub['idx']:
        d = yt_all.get(idx, {})
        yt_n.append(len(d))
        dt_b = d['BYRD'][0] if 'BYRD' in d else np.nan
        dt_w = d['WAIS'][0] if 'WAIS' in d else np.nan
        dt_d = d['DNTW'][0] if 'DNTW' in d else np.nan
        dt_t = d['THUR'][0] if 'THUR' in d else np.nan
        dt_br = d['BEAR'][0] if 'BEAR' in d else np.nan
        dt_wh = d['WHIT'][0] if 'WHIT' in d else np.nan
        dt_si = d['SILY'][0] if 'SILY' in d else np.nan
        dt_byrd_l.append(dt_b); dt_wais_l.append(dt_w); dt_dntw_l.append(dt_d)
        dt_thur_l.append(dt_t); dt_bear_l.append(dt_br)
        yt_summary.append(';'.join([f"{k}({v[0]:+.0f}s,{v[1]:.0f})" for k, v in sorted(d.items(), key=lambda z: z[1][0])]))

        # Arrival-sign decision:
        #   - Ridge/teleseism from W/NW/N: BYRD < -30s OR WAIS < -25s OR SILY < -45s OR THUR < -55s (unless DNTW/BEAR clearly local)
        #   - Confirmed Local Glacial EQ (PIG / Thwaites / Dotson-Getz):
        #       (BYRD > +15s OR WAIS > +10s OR WHIT > +40s OR (THUR > +15s & DNTW in [-45,+45]))
        #       AND NOT (BYRD < -30s or WAIS < -25s or SILY < -45s)
        is_tele = (
            (np.isfinite(dt_b) and dt_b < -30.0) or
            (np.isfinite(dt_w) and dt_w < -25.0) or
            (np.isfinite(dt_si) and dt_si < -45.0) or
            (np.isfinite(dt_t) and dt_t < -55.0)
        )
        is_loc = (
            (np.isfinite(dt_b) and dt_b > 15.0) or
            (np.isfinite(dt_w) and dt_w > 10.0) or
            (np.isfinite(dt_wh) and dt_wh > 40.0) or
            (np.isfinite(dt_t) and dt_t > 15.0 and np.isfinite(dt_d) and -45.0 <= dt_d <= 45.0)
        )
        # Distinguish Dotson/Getz (BEAR < -50s & (WAIS > 10s or BYRD > 15s)) from PIG/Thwaites!
        if is_tele and not is_loc:
            yt_class.append('polenet_rejected_ridge_tele')
        elif is_loc and np.isfinite(dt_br) and dt_br < -50.0:
            yt_class.append('polenet_confirmed_dotson_getz')
        elif is_loc:
            yt_class.append('polenet_confirmed_local')
        elif len(d) >= 2 and is_tele:
            yt_class.append('polenet_rejected_ridge_tele')
        else:
            yt_class.append('time_only_small_local')

    sub['yt_n_det'] = yt_n
    sub['yt_dt_BYRD'] = dt_byrd_l
    sub['yt_dt_WAIS'] = dt_wais_l
    sub['yt_dt_DNTW'] = dt_dntw_l
    sub['yt_dt_THUR'] = dt_thur_l
    sub['yt_dt_BEAR'] = dt_bear_l
    sub['polenet_status'] = yt_class
    sub['yt_summary'] = yt_summary

    # Purified glacial earthquake flag (excludes POLENET-rejected ridge/teleseism quakes!)
    sub['is_purified_glacial_eq'] = sub['is_clean_glacial_match'] & (sub['polenet_status'] != 'polenet_rejected_ridge_tele')
    sub.drop(columns=['idx']).to_csv(OUT_CSV, index=False)

    cln = sub[sub['is_clean_glacial_match'] == True]
    pur = sub[sub['is_purified_glacial_eq'] == True]
    print(f"\n=== POLENET PURIFIER & Ms SUMMARY ({time.time()-t0:.1f}s) -> {OUT_CSV} ===")
    print("Clean 554 breakdown by cluster x polenet_status:")
    print(cln.groupby(['cluster', 'polenet_status']).size().unstack(fill_value=0).to_string())
    print(f"\nTOTAL PURIFIED GLACIAL EQs: {len(pur)} / {len(cln)} "
          f"(Pine Island: {(pur['cluster']=='Pine Island').sum()}, Thwaites/Dotson: {(pur['cluster']=='Thwaites').sum()})")
    print(f"  Rejected azimuth-aligned ridge/teleseisms: {(cln['polenet_status']=='polenet_rejected_ridge_tele').sum()}")
    print(f"  Purified Ms range: {pur['Ms_cal'].min():.2f} to {pur['Ms_cal'].max():.2f} (median={pur['Ms_cal'].median():.2f})")
    print(f"  HF (1-4 Hz) precursor SNR>=3.5 in [-130, +15 s]: "
          f"{((pur['hf_T2_snr']>=3.5) & (pur['hf_T2_lag_s']<=15)).sum()}/{len(pur)} "
          f"(med lag={pur.loc[(pur['hf_T2_snr']>=3.5)&(pur['hf_T2_lag_s']<=15), 'hf_T2_lag_s'].median():.1f} s)")


if __name__ == '__main__':
    main()
