#!/usr/bin/env python3
"""
Task 4: Separate Band 3 (0.25-0.70 Hz) Discrete Regional Transients vs.
Sustained Narrowband (0.3-0.5 Hz) Pine Island Bay Harmonic Tremor / Microseism Bursts.

Computes quantitative time-frequency metrics on 10-minute 14-station windows for all
109 non-USGS Band 3 detections (including all 70 clean regional candidates):
  - Envelope duration T50 (FWHM) & T25 (seconds)
  - Crest factor (Peak/Median) & Excess Kurtosis (impulsiveness)
  - Peak frequency f_peak (Hz), Spectral Bandwidth BW_FWHM (Hz), Quality factor Q = f_peak/BW,
    Normalized Spectral Entropy (0=pure tone, 1=white noise in 0.25-0.70 Hz)
  - Cross-band energy ratios: E(1.0-3.0 Hz)/E(Band3) and E(0.02-0.12 Hz)/E(Band3)
"""

import glob
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime
from scipy.signal import hilbert, welch
from scipy.stats import kurtosis
from scipy.fft import next_fast_len

warnings.filterwarnings('ignore')

PROJ_DIR = '/scratch2/time/day_volumes'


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


def analyze_band3_day(args):
    date_str, ev_list, sta_sub_map = args
    day_dir = os.path.join(PROJ_DIR, str(date_str))
    files = sorted(glob.glob(os.path.join(day_dir, '*HHZ*.mseed')) + glob.glob(os.path.join(day_dir, '*HHZ')))
    if not files:
        files = sorted([f for f in glob.glob(os.path.join(day_dir, '*')) if 'HHZ' in os.path.basename(f)])
    if len(files) < 5:
        return []

    t_day0 = UTCDateTime(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}T00:00:00")
    t_day1 = t_day0 + 86400.0
    fs = 10.0  # 10 Hz covers up to 5 Hz cleanly!
    n_day = int(86400 * fs)

    # Load decimated 10 Hz raw broadband traces
    raw_10 = {}
    for fp in files:
        try:
            st = read(fp)
            st.merge(method=1, fill_value=0.0)
            tr = st[0]
            sc = tr.stats.station
            if sc not in sta_sub_map:
                continue
            tr.data = tr.data.astype(np.float64)
            tr.trim(t_day0, t_day1, pad=True, fill_value=0.0)
            sr = float(tr.stats.sampling_rate)
            if abs(sr - 200.0) < 0.5:
                n_use = min(len(tr.data), 86400 * 200)
                n_blk = n_use // 20
                x10 = tr.data[:n_blk * 20].reshape(n_blk, 20).mean(axis=1)
                if len(x10) < n_day:
                    x10 = np.pad(x10, (0, n_day - len(x10)))
                raw_10[sc] = x10[:n_day]
            elif abs(sr - 100.0) < 0.5:
                n_use = min(len(tr.data), 86400 * 100)
                n_blk = n_use // 10
                x10 = tr.data[:n_blk * 10].reshape(n_blk, 10).mean(axis=1)
                if len(x10) < n_day:
                    x10 = np.pad(x10, (0, n_day - len(x10)))
                raw_10[sc] = x10[:n_day]
            else:
                tr.resample(fs)
                if len(tr.data) >= n_day:
                    raw_10[sc] = tr.data[:n_day]
        except Exception:
            continue

    subN_stas = [s for s in sorted(raw_10) if sta_sub_map[s] == 'SubN']
    subS_stas = [s for s in sorted(raw_10) if sta_sub_map[s] == 'SubS']
    if len(subN_stas) < 3:
        return []

    from scipy.signal import butter, sosfiltfilt
    sos_b3 = butter(4, [0.25, 0.70], btype='bandpass', fs=fs, output='sos')
    sos_hf = butter(4, [1.0, 3.0], btype='bandpass', fs=fs, output='sos')
    sos_lp = butter(4, [0.025, 0.12], btype='bandpass', fs=fs, output='sos')

    out = []
    for ev in ev_list:
        row_idx = ev['row_idx']
        t_ev = UTCDateTime(ev['datetime'])
        sec = t_ev - t_day0
        # 10-minute window [-300, +300 s] around Band 3 detection
        i0 = max(0, int(round((sec - 300.0) * fs)))
        i1 = min(n_day, int(round((sec + 300.0) * fs)))
        if i1 - i0 < int(240 * fs):
            continue

        # Compute median envelope across SubN stations in Band 3, HF, LP
        envs_b3, psds_b3 = [], []
        e_b3_list, e_hf_list, e_lp_list = [], [], []
        for sc in subN_stas:
            seg = raw_10[sc][i0:i1]
            seg = seg - seg.mean()
            x_b3 = sosfiltfilt(sos_b3, seg)
            x_hf = sosfiltfilt(sos_hf, seg)
            x_lp = sosfiltfilt(sos_lp, seg)

            nfft = next_fast_len(len(x_b3))
            env = np.abs(hilbert(x_b3, N=nfft))[:len(x_b3)]
            # Smooth envelope with 4 s boxcar
            k4 = int(round(4.0 * fs))
            env_sm = np.convolve(env, np.ones(k4) / k4, mode='same')
            envs_b3.append(env_sm)

            # Core ±60 s around detection peak for PSD & cross-band ratios
            c_mid = int(round((sec - i0 / fs) * fs))
            c0 = max(0, c_mid - int(60 * fs))
            c1 = min(len(x_b3), c_mid + int(60 * fs))
            f_w, p_w = welch(x_b3[c0:c1], fs=fs, nperseg=min(512, c1 - c0))
            psds_b3.append(p_w)

            e_b3_list.append(float(np.mean(x_b3[c0:c1] ** 2)))
            e_hf_list.append(float(np.mean(x_hf[c0:c1] ** 2)))
            e_lp_list.append(float(np.mean(x_lp[c0:c1] ** 2)))

        env_med = np.median(np.vstack(envs_b3), axis=0)
        psd_med = np.median(np.vstack(psds_b3), axis=0)

        # Trim 30 s filter edges for envelope statistics
        edge = int(30 * fs)
        env_core = env_med[edge:-edge]
        # Peak search within ±75 s of reported detection time
        c_mid = int(round((sec - i0 / fs) * fs)) - edge
        p_lo = max(0, c_mid - int(75 * fs))
        p_hi = min(len(env_core), c_mid + int(75 * fs))
        pk_rel = p_lo + int(np.argmax(env_core[p_lo:p_hi]))
        pk_val = float(env_core[pk_rel])
        bg_med = float(np.median(env_core))
        crest_factor = pk_val / bg_med if bg_med > 0 else np.nan
        env_kurt = float(kurtosis(env_core, fisher=True))

        # Duration metrics: total seconds in ±150 s around peak where env >= 50% and >= 35% of peak (above bg)
        d_lo = max(0, pk_rel - int(150 * fs))
        d_hi = min(len(env_core), pk_rel + int(150 * fs))
        sub_e = env_core[d_lo:d_hi]
        thr50 = bg_med + 0.50 * (pk_val - bg_med)
        thr30 = bg_med + 0.30 * (pk_val - bg_med)
        t50_s = float(np.sum(sub_e >= thr50) / fs)
        t30_s = float(np.sum(sub_e >= thr30) / fs)

        # Also measure contiguous burst duration around peak above thr50
        above50 = sub_e >= thr50
        pk_in = pk_rel - d_lo
        l_idx = pk_in
        while l_idx > 0 and above50[l_idx - 1]:
            l_idx -= 1
        r_idx = pk_in
        while r_idx < len(above50) - 1 and above50[r_idx + 1]:
            r_idx += 1
        t50_contig_s = float((r_idx - l_idx + 1) / fs)

        # Spectral metrics inside 0.25-0.70 Hz
        f_mask = (f_w >= 0.25) & (f_w <= 0.70)
        f_sub = f_w[f_mask]
        p_sub = psd_med[f_mask]
        p_norm = p_sub / max(np.sum(p_sub), 1e-30)
        f_peak = float(f_sub[np.argmax(p_sub)])
        p_max = float(np.max(p_sub))
        # Spectral FWHM bandwidth
        df = float(f_sub[1] - f_sub[0]) if len(f_sub) > 1 else 0.02
        bw_fwhm = float(np.sum(p_sub >= 0.5 * p_max) * df)
        q_factor = f_peak / max(bw_fwhm, 0.01)
        # Normalized spectral entropy (0 = single harmonic line, 1 = completely flat broadband)
        spec_ent = float(-np.sum(p_norm * np.log(np.maximum(p_norm, 1e-30))) / np.log(len(p_norm)))

        # Cross-band RMS amplitude ratios (sqrt of energy ratio)
        e_b3 = float(np.median(e_b3_list))
        hf_ratio = float(np.sqrt(np.median(e_hf_list) / max(e_b3, 1e-30)))
        lp_ratio = float(np.sqrt(np.median(e_lp_list) / max(e_b3, 1e-30)))

        # Also measure SubS envelope correlation & lag
        subs_crest = np.nan
        if len(subS_stas) >= 3:
            eS_list = []
            for sc in subS_stas:
                seg = raw_10[sc][i0:i1]
                x_b3 = sosfiltfilt(sos_b3, seg - seg.mean())
                nfft = next_fast_len(len(x_b3))
                env = np.abs(hilbert(x_b3, N=nfft))[:len(x_b3)]
                k4 = int(round(4.0 * fs))
                eS_list.append(np.convolve(env, np.ones(k4)/k4, mode='same')[edge:-edge])
            eS_med = np.median(np.vstack(eS_list), axis=0)
            s_bg = float(np.median(eS_med))
            subs_crest = float(np.max(eS_med[p_lo:min(len(eS_med), p_hi + int(45*fs))]) / max(s_bg, 1e-30))

        out.append({
            'row_idx': row_idx,
            't50_total_s': round(t50_s, 1),
            't50_contig_s': round(t50_contig_s, 1),
            't30_total_s': round(t30_s, 1),
            'crest_factor': round(crest_factor, 2),
            'subs_crest': round(subs_crest, 2) if np.isfinite(subs_crest) else np.nan,
            'env_kurtosis': round(env_kurt, 2),
            'f_peak_hz': round(f_peak, 3),
            'bw_fwhm_hz': round(bw_fwhm, 3),
            'q_factor': round(q_factor, 2),
            'spec_entropy': round(spec_ent, 3),
            'hf_over_b3_ratio': round(hf_ratio, 3),
            'lp_over_b3_ratio': round(lp_ratio, 3),
        })
    return out


def main():
    t0 = time.time()
    sta_df = load_time_stations()
    sta_sub_map = dict(zip(sta_df['station'], sta_df['subarray']))

    b3 = pd.read_csv(os.path.join(PROJ_DIR, 'band3_025_070hz_scan_2020_2021.csv'))
    sub = b3[~b3['usgs_match']].copy()
    sub['row_idx'] = sub.index
    print(f"Analyzing Band 3 time-frequency structure for all {len(sub)} non-USGS events "
          f"({int(sub['is_regional_candidate'].sum())} clean regional candidates)...")

    by_day = {}
    for _, r in sub.iterrows():
        by_day.setdefault(str(r['date_str']), []).append({'row_idx': int(r['row_idx']), 'datetime': r['datetime']})

    tasks = [(d, evs, sta_sub_map) for d, evs in sorted(by_day.items())]
    all_res = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(analyze_band3_day, t) for t in tasks]
        for f in as_completed(futs):
            try:
                all_res.extend(f.result())
            except Exception as e:
                print('Worker error:', e)

    res_df = pd.DataFrame(all_res).set_index('row_idx')
    for col in res_df.columns:
        sub[col] = np.nan
        sub.loc[res_df.index, col] = res_df[col]

    # Classify cleanly using physical impulsiveness (crest_factor, kurtosis, t50_total_s) + spectral narrowness:
    #   - Discrete Regional Transient: impulsive (crest >= 3.8 OR env_kurtosis >= 6.0) AND compact (t50_total_s <= 40 s)
    #                                  OR verified Pham / Flag 6 match!
    #   - Harmonic Tremor / PIB Microseism: sustained / low-crest (crest < 3.4 & env_kurtosis < 5.0)
    #                                       OR narrowband long-duration (t50_total_s >= 45 s & spec_entropy <= 0.85)
    #   - Emergent / Hybrid Burst: intermediate
    def classify_row(r):
        if pd.isna(r['crest_factor']):
            return 'unclassified'
        is_transient = ((r['crest_factor'] >= 3.8 or r['env_kurtosis'] >= 6.0) and r['t50_total_s'] <= 40.0) or bool(r['pham_match']) or bool(r['flag6_match'])
        is_tremor = ((r['crest_factor'] < 3.2 and r['env_kurtosis'] < 4.5) or (r['t50_total_s'] >= 45.0 and r['crest_factor'] < 4.5))
        if is_transient and not (r['t50_total_s'] >= 60.0 and not r['pham_match'] and not r['flag6_match']):
            return 'discrete_transient'
        elif is_tremor:
            return 'harmonic_tremor_microseism'
        else:
            return 'emergent_hybrid'

    sub['b3_class'] = sub.apply(classify_row, axis=1)
    out_csv = os.path.join(PROJ_DIR, 'band3_classified_2020_2021.csv')
    sub.to_csv(out_csv, index=False)

    clean = sub[sub['is_regional_candidate'] == True]
    print(f"\n=== Band 3 Classification Summary ({time.time()-t0:.1f}s) ===")
    print("All non-USGS (n=%d):" % len(sub))
    print(sub['b3_class'].value_counts())
    print("\nClean Regional Candidates (n=%d):" % len(clean))
    print(clean['b3_class'].value_counts())
    print("\nMedian properties by class (clean candidates):")
    cols = ['t50_total_s', 'crest_factor', 'env_kurtosis', 'f_peak_hz', 'bw_fwhm_hz', 'spec_entropy', 'baz_N', 'vel_N', 'semb_N', 'hf_over_b3_ratio', 'lp_over_b3_ratio']
    print(clean.groupby('b3_class')[cols].median().round(3).to_string())
    print(f"\nSaved: {out_csv}")


if __name__ == '__main__':
    main()
