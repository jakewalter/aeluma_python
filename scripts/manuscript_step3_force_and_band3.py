#!/usr/bin/env python3
"""
Manuscript Step 3:
  A) 3-Component / Multi-Station Single-Force (CSF) Orientation Analysis for the
     Nov-Dec 2020 Pine Island Glacier Swarm, validated against Pham (2025) csf_az.
  B) Band 3 (0.25-0.70 Hz) 0.31 Hz Pine Island Bay Harmonic Tremor vs. Discrete
     Transients: seasonality (austral open-water vs sea-ice), +/-3 hr episode
     persistence, and 3-component (Z/H) polarization on T2.
"""

import glob
import os
import time
import warnings

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.fft import next_fast_len

warnings.filterwarnings('ignore')

PROJ_DIR = '/scratch2/time/day_volumes'
OUT_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/manuscript_data'
PHAM_CSV = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/pham2025/TableS1.csv'
os.makedirs(OUT_DIR, exist_ok=True)


def run_pig_csf_analysis():
    """
    Invert horizontal single-force azimuth phi_F for Pine Island Glacier glacial earthquakes
    from multi-azimuth Rayleigh (LHZ) + Love (LHT) amplitudes across POLENET (YT) + IU.PMSA.
    Validate directly on Pham (2025) PIG calibration events (which have published csf_az!),
    then apply to the top Nov-Dec 2020 PIG swarm events!
    """
    print("[Step 3A] Running Single-Force (CSF) Radiation Analysis on Pine Island Glacier...", flush=True)
    pig_lat, pig_lon = -75.10, -100.50
    pham = pd.read_csv(PHAM_CSV)
    pham['dt'] = pd.to_datetime(pham['relocated_time'], utc=True).dt.tz_localize(None)
    p_pig = pham[(pham['location_cluster'] == 'Pine Island') & (pham['dt'] >= '2020-01-01') & (pham['dt'] <= '2021-12-31')].copy()
    print(f"  Pham (2025) 2020-2021 Pine Island published csf_az (n={len(p_pig)}): "
          f"vals={p_pig['csf_az'].dropna().round(0).tolist()[:12]}")
    # Circular mean of Pham PIG csf_az (modulo 180 for axis & modulo 360 for direction)
    az_p = np.radians(p_pig['csf_az'].dropna().to_numpy())
    if len(az_p):
        cm360 = (np.degrees(np.arctan2(np.mean(np.sin(az_p)), np.mean(np.cos(az_p)))) + 360) % 360
        cm180 = (0.5 * np.degrees(np.arctan2(np.mean(np.sin(2 * az_p)), np.mean(np.cos(2 * az_p)))) + 180) % 180
        print(f"  Pham (2025) PIG csf_az circular mean: {cm360:.1f} deg (axis {cm180:.1f}/{cm180+180:.1f} deg)")

    iris = Client('IRIS', timeout=30)
    stas = [('YT', 'THUR'), ('YT', 'DNTW'), ('YT', 'BEAR'), ('YT', 'WAIS'), ('YT', 'BYRD'),
            ('YT', 'WHIT'), ('YT', 'HOWD'), ('YT', 'BENN'), ('YT', 'SILY'), ('IU', 'PMSA'), ('IU', 'QSPA')]
    inv = iris.get_stations(starttime=UTCDateTime('2020-01-01'), endtime=UTCDateTime('2021-12-31'),
                            network='YT,IU', station=','.join(s for _, s in stas),
                            channel='LH?', level='response')
    coords = {}
    for net in inv:
        for sta in net:
            coords[(net.code, sta.code)] = (sta.latitude, sta.longitude)

    # Test events: 3 Pham PIG calibration events + 6 top Nov-Dec 2020 PIG swarm events
    test_evs = [
        ('2020-04-15T05:27:23', 'Pham_PIG_20200415', 110.0),
        ('2020-04-23T01:43:02', 'Pham_PIG_20200423', np.nan),
        ('2020-04-27T04:55:45', 'Pham_PIG_20200427', np.nan),
        ('2020-11-04T08:31:00', 'Swarm_20201104', np.nan),
        ('2020-11-09T15:58:29', 'Swarm_20201109', np.nan),
        ('2020-11-11T16:37:29', 'Swarm_20201111', np.nan),
        ('2020-11-12T11:44:57', 'Swarm_20201112', np.nan),
        ('2020-11-19T21:56:10', 'Swarm_20201119', np.nan),
        ('2020-11-24T06:18:30', 'Swarm_20201124', np.nan),
    ]
    # Look up exact Pham csf_az for the 3 Pham events
    for i, (dts, lbl, _) in enumerate(test_evs[:3]):
        t_pd = pd.Timestamp(dts)
        m = p_pig[np.abs((p_pig['dt'] - t_pd).dt.total_seconds()) < 180]
        if len(m):
            test_evs[i] = (dts, lbl, float(m.iloc[0]['csf_az']))

    q_stas = [k for k in stas if k in coords]
    rows = []
    rad_obs_all = []
    for dts, lbl, ph_az in test_evs:
        t = UTCDateTime(dts)
        # Origin is ~55 s before TIME T2 detection (178 km / 3.3 km/s)
        t0 = t - 55.0
        bulk = [(n, s, '*', 'LH?', t0 - 120, t0 + 480) for (n, s) in q_stas]
        try:
            st = iris.get_waveforms_bulk(bulk)
            st.merge(method=1, fill_value=0.0)
        except Exception as e:
            print(f"  {lbl} FDSN err: {e}")
            continue

        # For each station, remove response to DISP, rotate NE/12 -> RT, measure 0.02-0.05 Hz Rayleigh Z & Love T amplitude!
        obs = []
        for (n, s) in q_stas:
            st_s = st.select(network=n, station=s).copy()
            if len(st_s) == 0:
                continue
            sla, slo = coords[(n, s)]
            d_m, az_s, baz_s = gps2dist_azimuth(pig_lat, pig_lon, sla, slo)
            dkm = d_m / 1000.0
            t_arr = t0 + dkm / 3.45
            # Measure vertical Rayleigh Z displacement amplitude (microns) around t_arr [-45, +90 s]
            st_z = st_s.select(channel='LHZ')
            if not len(st_z):
                continue
            try:
                tr_z = st_z[0].copy()
                tr_z.data = tr_z.data.astype(np.float64)
                tr_z.remove_response(inventory=inv, output='DISP', pre_filt=(0.01, 0.018, 0.07, 0.10))
                tr_z.filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
                sig_z = tr_z.slice(t_arr - 45, t_arr + 90).data
                noi_z = tr_z.slice(t0 - 100, t0 + 10).data
                if len(sig_z) < 30 or len(noi_z) < 30:
                    continue
                az_amp = float(np.max(np.abs(sig_z)) * 1e6)
                az_noi = float(np.median(np.abs(noi_z)) * 1.4826 * 1e6)
                snr_z = az_amp / max(az_noi, 1e-12)
                if snr_z < 4.5:
                    continue
                # Geometric spreading correction: A_corr = A_um * sqrt(dkm / 200.0) * exp(0.0002 * dkm)
                a_z_corr = az_amp * np.sqrt(dkm / 200.0)

                # Try Love wave T amplitude if 3 components available
                a_t_corr = np.nan
                if len(st_s) >= 3:
                    try:
                        st_3 = st_s.copy()
                        for trc in st_3:
                            trc.data = trc.data.astype(np.float64)
                        st_3.remove_response(inventory=inv, output='DISP', pre_filt=(0.01, 0.018, 0.07, 0.10))
                        st_3.rotate('->ZNE', inventory=inv)
                        st_3.rotate('NE->RT', back_azimuth=baz_s)
                        st_3.filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
                        tr_t = st_3.select(channel='LHT')[0]
                        sig_t = tr_t.slice(t_arr - 60, t_arr + 80).data
                        if len(sig_t) >= 30:
                            a_t_corr = float(np.max(np.abs(sig_t)) * 1e6 * np.sqrt(dkm / 200.0))
                    except Exception:
                        pass
                obs.append((f"{n}.{s}", az_s, dkm, a_z_corr, a_t_corr, snr_z))
                rad_obs_all.append({'event': lbl, 'station': f"{n}.{s}", 'az_deg': round(az_s, 1),
                                    'dist_km': round(dkm, 0), 'A_Z_corr': round(a_z_corr, 4),
                                    'A_T_corr': round(a_t_corr, 4) if np.isfinite(a_t_corr) else np.nan,
                                    'snr_z': round(snr_z, 1)})
            except Exception:
                continue

        # Fit horizontal single-force axis phi in [0, 180): |A_Z(theta)| = A0 * |cos(theta - phi)|,
        # and jointly |A_T(theta)| = k * A0 * |sin(theta - phi)|!
        if len(obs) >= 4:
            ths = np.radians([o[1] for o in obs])
            azs_v = np.array([o[3] for o in obs])
            ats_v = np.array([o[4] for o in obs])
            has_t = np.isfinite(ats_v)

            phis = np.linspace(0, np.pi, 181)
            best_err, best_phi = 1e9, np.nan
            for phi in phis:
                pred_z = np.abs(np.cos(ths - phi))
                a0_z = np.dot(azs_v, pred_z) / max(np.dot(pred_z, pred_z), 1e-12)
                err = np.mean(((azs_v - a0_z * pred_z) / np.mean(azs_v)) ** 2)
                if has_t.sum() >= 3:
                    pred_t = np.abs(np.sin(ths[has_t] - phi))
                    a0_t = np.dot(ats_v[has_t], pred_t) / max(np.dot(pred_t, pred_t), 1e-12)
                    err += 0.5 * np.mean(((ats_v[has_t] - a0_t * pred_t) / np.mean(ats_v[has_t])) ** 2)
                if err < best_err:
                    best_err = err
                    best_phi = float(np.degrees(phi))
            # Also report the seaward-pointing equivalent (phi vs phi+180; PIG calves WNW ~280-310 deg or ESE ~100-130 deg)
            tz_rat = float(np.nanmedian(ats_v / azs_v)) if has_t.any() else np.nan
            print(f"  {lbl:18s} (n={len(obs)} stas): fitted force axis = {best_phi:5.1f}° / {best_phi+180:5.1f}° "
                  f"(fit_err={best_err:.3f}, med T/Z={tz_rat:.2f}, Pham_csf_az={ph_az})", flush=True)
            rows.append({'event': lbl, 'datetime': dts, 'n_stas': len(obs), 'force_axis_deg': round(best_phi, 1),
                         'force_axis_opp_deg': round(best_phi + 180.0, 1), 'fit_err': round(best_err, 3),
                         'med_T_over_Z': round(tz_rat, 2) if np.isfinite(tz_rat) else np.nan, 'pham_csf_az': ph_az})

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, 'pig_csf_radiation_fits.csv'), index=False)
    pd.DataFrame(rad_obs_all).to_csv(os.path.join(OUT_DIR, 'pig_csf_station_amplitudes.csv'), index=False)


def run_band3_deep_analysis():
    """
    Deep analysis of Band 3 (0.25-0.70 Hz) 0.31 Hz Pine Island Bay harmonic tremor vs.
    discrete regional transients:
      - Monthly seasonality across 2020-2021 (austral open-water Feb-May vs winter sea-ice Jun-Nov!)
      - Multi-hour episode persistence (+/-3 hr around detection on T2 HHZ)
      - 3-component H/V amplitude ratio on T2 (HHZ/HH1/HH2)
    """
    print("\n[Step 3B] Analyzing Band 3 (0.25-0.70 Hz) Seasonality, Multi-Hour Persistence & 3C H/V...", flush=True)
    b3 = pd.read_csv(os.path.join(PROJ_DIR, 'band3_classified_2020_2021.csv'))
    cln = b3[b3['is_regional_candidate'] == True].copy()
    cln['dt'] = pd.to_datetime(cln['datetime'], format='mixed')
    cln['month'] = cln['dt'].dt.month
    cln['ym'] = cln['dt'].dt.to_period('M')

    print("  Clean Band 3 by calendar month (1=Jan..12=Dec) x class:")
    print(cln.groupby(['month', 'b3_class']).size().unstack(fill_value=0).to_string())

    # Open-water / low-sea-ice season in Amundsen Sea (Feb-May) vs heavy sea-ice (Jun-Nov) vs melt (Dec-Jan)
    for cls, g in cln.groupby('b3_class'):
        fm = g['month'].isin([2, 3, 4, 5]).sum()
        jn = g['month'].isin([6, 7, 8, 9, 10, 11]).sum()
        dj = g['month'].isin([12, 1]).sum()
        print(f"  {cls:28s} (n={len(g):2d}): Feb-May(open)={fm:2d}, Jun-Nov(sea-ice)={jn:2d}, Dec-Jan(melt)={dj:2d}")

    # Measure +/-3 hr persistence & 3C H/V ratio on T2 (station WICH / BAUM) for all 70 clean Band 3 events!
    sos_b3 = butter(4, [0.25, 0.70], btype='bandpass', fs=10.0, output='sos')
    pers_hr, hv_rat = [], []
    for _, r in cln.iterrows():
        ds = str(r['date_str'])
        t_ev = UTCDateTime(r['datetime'])
        day_dir = os.path.join(PROJ_DIR, ds)
        # Pick one reliable T2 3C station (WICH, BAUM, or FRST)
        p_h, hv = np.nan, np.nan
        for sta_try in ('WICH', 'BAUM', 'FRST', 'DRSC', 'OKGS'):
            fz = glob.glob(os.path.join(day_dir, f'*{sta_try}*HHZ*'))
            f1 = glob.glob(os.path.join(day_dir, f'*{sta_try}*HH1*'))
            f2 = glob.glob(os.path.join(day_dir, f'*{sta_try}*HH2*'))
            if not fz:
                continue
            try:
                # +/- 3 hours persistence on HHZ (downsample 200 -> 10 Hz via block mean)
                tz0, tz1 = t_ev - 10800.0, t_ev + 10800.0
                stz = read(fz[0], starttime=tz0, endtime=tz1)
                if not len(stz): continue
                stz.merge(method=1, fill_value=0.0)
                trz = stz[0]; trz.data = trz.data.astype(np.float64)
                sr = float(trz.stats.sampling_rate)
                blk = max(1, int(round(sr / 10.0)))
                nb = len(trz.data) // blk
                if nb < 6000: continue
                x10 = trz.data[:nb * blk].reshape(nb, blk).mean(axis=1)
                x10 = sosfiltfilt(sos_b3, x10 - np.mean(x10))
                # 60-s RMS envelope over the 6-hour span
                n_min = len(x10) // 600
                rms_min = np.sqrt(np.mean(x10[:n_min * 600].reshape(n_min, 600) ** 2, axis=1))
                pk_r = float(np.max(rms_min))
                bg_r = float(np.percentile(rms_min, 20))
                # Duration (minutes) above 50% of peak above background
                thr = bg_r + 0.5 * (pk_r - bg_r)
                p_h = round(float(np.sum(rms_min >= thr) / 60.0), 2)  # hours!

                # 3C H/V ratio in +/- 60 s around detection
                if f1 and f2:
                    tw0, tw1 = t_ev - 90.0, t_ev + 90.0
                    s1 = read(f1[0], starttime=tw0, endtime=tw1); s1.merge(method=1, fill_value=0.0)
                    s2 = read(f2[0], starttime=tw0, endtime=tw1); s2.merge(method=1, fill_value=0.0)
                    sz = read(fz[0], starttime=tw0, endtime=tw1); sz.merge(method=1, fill_value=0.0)
                    if len(s1) and len(s2) and len(sz):
                        def rms_b3(tr_):
                            d = tr_.data.astype(np.float64)
                            nb_ = len(d) // blk
                            x_ = sosfiltfilt(sos_b3, d[:nb_ * blk].reshape(nb_, blk).mean(axis=1))
                            return float(np.sqrt(np.mean(x_[200:-200] ** 2)))
                        rz, r1, r2 = rms_b3(sz[0]), rms_b3(s1[0]), rms_b3(s2[0])
                        if rz > 0:
                            hv = round(float(np.hypot(r1, r2) / rz), 2)
                break
            except Exception:
                continue
        pers_hr.append(p_h); hv_rat.append(hv)

    cln['episode_dur_hr'] = pers_hr
    cln['hv_ratio_T2'] = hv_rat
    out_p = os.path.join(OUT_DIR, 'band3_clean_seasonality_hv.csv')
    cln.to_csv(out_p, index=False)
    print("\n  Band 3 Multi-Hour Persistence & 3C H/V Ratio by Class (medians):")
    print(cln.groupby('b3_class')[['episode_dur_hr', 'hv_ratio_T2', 'crest_factor', 'f_peak_hz']].median().round(2).to_string())
    print(f"  Saved: {out_p}", flush=True)


if __name__ == '__main__':
    t0 = time.time()
    run_pig_csf_analysis()
    run_band3_deep_analysis()
    print(f"\n[Step 3] All analyses complete in {time.time()-t0:.1f}s!", flush=True)
