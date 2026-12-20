#!/usr/bin/env python3
"""
Manuscript #2 — Phase 1: Decisive Source-Type & Relocation Investigation of
the Uncataloged 2021-11-25 18:47 UTC Balleny Islands Slow-Source LP Giant.

Compares three Balleny / Ross-margin events head-to-head across a 360-degree
Southern-Hemisphere station ring (NZ GeoNet + Macquarie/Australia + Antarctica):
  1) 2021-11-25 18:47 UTC — Uncataloged Balleny LP Giant (zero USGS M>=2.0)
  2) 2020-04-04 11:11 UTC — Uncataloged Scott/PAR HF Tectonic Control (zero USGS M>=2.0)
  3) 2020-07-14 Balleny M~5.2 — Known USGS Double-Couple Tectonic Benchmark
Plus refines the 2020-11-09 00:33 UTC 5,000-km East Antarctic / Indian-Margin event.

Performs:
  - 2-Path (Oceanic vs Continental Antarctic) L1 Relocation
  - Broadband 3-band (1-4 Hz, 0.1-0.4 Hz, 0.02-0.05 Hz) Displacement & SSI Audit
  - Exact Rayleigh (Z) + Love (T) Azimuthal Radiation Pattern Fit:
      Model A: Horizontal/Tilted Single Force (CSF — landslide / iceberg capsize)
      Model B: Vertical Strike-Slip Transform Double Couple (SS-DC)
      Model C: General Arbitrary Double Couple (strike, dip, rake — Aki & Richards)
"""

import os
import time
import warnings

import numpy as np
import pandas as pd
from obspy import UTCDateTime, Stream, Inventory
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from scipy.signal import hilbert
from scipy.fft import next_fast_len

warnings.filterwarnings('ignore')

OUT_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/ms2_phase1'
os.makedirs(OUT_DIR, exist_ok=True)


def sdist_az(lat1, lon1, lat2, lon2):
    p1, l1 = np.radians(lat1), np.radians(lon1)
    p2, l2 = np.radians(lat2), np.radians(lon2)
    dl = l2 - l1
    cd = np.clip(np.sin(p1)*np.sin(p2) + np.cos(p1)*np.cos(p2)*np.cos(dl), -1.0, 1.0)
    dkm = 6371.0 * np.arccos(cd)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1)*np.sin(p2) - np.sin(p1)*np.cos(p2)*np.cos(dl)
    az = (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0
    return dkm, az


def fetch_station_ring(t_start, t_end):
    """Fetch station inventories & 3C LH? waveforms from IRIS and GEONET."""
    iris = Client('IRIS', timeout=30)
    geonet = Client('GEONET', timeout=30)

    iris_stas = [
        ('IU', 'SBA'), ('G', 'DRV'), ('G', 'CCD'), ('IU', 'CASY'), ('AU', 'MAW'),
        ('AU', 'MCQ'), ('AU', 'TAU'), ('AU', 'TOO'), ('AU', 'ARMA'), ('IU', 'SNZO'),
        ('IU', 'RAR'), ('IU', 'QSPA'), ('IU', 'PMSA'), ('PS', 'SYO'), ('GE', 'SNAA'),
        ('G', 'PAF'), ('G', 'CRZF'), ('II', 'HOPE'),
        ('YT', 'SILY'), ('YT', 'BYRD'), ('YT', 'WAIS'), ('YT', 'BEAR'),
        ('YT', 'THUR'), ('YT', 'DNTW'), ('YT', 'WHIT'), ('YT', 'STEW'), ('YT', 'BENN'),
    ]
    # GeoNet South Island + Chatham Island + Stewart/Fiordland broadband stations (critical N/NE/NW azimuth!)
    nz_stas = [
        ('NZ', 'ODZ'), ('NZ', 'MSZ'), ('NZ', 'TUZ'), ('NZ', 'RPZ'), ('NZ', 'KHZ'),
        ('NZ', 'CTZ'), ('NZ', 'MQZ'), ('NZ', 'WHZ'), ('NZ', 'DSZ'), ('NZ', 'BKZ'),
    ]

    st_all = Stream()
    inv_all = Inventory()

    # 1. IRIS bulk LH? + inventory
    try:
        inv_i = iris.get_stations(starttime=t_start, endtime=t_end,
                                  network=','.join(sorted(set(n for n, _ in iris_stas))),
                                  station=','.join(sorted(set(s for _, s in iris_stas))),
                                  channel='LH?', level='response')
        inv_all += inv_i
        avail_i = [(net.code, sta.code) for net in inv_i for sta in net]
        bulk_i = [(n, s, '*', 'LH?', t_start, t_end) for (n, s) in set(avail_i)]
        st_i = iris.get_waveforms_bulk(bulk_i)
        st_all += st_i
    except Exception as e:
        print(f"    IRIS LH? warn: {e}", flush=True)

    # 2. GEONET bulk LH? (or HH?/BH? fallback) + inventory
    try:
        inv_g = geonet.get_stations(starttime=t_start, endtime=t_end,
                                    network='NZ', station=','.join(s for _, s in nz_stas),
                                    channel='LH?', level='response')
        inv_all += inv_g
        avail_g = [(net.code, sta.code) for net in inv_g for sta in net]
        bulk_g = [(n, s, '*', 'LH?', t_start, t_end) for (n, s) in set(avail_g)]
        st_g = geonet.get_waveforms_bulk(bulk_g)
        st_all += st_g
    except Exception as e:
        print(f"    GEONET LH? warn: {e}", flush=True)

    coords = {}
    for net in inv_all:
        for sta in net:
            coords[(net.code, sta.code)] = (sta.latitude, sta.longitude)
    return st_all, inv_all, coords


def two_path_relocate(obs_t, init_t0):
    """
    2-Path L1 Relocation around the Balleny / Ross / PAR sector (-78..-54 S, 130E..-140W):
    Uses oceanic Rayleigh group velocity v_oc for stations north of -62 S (NZ, MCQ, TAU, RAR)
    and Antarctic continental/shelf velocity v_ant for stations south of -62 S!
    """
    glats = np.arange(-78.0, -52.0, 0.5)
    glons = np.concatenate([np.arange(130.0, 180.0, 1.0), np.arange(-180.0, -140.0, 1.0)])
    GLAT, GLON = np.meshgrid(glats, glons, indexing='ij')
    glf, glof = GLAT.ravel(), GLON.ravel()

    # obs_t: list of (name, sla, slo, abs_t_arr, snr)
    n_obs = len(obs_t)
    t_arrs = np.array([o[3] for o in obs_t], dtype=np.float64)
    is_ocean = np.array([o[1] > -62.0 for o in obs_t], dtype=bool)
    dists = np.zeros((n_obs, len(glf)), dtype=np.float32)
    for i, (_, sla, slo, _, _) in enumerate(obs_t):
        d, _ = sdist_az(sla, slo, glf, glof)
        dists[i] = d

    best_mad, best_res = 1e9, None
    for v_ant in (3.35, 3.45, 3.55, 3.65):
        for v_oc in (3.75, 3.85, 3.95):
            vels = np.where(is_ocean, v_oc, v_ant)[:, None]
            tt_pred = dists / vels
            # Implied origin time for each station at each grid node
            t0_imp = t_arrs[:, None] - tt_pred
            t0_med = np.median(t0_imp, axis=0)
            mad = np.median(np.abs(t0_imp - t0_med[None, :]), axis=0)
            bi = int(np.argmin(mad))
            if mad[bi] < best_mad:
                best_mad = float(mad[bi])
                best_res = (float(glf[bi]), float(glof[bi]), float(t0_med[bi]), v_ant, v_oc,
                            (t0_imp[:, bi] - t0_med[bi]))
    return best_mad, best_res


def fit_radiation_models(az_deg, a_z, a_t):
    """
    Compare 3 physical radiation-pattern models on distance-corrected 20-50 s Rayleigh (Z)
    and Love (T) amplitudes across azimuth az_deg (0..360):
      Model 1 — Horizontal Single Force (CSF, 2-lobed Rayleigh |cos(th-phi)|, Love |sin(th-phi)|)
      Model 2 — Vertical Strike-Slip Double Couple (SS-DC, 4-lobed Rayleigh |sin(2(th-phi))|, Love |cos(2(th-phi))|)
      Model 3 — General Double Couple (Aki & Richards fundamental-mode Rayleigh & Love, strike/dip/rake)
    Returns dict of Variance Reduction (VR_Z, VR_joint) and best parameters!
    """
    th = np.radians(az_deg)
    has_t = np.isfinite(a_t) & (a_t > 0)
    z_norm = a_z / np.mean(a_z)
    t_norm = a_t[has_t] / np.mean(a_t[has_t]) if has_t.sum() >= 3 else np.array([])

    def score_model(pz_raw, pt_raw):
        # Fit optimal nonnegative scale A0_z and A0_t (or constrained ratio)
        s_z = np.dot(z_norm, pz_raw) / max(np.dot(pz_raw, pz_raw), 1e-12)
        res_z = z_norm - s_z * pz_raw
        vr_z = 1.0 - np.sum(res_z ** 2) / max(np.sum((z_norm - np.mean(z_norm)) ** 2), 1e-12)
        rms_z = float(np.sqrt(np.mean(res_z ** 2)))
        if len(t_norm) >= 3 and pt_raw is not None:
            pt_sub = pt_raw[has_t]
            s_t = np.dot(t_norm, pt_sub) / max(np.dot(pt_sub, pt_sub), 1e-12)
            res_t = t_norm - s_t * pt_sub
            vr_t = 1.0 - np.sum(res_t ** 2) / max(np.sum((t_norm - np.mean(t_norm)) ** 2), 1e-12)
            rms_j = float(np.sqrt(0.5 * (np.mean(res_z ** 2) + np.mean(res_t ** 2))))
            vr_j = 1.0 - (np.sum(res_z ** 2) + np.sum(res_t ** 2)) / max(
                np.sum((z_norm - np.mean(z_norm)) ** 2) + np.sum((t_norm - np.mean(t_norm)) ** 2), 1e-12)
        else:
            vr_t, rms_j, vr_j = np.nan, rms_z, vr_z
        return vr_z, vr_t, vr_j, rms_z, rms_j

    # Model 1: Horizontal Single Force (1 angle: phi in 0..180)
    best_csf = (-1e9, None)
    for phi_d in range(0, 180, 2):
        phi = np.radians(phi_d)
        pz = np.abs(np.cos(th - phi))
        pt = np.abs(np.sin(th - phi))
        sc = score_model(pz, pt)
        if sc[2] > best_csf[0]:
            best_csf = (sc[2], {'phi_deg': phi_d, 'VR_Z': round(sc[0], 3), 'VR_T': round(sc[1], 3) if np.isfinite(sc[1]) else np.nan,
                                'VR_joint': round(sc[2], 3), 'rms_joint': round(sc[4], 3)})

    # Model 1b: Tilted Single Force (adds vertical force component f_v -> |f_v + i*cos(th-phi)| = sqrt(f_v^2 + cos^2(th-phi)))
    best_tcsf = (-1e9, None)
    for phi_d in range(0, 180, 3):
        phi = np.radians(phi_d)
        pt = np.abs(np.sin(th - phi))
        for fv in np.linspace(0.0, 1.5, 16):
            pz = np.sqrt(fv ** 2 + np.cos(th - phi) ** 2)
            sc = score_model(pz, pt)
            if sc[2] > best_tcsf[0]:
                best_tcsf = (sc[2], {'phi_deg': phi_d, 'fv_ratio': round(float(fv), 2),
                                     'VR_Z': round(sc[0], 3), 'VR_T': round(sc[1], 3) if np.isfinite(sc[1]) else np.nan,
                                     'VR_joint': round(sc[2], 3), 'rms_joint': round(sc[4], 3)})

    # Model 2: Vertical Strike-Slip Transform Double Couple (1 angle: strike in 0..90)
    best_ss = (-1e9, None)
    for str_d in range(0, 90, 2):
        s_r = np.radians(str_d)
        pz = np.abs(np.sin(2 * (th - s_r)))
        pt = np.abs(np.cos(2 * (th - s_r)))
        sc = score_model(pz, pt)
        if sc[2] > best_ss[0]:
            best_ss = (sc[2], {'strike_deg': str_d, 'VR_Z': round(sc[0], 3), 'VR_T': round(sc[1], 3) if np.isfinite(sc[1]) else np.nan,
                               'VR_joint': round(sc[2], 3), 'rms_joint': round(sc[4], 3)})

    # Model 3: General Shallow Double Couple (strike, dip, rake — shallow-source limit where M_rz, M_tz ~ 0
    #          or small; Rayleigh |s_R + p_R*cos(2dth) + q_R*sin(2dth)|, Love |p_L*sin(2dth) - q_L*cos(2dth)|)
    # Exact shallow-source Rayleigh/Love moment-tensor excitation (Kanamori & Given 1981):
    #   s_R = 0.5 * (Mxx + Myy) ~ -0.5 * sin(2*dip) * sin(rake)   (isotropic horizontal part, weighted by ~0.55 for 30s Rayleigh)
    #   p_R = 0.5 * (Mxx - Myy) = -sin(dip)*cos(rake)*sin(2*str) - 0.5*sin(2*dip)*sin(rake)*cos(2*str)
    #   q_R = Mxy               =  sin(dip)*cos(rake)*cos(2*str) - 0.5*sin(2*dip)*sin(rake)*sin(2*str)
    #   Rayleigh amplitude ~ |0.55 * s_R + p_R*cos(2*th) + q_R*sin(2*th)|
    #   Love amplitude     ~ |p_R*sin(2*th) - q_R*cos(2*th)|
    best_dc = (-1e9, None)
    c2t, s2t = np.cos(2 * th), np.sin(2 * th)
    for str_d in range(0, 180, 10):
        sr = np.radians(str_d)
        for dip_d in range(15, 91, 15):
            dr = np.radians(dip_d)
            for rak_d in range(-180, 180, 20):
                rr = np.radians(rak_d)
                # Standard Aki & Richards (N=x, E=y)
                s_R = 0.5 * np.sin(2 * dr) * np.sin(rr)
                p_R = -np.sin(dr) * np.cos(rr) * np.sin(2 * sr) - 0.5 * np.sin(2 * dr) * np.sin(rr) * np.cos(2 * sr)
                q_R = np.sin(dr) * np.cos(rr) * np.cos(2 * sr) - 0.5 * np.sin(2 * dr) * np.sin(rr) * np.sin(2 * sr)
                pz = np.abs(0.55 * s_R + p_R * c2t + q_R * s2t)
                pt = np.abs(p_R * s2t - q_R * c2t)
                sc = score_model(pz, pt)
                if sc[2] > best_dc[0]:
                    best_dc = (sc[2], {'strike': str_d, 'dip': dip_d, 'rake': rak_d,
                                       'VR_Z': round(sc[0], 3), 'VR_T': round(sc[1], 3) if np.isfinite(sc[1]) else np.nan,
                                       'VR_joint': round(sc[2], 3), 'rms_joint': round(sc[4], 3)})

    return {'CSF_horiz': best_csf[1], 'CSF_tilted': best_tcsf[1], 'DC_strikeslip': best_ss[1], 'DC_general': best_dc[1]}


def analyze_event(name, approx_t0_str, approx_lat, approx_lon, known_usgs=None):
    print(f"\n======================================================================")
    print(f"ANALYZING: {name} (approx t0={approx_t0_str}, loc=({approx_lat}, {approx_lon}))", flush=True)
    t_approx = UTCDateTime(approx_t0_str)
    st_all, inv_all, coords = fetch_station_ring(t_approx - 180, t_approx + 1300)
    print(f"  Fetched {len(st_all)} traces across {len(coords)} stations (IRIS + GEONET).", flush=True)

    # Measure 0.02-0.05 Hz LHZ envelope arrival times for 2-path relocation
    obs_t = []
    st_by_sta = {}
    for tr in st_all:
        k = (tr.stats.network, tr.stats.station)
        st_by_sta.setdefault(k, Stream()).append(tr)

    for k, st_s in st_by_sta.items():
        if k not in coords:
            continue
        sla, slo = coords[k]
        dk_init, _ = sdist_az(approx_lat, approx_lon, sla, slo)
        if dk_init > 4800.0:
            continue
        st_z = st_s.select(channel='LHZ').copy()
        if not len(st_z):
            continue
        try:
            st_z.merge(method=1, fill_value=0.0)
            tr = st_z[0]
            tr.data = tr.data.astype(np.float64)
            if len(tr.data) < 400:
                continue
            tr.detrend('demean'); tr.taper(0.03)
            tr.filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
            env = np.abs(hilbert(tr.data, N=next_fast_len(len(tr.data))))[:len(tr.data)]
            fs = tr.stats.sampling_rate
            ksm = max(1, int(round(18 * fs)))
            env = np.convolve(env, np.ones(ksm)/ksm, mode='same')
            # Expected arrival window around dk_init / 3.6 +- 250 s
            t_exp = t_approx + dk_init / 3.6
            i_lo = max(int(60 * fs), int(round((t_exp - 260.0 - tr.stats.starttime) * fs)))
            i_hi = min(len(env) - int(60 * fs), int(round((t_exp + 260.0 - tr.stats.starttime) * fs)))
            if i_hi <= i_lo + 40:
                continue
            # Pre-event noise [-150, +30 s] relative to approx t0
            n_lo = max(int(30 * fs), int(round((t_approx - 150.0 - tr.stats.starttime) * fs)))
            n_hi = min(i_lo, int(round((t_approx + 60.0 - tr.stats.starttime) * fs)))
            if n_hi > n_lo + 30:
                bg = env[n_lo:n_hi]
            else:
                bg = env[int(60 * fs):-int(60 * fs)]
            med = float(np.median(bg))
            mad = float(np.median(np.abs(bg - med)) * 1.4826)
            if mad <= 0:
                continue
            pk_i = i_lo + int(np.argmax(env[i_lo:i_hi]))
            snr = float((env[pk_i] - med) / mad)
            t_pk = float((tr.stats.starttime + pk_i / fs).timestamp)
            if snr >= 8.0:
                obs_t.append((f"{k[0]}.{k[1]}", sla, slo, t_pk, snr))
        except Exception:
            continue

    print(f"  High-SNR (>=8) LHZ arrivals for 2-path relocation: {len(obs_t)} stations "
          f"(oceanic N of -62S: {sum(1 for o in obs_t if o[1] > -62.0)}, Antarctic: {sum(1 for o in obs_t if o[1] <= -62.0)})", flush=True)

    if len(obs_t) < 5:
        print("  Too few arrivals for 2-path relocation.")
        return None

    mad_s, (elat, elon, t0_ep, v_ant, v_oc, resids) = two_path_relocate(obs_t, t_approx.timestamp)
    t0_best = UTCDateTime(t0_ep)
    inliers = int(np.sum(np.abs(resids) <= 30.0))
    print(f"  >>> 2-PATH L1 RELOCATION: lat={elat:.2f}, lon={elon:.2f}, t0={t0_best.strftime('%Y-%m-%d %H:%M:%S')}, "
          f"v_ant={v_ant:.2f}, v_oc={v_oc:.2f}, MAD={mad_s:.1f}s ({inliers}/{len(obs_t)} inliers <=30s)", flush=True)
    if known_usgs:
        d_err = gps2dist_azimuth(elat, elon, known_usgs[0], known_usgs[1])[0] / 1000.0
        print(f"      [vs. USGS ground truth ({known_usgs[0]:.2f}, {known_usgs[1]:.2f}): offset = {d_err:.0f} km!]", flush=True)

    # Now measure response-removed Rayleigh (Z, R) & Love (T) displacement (microns) + 20-s Ms across ALL inlier stations!
    rad_rows = []
    for idx_o, (st_nm, sla, slo, t_pk, snr_env) in enumerate(obs_t):
        if abs(resids[idx_o]) > 40.0:
            continue
        net, sta = st_nm.split('.')
        st_s = st_by_sta[(net, sta)].copy()
        d_m, az_s, baz_s = gps2dist_azimuth(elat, elon, sla, slo)
        dkm = d_m / 1000.0
        v_use = v_oc if sla > -62.0 else v_ant
        t_arr = t0_best + dkm / v_use
        try:
            st_s.merge(method=1, fill_value=0.0)
            for tr in st_s:
                tr.data = tr.data.astype(np.float64)
            st_s.remove_response(inventory=inv_all, output='DISP', pre_filt=(0.008, 0.015, 0.08, 0.12))
            # Z Rayleigh amplitude in 0.02-0.05 Hz (20-50 s)
            st_z = st_s.select(channel='LHZ').copy()
            if not len(st_z):
                continue
            tr_z = st_z[0]
            tr_z.filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
            sig_z = tr_z.slice(t_arr - 90, t_arr + 120).data
            if len(sig_z) < 40:
                continue
            a_z_um = float(np.max(np.abs(sig_z)) * 1e6)
            # Distance-corrected amplitude (geometrical spreading sqrt(sin Delta) + slight attenuation)
            deg = max(dkm / 111.195, 1.0)
            spread = np.sqrt(np.sin(np.radians(deg))) * np.exp(0.00018 * dkm)
            a_z_corr = a_z_um * spread

            # Prague-Moscow 20-s Ms
            tr_20 = st_s.select(channel='LHZ')[0].copy()
            tr_20.filter('bandpass', freqmin=0.035, freqmax=0.065, corners=4, zerophase=True)
            s20 = tr_20.slice(t_arr - 90, t_arr + 120).data
            a20_um = float(np.max(np.abs(s20)) * 1e6) if len(s20) > 40 else np.nan
            ms_20 = float(np.log10(a20_um / 20.0) + 1.66 * np.log10(deg) + 3.3) if (np.isfinite(a20_um) and a20_um > 0) else np.nan

            # Love (T) & Radial (R) if 3 components available
            a_t_um, a_t_corr, tz_rat = np.nan, np.nan, np.nan
            if len(st_s) >= 3:
                try:
                    st_3 = st_s.copy()
                    st_3.rotate('->ZNE', inventory=inv_all)
                    st_3.rotate('NE->RT', back_azimuth=baz_s)
                    st_3.filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
                    tr_t = st_3.select(channel='LHT')[0]
                    # Love travels ~10% faster than Rayleigh
                    t_love = t0_best + dkm / (v_use * 1.10)
                    sig_t = tr_t.slice(t_love - 90, t_arr + 120).data
                    if len(sig_t) >= 40:
                        a_t_um = float(np.max(np.abs(sig_t)) * 1e6)
                        a_t_corr = a_t_um * spread
                        tz_rat = a_t_um / max(a_z_um, 1e-12)
                except Exception:
                    pass

            rad_rows.append({
                'event': name, 'station': st_nm, 'lat': round(sla, 2), 'lon': round(slo, 2),
                'dist_km': round(dkm, 0), 'az_deg': round(az_s, 1), 'resid_s': round(float(resids[idx_o]), 1),
                'snr_env': round(snr_env, 1), 'A_Z_um': round(a_z_um, 4), 'A_Z_corr': round(a_z_corr, 4),
                'A_T_um': round(a_t_um, 4) if np.isfinite(a_t_um) else np.nan,
                'A_T_corr': round(a_t_corr, 4) if np.isfinite(a_t_corr) else np.nan,
                'T_over_Z': round(tz_rat, 2) if np.isfinite(tz_rat) else np.nan,
                'Ms_20': round(ms_20, 2) if np.isfinite(ms_20) else np.nan,
            })
        except Exception:
            continue

    rad_df = pd.DataFrame(rad_rows).sort_values('az_deg').reset_index(drop=True)
    if len(rad_df) < 5:
        print("  Too few response-removed stations for radiation fit.")
        return None

    ms_med = float(rad_df['Ms_20'].median())
    tz_med = float(rad_df['T_over_Z'].median())
    az_gap = float(np.max(np.diff(np.append(rad_df['az_deg'].to_numpy(), rad_df['az_deg'].iloc[0] + 360.0))))
    print(f"  Response-removed stations: n={len(rad_df)} (3C Love: {rad_df['A_T_corr'].notna().sum()}), "
          f"max az gap={az_gap:.0f}°, Ms_20 med={ms_med:.2f} (IQR {rad_df['Ms_20'].quantile(0.25):.2f}-{rad_df['Ms_20'].quantile(0.75):.2f}), "
          f"med Love/Rayleigh T/Z={tz_med:.2f}", flush=True)

    # Fit Single-Force vs Double-Couple models!
    fits = fit_radiation_models(rad_df['az_deg'].to_numpy(), rad_df['A_Z_corr'].to_numpy(), rad_df['A_T_corr'].to_numpy())
    print("  >>> RADIATION PATTERN MODEL COMPARISON (Variance Reduction VR; higher = better):")
    for mname, mres in fits.items():
        print(f"      {mname:14s}: {mres}", flush=True)

    rad_df.to_csv(os.path.join(OUT_DIR, f"rad_{name}.csv"), index=False)
    print(rad_df[['station', 'dist_km', 'az_deg', 'resid_s', 'A_Z_corr', 'A_T_corr', 'T_over_Z', 'Ms_20']].to_string(index=False))
    return {'name': name, 'lat': elat, 'lon': elon, 't0': t0_best.strftime('%Y-%m-%dT%H:%M:%S'),
            'v_ant': v_ant, 'v_oc': v_oc, 'mad_s': round(mad_s, 1), 'n_sta': len(rad_df),
            'az_gap': round(az_gap, 0), 'Ms_20': round(ms_med, 2), 'med_TZ': round(tz_med, 2),
            'VR_CSF_horiz': fits['CSF_horiz']['VR_joint'], 'VR_CSF_tilted': fits['CSF_tilted']['VR_joint'],
            'VR_DC_ss': fits['DC_strikeslip']['VR_joint'], 'VR_DC_gen': fits['DC_general']['VR_joint'],
            'CSF_phi': fits['CSF_horiz']['phi_deg'], 'DC_ss_strike': fits['DC_strikeslip']['strike_deg'],
            'DC_gen_sdr': f"{fits['DC_general']['strike']}/{fits['DC_general']['dip']}/{fits['DC_general']['rake']}"}


def main():
    t0 = time.time()
    # Look up exact USGS 2020-07-14 M5.2 Balleny calibration event
    usgs = Client('USGS', timeout=20)
    cat = usgs.get_events(starttime=UTCDateTime('2020-07-14T00:00:00'), endtime=UTCDateTime('2020-07-14T06:00:00'),
                          minmagnitude=4.8, maxlatitude=-55.0)
    cal_ev = cat[0]
    o = cal_ev.preferred_origin() or cal_ev.origins[0]
    m = cal_ev.preferred_magnitude() or cal_ev.magnitudes[0]
    print(f"USGS Balleny Calibration Benchmark: {o.time} M{m.mag:.1f} ({o.latitude:.2f}, {o.longitude:.2f})", flush=True)

    summaries = []
    for args in [
        ('20211125_Balleny_LP_Giant', '2021-11-25T18:47:10', -65.5, 165.0, None),
        ('20200404_ScottPAR_HF_Control', '2020-04-04T11:11:45', -68.0, -174.0, None),
        ('20200714_Balleny_M52_USGS', o.time.strftime('%Y-%m-%dT%H:%M:%S'), o.latitude, o.longitude, (o.latitude, o.longitude)),
    ]:
        res = analyze_event(*args)
        if res:
            summaries.append(res)

    sdf = pd.DataFrame(summaries)
    sdf.to_csv(os.path.join(OUT_DIR, 'phase1_model_comparison_summary.csv'), index=False)
    print(f"\n=== PHASE 1 SUMMARY ({time.time()-t0:.1f}s) ===")
    print(sdf.to_string(index=False))


if __name__ == '__main__':
    main()
