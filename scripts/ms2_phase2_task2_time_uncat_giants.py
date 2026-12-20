#!/usr/bin/env python3
"""
Manuscript #2 — Phase 2, Task 2:
Comprehensive 2-Path Relocation + 3C Radiation (Strike-Slip DC vs. Horizontal Single Force)
+ Broadband SSI & Spectral Roll-Off Audit of ALL High-SNR Uncataloged 20-50 s Giants
from the 2-Year TIME Survey (2020-2021), including the 2020-11-09 East Antarctic Giant.

Strategy:
  1. Assemble a deduplicated target list of ALL uncataloged far-field / transcontinental LP
     giants from the 2020-2021 TIME Band 1 survey:
       (a) All explicitly flagged forensic events:
           - 2020-11-09 00:33:08 (East Antarctic transcontinental giant!)
           - 2021-11-25 18:47:45 (Balleny slow transform benchmark)
           - 2020-04-04 11:09:04 (Scott/PAR HF tectonic control)
           - 2020-07-14 #1 & #2, 2020-07-15 #1 & #2 (Balleny/PAR July 2020 swarm)
           - 2020-07-02 19:10:15 (South Pacific/PAR Ms 4.21)
           - 2020-07-01 15:04:04 (Amundsen Slope)
           - 2020-03-04 07:18:01 (East/Weddell)
       (b) PLUS the top 25 highest-coherence uncataloged far-field / non-ASE events from
           west_antarctica_master_catalog_v2_2020_2021.csv (Band1 regional_ulp_curved with
           vel >= 3.2 km/s, score >= 0.85, and NOT matched by any global USGS M >= 4.0 event!).
  2. For every target event, pull 3-component LH? + responses across a 36-station pan-Antarctic
     & Southern Ocean network (IU, G, II, PS, YT POLENET, GE, AI, NZ GeoNet).
  3. Run Southern-Hemisphere 2-path L1 relocation (v_ant for lat < -62, v_oc for lat >= -62)
     over the full Southern Hemisphere (-90..-30, -180..+180) with refinement to 0.5 deg!
  4. Fit outlier-cleaned (T/Z <= 12) Joint Rayleigh (Z) + Love (T) radiation patterns:
       - Horizontal Single Force (CSF, 2-lobed) -> VR_CSF
       - Vertical Strike-Slip Double Couple (SS-DC, 4-lobed) -> VR_DC
     AND measure station median T/Z and azimuthal gap.
  5. Pull BHZ at the 2 closest high-SNR broadband stations (e.g., IU.CASY, PS.SYO, G.CCD,
     IU.SBA, IU.QSPA, G.DRV, IU.PMSA, AI.JUBA, YT.*) to measure:
       - Slow-Source Spectral Index SSI = log10(LP_um / P_HF_um)
       - 25-50 s / 10-20 s spectral roll-off ratio R_spec
       - Classify every verified uncataloged giant into:
           * SLOW_OCEANIC_TRANSFORM (oceanic plate boundary + DC/high-T/Z + high SSI)
           * NORMAL_OCEANIC_TECTONIC (oceanic plate boundary + strong 1-4 Hz P + low SSI)
           * ANTARCTIC_MARGIN_GLACIAL_OR_CSF (coastal/continental Antarctica + absent P + CSF/low-TZ)
           * INTERIOR_OR_AMBIGUOUS
  6. Save full summary CSV + per-event station CSVs to scratch/ms2_phase2/task2_time_uncat_giants/.
"""

import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from scipy.signal import hilbert

warnings.filterwarnings('ignore')

OUT_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/ms2_phase2/task2_time_uncat_giants'
os.makedirs(OUT_DIR, exist_ok=True)

MASTER_CSV = '/home/jwalter/aeluma_python/manuscript_overleaf/data/west_antarctica_master_catalog_v2_2020_2021.csv'

# Pan-Antarctic & Southern Ocean broadband 3-component network (IRIS + GeoNet)
IRIS_STAS = [
    # Antarctic permanent backbone (East + West + Peninsula + South Pole)
    ('IU', 'SBA',  -77.8492,  166.7572),
    ('IU', 'QSPA', -89.9289,  144.4382),
    ('IU', 'CASY', -66.2792,  110.5364),
    ('IU', 'PMSA', -64.7744,  -64.0489),
    ('G',  'DRV',  -66.6650,  140.0020),
    ('G',  'CCD',  -75.1066,  123.3052),
    ('PS', 'SYO',  -69.0067,   39.5850),
    ('AU', 'MAW',  -67.6040,   62.8710),
    ('GE', 'SNAA', -71.6707,   -2.8379),
    ('AI', 'JUBA', -62.2373,  -58.6627),
    ('AI', 'ORCD', -60.7381,  -44.7361),
    ('AI', 'BELA', -77.8750,  -34.6269),
    # Sub-Antarctic islands & Southern Ocean ring
    ('II', 'TAU',  -42.9099,  147.3204),
    ('IU', 'SNZO', -41.3087,  174.7043),
    ('G',  'PAF',  -49.3507,   70.2127),
    ('G',  'CRZF', -46.4307,   51.8608),
    ('II', 'HOPE', -54.2836,  -36.4879),
    ('IU', 'TRQA', -38.0568,  -61.9787),
    ('IU', 'LCO',  -29.0110,  -70.7005),
    ('II', 'EFI',  -51.6753,  -58.0637),
    ('AU', 'MCQ',  -54.4995,  158.9560),
    # West Antarctic POLENET (YT)
    ('YT', 'BYRD', -80.0170, -119.4730),
    ('YT', 'WAIS', -79.4170, -111.7780),
    ('YT', 'DNTW', -76.4530, -107.7830),
    ('YT', 'BEAR', -74.5470, -111.8490),
    ('YT', 'THUR', -72.5300,  -97.5600),
    ('YT', 'WHIT', -82.6820, -104.3870),
    ('YT', 'BENN', -84.5680, -117.3920),
    ('YT', 'STEW', -84.1920,  -86.2300),
    ('YT', 'SILY', -77.1330, -125.9660),
]

GEONET_STAS = [
    ('NZ', 'TUZ',  -45.95,  169.63),
    ('NZ', 'RPZ',  -43.71,  171.05),
    ('NZ', 'WHZ',  -45.89,  167.95),
    ('NZ', 'CTZ',  -43.74, -176.62),
]

# Coarse Southern Hemisphere grid (-89..-30, step 2 deg) for global-SH initial search
LATS_C = np.arange(-88.0, -29.0, 2.0)
LONS_C = np.arange(-180.0, 180.0, 3.0)
LC_LA, LC_LO = np.meshgrid(LATS_C, LONS_C, indexing='ij')
CLAT, CLON = LC_LA.ravel(), LC_LO.ravel()


def build_target_list():
    """Assemble deduplicated target list of uncataloged TIME LP giants (explicit forensic + top Band 1 far-field)."""
    # 1. Explicit forensic events from previous deep survey
    explicit = [
        ('EAnt_20201109_Giant',      '2020-11-09T00:33:08', 183.0, 3.72, 0.968, 'East Antarctic transcontinental giant (CASY->SYO->CCD->QSPA->TIME)'),
        ('Balleny_20211125_Slow',    '2021-11-25T19:02:44', 251.3, 3.55, 0.928, 'Phase 1 benchmark: Balleny FZ slow transform'),
        ('ScottPAR_20200404_HF',     '2020-04-04T11:22:15', 252.0, 3.70, 0.920, 'Phase 1 benchmark: Scott/PAR HF control'),
        ('Balleny_20200714_Swarm1',  '2020-07-14T15:53:27', 250.0, 3.55, 0.910, 'July 2020 Balleny/PAR swarm #1'),
        ('Balleny_20200714_Swarm2',  '2020-07-14T16:30:13', 250.0, 3.55, 0.910, 'July 2020 Balleny/PAR swarm #2'),
        ('Balleny_20200715_Swarm1',  '2020-07-15T10:31:24', 250.0, 3.55, 0.910, 'July 2020 Balleny/PAR swarm #3'),
        ('Balleny_20200715_Swarm2',  '2020-07-15T17:11:32', 250.0, 3.60, 0.900, 'July 2020 Balleny/PAR swarm #4'),
        ('SouthPac_20200702_Giant',  '2020-07-02T19:10:15', 300.0, 3.85, 0.910, 'South Pacific / PAR Ms 4.21 uncat'),
        ('AmundSlope_20200701',      '2020-07-01T15:04:04', 320.0, 3.80, 0.900, 'Amundsen continental slope'),
        ('Weddell_20200304_Giant',   '2020-03-04T07:18:01',  86.6, 3.51, 0.900, 'East/Weddell trans-basin candidate'),
    ]

    # 2. Fetch 2020-2021 global USGS M >= 4.0 catalog to veto ALL known teleseisms cleanly!
    usgs_cache = os.path.join(OUT_DIR, 'usgs_global_m40_2020_2021.csv')
    if os.path.exists(usgs_cache):
        df_u = pd.read_csv(usgs_cache)
    else:
        print("[1/4] Fetching 2020-2021 global USGS M >= 4.0 catalog for strict teleseism veto...", flush=True)
        usgs = Client('USGS', timeout=60)
        urows = []
        for yr in (2020, 2021):
            for mo in range(1, 13):
                t1 = UTCDateTime(f"{yr}-{mo:02d}-01T00:00:00")
                t2 = UTCDateTime(f"{yr+1}-01-01T00:00:00") if mo == 12 else UTCDateTime(f"{yr}-{mo+1:02d}-01T00:00:00")
                try:
                    cat = usgs.get_events(starttime=t1, endtime=t2, minmagnitude=4.0)
                    for ev in cat:
                        o = ev.preferred_origin() or ev.origins[0]
                        m = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
                        urows.append({'epoch': float(o.time.timestamp), 'lat': float(o.latitude),
                                      'lon': float(o.longitude), 'mag': float(m.mag) if m else np.nan,
                                      'time': str(o.time)})
                except Exception as e:
                    print(f"  USGS {yr}-{mo:02d}: {e}", flush=True)
        df_u = pd.DataFrame(urows)
        df_u.to_csv(usgs_cache, index=False)
        print(f"  Cached {len(df_u)} global USGS M >= 4.0 events.", flush=True)

    u_ep = df_u['epoch'].to_numpy()
    u_lat = df_u['lat'].to_numpy()
    u_lon = df_u['lon'].to_numpy()
    u_mag = df_u['mag'].to_numpy()

    def is_usgs_matched(t_time_utc):
        ts = float(UTCDateTime(t_time_utc).timestamp)
        # Travel time from any USGS event to TIME (-76.9, -101.9) at 2.8-4.5 km/s
        cand = np.where((ts - u_ep >= -60) & (ts - u_ep <= 6500))[0]
        for idx in cand:
            dk = gps2dist_azimuth(u_lat[idx], u_lon[idx], -76.9, -101.9)[0] / 1000.0
            if (dk / 4.6 - 150) <= (ts - u_ep[idx]) <= (dk / 2.6 + 240):
                # Require M >= 4.5 for distant (>4000 km) or M >= 4.0 for closer (<4000 km)
                if u_mag[idx] >= (4.0 if dk < 4500 else 4.6):
                    return True, f"M{u_mag[idx]:.1f} ({u_lat[idx]:.1f},{u_lon[idx]:.1f})"
        return False, ''

    # 3. Screen Band 1 regional_ulp_curved in master catalog for additional UNCATALOGED far-field events!
    df_m = pd.read_csv(MASTER_CSV)
    b1 = df_m[(df_m['band'] == 'Band1_0.02-0.05Hz') & (df_m['source_class'] == 'regional_ulp_curved')].copy()
    # Far-field filter: vel >= 3.25 km/s, score >= 0.85, and NOT clearly local PIG/Thwaites (N/S <= 1.35 or non-NW baz)
    far = b1[(b1['vel_km_s'] >= 3.25) & (b1['score_metric'] >= 0.85) &
             ((b1['amp_ratio_N_over_S'].fillna(1.0) <= 1.32) | (~b1['baz_deg'].between(315, 360) & ~b1['baz_deg'].between(0, 35)))].copy()
    far = far.sort_values('score_metric', ascending=False)

    targets = []
    seen_ep = []
    for name, dt_s, baz, vel, sc, note in explicit:
        ep = float(UTCDateTime(dt_s).timestamp)
        matched, minfo = is_usgs_matched(dt_s)
        targets.append({'name': name, 't_time': dt_s, 'epoch': ep, 'baz_time': baz,
                        'vel_time': vel, 'score_time': sc, 'usgs_veto': minfo, 'note': note})
        seen_ep.append(ep)

    n_added = 0
    for _, r in far.iterrows():
        ep = float(UTCDateTime(r['datetime']).timestamp)
        if any(abs(ep - s) < 1200 for s in seen_ep):
            continue
        matched, minfo = is_usgs_matched(r['datetime'])
        if matched:
            continue
        n_added += 1
        targets.append({
            'name': f"TIME_Uncat_{r['datetime'][:10].replace('-','')}_{r['datetime'][11:16].replace(':','')}",
            't_time': r['datetime'], 'epoch': ep,
            'baz_time': float(r['baz_deg']), 'vel_time': float(r['vel_km_s']),
            'score_time': float(r['score_metric']), 'usgs_veto': '',
            'note': f"far-field curved (N/S={r['amp_ratio_N_over_S']:.2f}, {r['notes']})"
        })
        seen_ep.append(ep)
        if n_added >= 20:
            break

    print(f"[2/4] Assembled {len(targets)} target events ({len(explicit)} explicit + {n_added} newly screened uncataloged TIME LP giants).", flush=True)
    return targets, df_u


def fit_radiation_models(rad_df):
    """Outlier-cleaned (T/Z <= 12) CSF (2-lobed) vs Strike-Slip DC (4-lobed) joint Z+T fit."""
    if len(rad_df) < 5:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    th = np.radians(rad_df['az_deg'].to_numpy())
    az = rad_df['A_Z_corr'].to_numpy()
    at_raw = rad_df['A_T_corr'].to_numpy()
    tz = rad_df['T_over_Z'].to_numpy()
    has_t = np.isfinite(at_raw) & (at_raw > 0) & (tz <= 12.0)

    z_n = az / max(np.mean(az), 1e-12)
    t_n = at_raw[has_t] / max(np.mean(at_raw[has_t]), 1e-12) if has_t.sum() >= 3 else np.array([])

    def eval_m(pz, pt):
        sz = np.dot(z_n, pz) / max(np.dot(pz, pz), 1e-12)
        rz = z_n - sz * pz
        vr_z = 1.0 - np.sum(rz ** 2) / max(np.sum((z_n - np.mean(z_n)) ** 2), 1e-12)
        if len(t_n) >= 3:
            pts = pt[has_t]
            st = np.dot(t_n, pts) / max(np.dot(pts, pts), 1e-12)
            rt = t_n - st * pts
            vr_t = 1.0 - np.sum(rt ** 2) / max(np.sum((t_n - np.mean(t_n)) ** 2), 1e-12)
            vr_j = 1.0 - (np.sum(rz ** 2) + np.sum(rt ** 2)) / max(
                np.sum((z_n - np.mean(z_n)) ** 2) + np.sum((t_n - np.mean(t_n)) ** 2), 1e-12)
        else:
            vr_t, vr_j = np.nan, vr_z
        return vr_z, vr_t, vr_j

    b_csf = (-1e9, 0, np.nan, np.nan)
    for ph in range(0, 180, 2):
        r = np.radians(ph)
        vz, vt, vj = eval_m(np.abs(np.cos(th - r)), np.abs(np.sin(th - r)))
        if vj > b_csf[0]:
            b_csf = (vj, ph, vz, vt)

    b_ss = (-1e9, 0, np.nan, np.nan)
    for sd in range(0, 90, 2):
        r = np.radians(sd)
        vz, vt, vj = eval_m(np.abs(np.sin(2 * (th - r))), np.abs(np.cos(2 * (th - r))))
        if vj > b_ss[0]:
            b_ss = (vj, sd, vz, vt)

    return round(b_csf[0], 3), int(b_csf[1]), round(b_ss[0], 3), int(b_ss[1]), int(has_t.sum()), round(float(np.nanmedian(tz[has_t])) if has_t.sum() > 0 else np.nan, 2)


def analyze_single_giant(tgt, df_u):
    """Full 34-station pan-Antarctic + Southern Ocean relocation, radiation, and broadband SSI audit."""
    iris = Client('IRIS', timeout=25)
    geonet = Client('GEONET', timeout=25)
    t_time = UTCDateTime(tgt['t_time'])
    # Search window around TIME arrival: origin could be up to 2400 s before TIME arrival, and waves at other stations up to +1500 s
    t_w1 = t_time - 2200
    t_w2 = t_time + 1200

    obs = []
    # Include TIME array itself as a fixed anchor observation!
    obs.append({
        'net': '7U', 'sta': 'TIME', 'lat': -76.93, 'lon': -101.88,
        't_pk': float(t_time.timestamp), 'snr': 20.0, 'az_um': np.nan,
        'st': None, 'inv': None, 'is_time': True
    })

    def fetch_sta(client, net, sta, sla, slo):
        for loc in ('00', '10', ''):
            try:
                st = client.get_waveforms(net, sta, loc, 'LH?', t_w1, t_w2)
                if len(st) == 0:
                    continue
                inv = client.get_stations(starttime=t_w1, endtime=t_w2, network=net, station=sta,
                                          location=loc, channel='LH?', level='response')
                st.merge(method=1, fill_value=0.0)
                for tr in st:
                    tr.data = tr.data.astype(np.float64); tr.detrend('demean'); tr.taper(0.02)
                st.remove_response(inventory=inv, output='DISP', pre_filt=(0.008, 0.014, 0.4, 0.48))
                stz = st.select(component='Z')
                if len(stz) == 0:
                    continue
                trz_lp = stz[0].copy().filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
                # Noise window: first 300 s of slice vs full window
                d = trz_lp.data
                if len(d) < 600:
                    continue
                env = np.abs(hilbert(d))
                med_e = float(np.median(env))
                # Pick highest peak in [t_time - 1600, t_time + 900]
                sig = trz_lp.slice(t_time - 1600, t_time + 900)
                if sig.stats.npts < 200:
                    continue
                es = np.abs(hilbert(sig.data))
                ipk = int(np.argmax(es))
                t_pk = sig.stats.starttime + ipk / sig.stats.sampling_rate
                pk_um = float(np.max(np.abs(sig.data)) * 1e6)
                snr = float(es[ipk]) / max(med_e * 1.4826, 1e-12)
                if snr < 6.0:
                    continue
                return {
                    'net': net, 'sta': sta, 'lat': sla, 'lon': slo,
                    't_pk': float(t_pk.timestamp), 'snr': snr, 'az_um': pk_um,
                    'st': st, 'inv': inv, 'is_time': False
                }
            except Exception:
                continue
        return None

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(fetch_sta, iris, *s) for s in IRIS_STAS] + [ex.submit(fetch_sta, geonet, *s) for s in GEONET_STAS]
        for f in as_completed(futs):
            r = f.result()
            if r is not None:
                obs.append(r)

    if len(obs) < 6:
        return None

    # Coarse + Fine 2-path Southern Hemisphere L1 relocation!
    def solve_grid(glat, glon):
        n_o = len(obs)
        d_mat = np.zeros((len(glat), n_o))
        is_oc = np.array([1 if o['lat'] > -62.0 else 0 for o in obs])
        t_obs = np.array([o['t_pk'] for o in obs])
        for j, o in enumerate(obs):
            la1, lo1 = np.radians(glat), np.radians(glon)
            la2, lo2 = np.radians(o['lat']), np.radians(o['lon'])
            dl = la2 - la1; dlo = lo2 - lo1
            a = np.sin(dl / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo / 2) ** 2
            d_mat[:, j] = 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

        best = (-1e9, None)
        for v_ant in (3.25, 3.45, 3.60):
            for v_oc in (3.65, 3.80, 3.95):
                vel_v = np.where(is_oc == 1, v_oc, v_ant)
                tt = d_mat / vel_v[None, :]
                t0_mat = t_obs[None, :] - tt
                t0_med = np.median(t0_mat, axis=1)
                res = np.abs(t0_mat - t0_med[:, None])
                inl = np.sum(res <= 35.0, axis=1)
                # Weighted median residual of inliers
                mad_all = np.median(res, axis=1)
                # Score maximizes inliers and minimizes MAD
                score = inl * 15.0 - mad_all
                ib = int(np.argmax(score))
                if score[ib] > best[0]:
                    best = (score[ib], (float(glat[ib]), float(glon[ib]), float(t0_med[ib]),
                                        v_ant, v_oc, int(inl[ib]), res[ib]))
        return best[1]

    clat, clon, _, _, _, _, _ = solve_grid(CLAT, CLON)
    # Fine grid +-4 deg at 0.5 deg step!
    fl_a = np.arange(max(-89.5, clat - 4.0), min(-25.0, clat + 4.1), 0.5)
    fl_o = np.arange(clon - 6.0, clon + 6.1, 0.5)
    fl_o = ((fl_o + 180.0) % 360.0) - 180.0
    FLA, FLO = np.meshgrid(fl_a, fl_o, indexing='ij')
    elat, elon, et0, v_ant, v_oc, n_inl, res_v = solve_grid(FLA.ravel(), FLO.ravel())

    # Compute inlier MAD and check TIME back-azimuth consistency!
    inlier_mask = res_v <= 35.0
    mad_inl = float(np.median(res_v[inlier_mask])) if np.any(inlier_mask) else float(np.median(res_v))
    t0_utc = UTCDateTime(et0)
    _, _, baz_pred_time = gps2dist_azimuth(elat, elon, -76.93, -101.88)
    baz_diff = abs(((baz_pred_time - tgt['baz_time'] + 180.0) % 360.0) - 180.0)

    # Check if this exact relocated (t0, lat, lon) matches ANY USGS M >= 4.0 event!
    u_ep = df_u['epoch'].to_numpy()
    du = np.abs(u_ep - et0)
    iu_min = int(np.argmin(du))
    usgs_match_post = ''
    if du[iu_min] < 180.0:
        row_u = df_u.iloc[iu_min]
        dk_u = gps2dist_azimuth(elat, elon, row_u['lat'], row_u['lon'])[0] / 1000.0
        if dk_u < 1200.0:
            usgs_match_post = f"M{row_u['mag']:.1f} ({row_u['lat']:.1f},{row_u['lon']:.1f}, d={dk_u:.0f}km)"

    # Build radiation-pattern table across all inlier non-TIME stations!
    rad_rows = []
    for j, o in enumerate(obs):
        if o['is_time'] or res_v[j] > 40.0:
            continue
        dk, az, baz = gps2dist_azimuth(elat, elon, o['lat'], o['lon'])
        dk_km = dk / 1000.0
        deg = dk_km / 111.195
        if dk_km < 150.0:
            continue
        # Geometric spreading + mild Q correction to reference 2500 km
        geom = np.sqrt(np.sin(np.radians(deg)) / np.sin(np.radians(2500.0 / 111.195))) * np.exp(0.00018 * (dk_km - 2500.0))
        az_corr = o['az_um'] * geom

        # Ms(20 s)
        ms20 = np.nan
        try:
            tr20 = o['st'].select(component='Z')[0].copy().filter('bandpass', freqmin=1/24.0, freqmax=1/16.0, corners=4, zerophase=True)
            seg20 = tr20.slice(UTCDateTime(o['t_pk']) - 90, UTCDateTime(o['t_pk']) + 120)
            if seg20.stats.npts > 30:
                a20 = float(np.max(np.abs(seg20.data)) * 1e6)
                if a20 > 0 and deg > 2.0:
                    ms20 = np.log10(a20 / 20.0) + 1.66 * np.log10(deg) + 3.3
        except Exception:
            pass

        # Rotate horizontals to T for Love amplitude
        at_um, at_corr, tz = np.nan, np.nan, np.nan
        try:
            st_r = o['st'].copy()
            st_r.rotate('->ZNE', inventory=o['inv'])
            st_r.rotate('NE->RT', back_azimuth=baz)
            tr_t = st_r.select(component='T')[0].filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
            seg_t = tr_t.slice(UTCDateTime(o['t_pk']) - 120, UTCDateTime(o['t_pk']) + 120)
            if seg_t.stats.npts > 30:
                at_um = float(np.max(np.abs(seg_t.data)) * 1e6)
                at_corr = at_um * geom
                tz = at_um / max(o['az_um'], 1e-9)
        except Exception:
            pass

        # Also measure 25-50s / 10-20s ratio on LHZ
        r_spec = np.nan
        try:
            trz0 = o['st'].select(component='Z')[0]
            b25 = trz0.copy().filter('bandpass', freqmin=0.02, freqmax=0.04, corners=4, zerophase=True).slice(UTCDateTime(o['t_pk']) - 100, UTCDateTime(o['t_pk']) + 120)
            b10 = trz0.copy().filter('bandpass', freqmin=0.05, freqmax=0.10, corners=4, zerophase=True).slice(UTCDateTime(o['t_pk']) - 100, UTCDateTime(o['t_pk']) + 120)
            if b25.stats.npts > 30 and b10.stats.npts > 30:
                a25, a10 = float(np.max(np.abs(b25.data))), float(np.max(np.abs(b10.data)))
                if a10 > 0:
                    r_spec = round(a25 / a10, 3)
        except Exception:
            pass

        rad_rows.append({
            'station': f"{o['net']}.{o['sta']}", 'lat': o['lat'], 'lon': o['lon'],
            'dist_km': round(dk_km, 0), 'az_deg': round(az, 1), 'resid_s': round(float(res_v[j]), 1),
            'snr': round(o['snr'], 1), 'A_Z_um': round(o['az_um'], 4), 'A_Z_corr': round(az_corr, 4),
            'A_T_um': round(at_um, 4) if np.isfinite(at_um) else np.nan,
            'A_T_corr': round(at_corr, 4) if np.isfinite(at_corr) else np.nan,
            'T_over_Z': round(tz, 2) if np.isfinite(tz) else np.nan,
            'Ms_20': round(ms20, 2) if np.isfinite(ms20) else np.nan,
            'R_spec': r_spec,
        })

    rad_df = pd.DataFrame(rad_rows).sort_values('dist_km').reset_index(drop=True)
    if len(rad_df) == 0:
        return None
    rad_df.to_csv(os.path.join(OUT_DIR, f"rad_{tgt['name']}.csv"), index=False)

    # Azimuthal gap
    azs = np.sort(rad_df['az_deg'].to_numpy())
    gaps = np.diff(np.concatenate([azs, [azs[0] + 360.0]]))
    az_gap = float(np.max(gaps))

    vr_csf, phi_csf, vr_dc, str_dc, n_clean_t, med_tz = fit_radiation_models(rad_df)
    ms_med = float(np.nanmedian(rad_df['Ms_20'])) if rad_df['Ms_20'].notna().any() else np.nan
    rspec_med = float(np.nanmedian(rad_df['R_spec'])) if rad_df['R_spec'].notna().any() else np.nan

    # Pull BHZ at the 2 closest inlier IRIS stations (< 2600 km) to measure exact SSI = log10(LP_um / P_HF_um)!
    ssi_best, p_snr_best, lp_snr_best, ssi_sta, ssi_dist = np.nan, np.nan, np.nan, '', np.nan
    for _, rr in rad_df.head(4).iterrows():
        net, sta = rr['station'].split('.')
        if net == 'NZ':
            continue
        dk_km = rr['dist_km']
        tp = dk_km / 8.0
        trt = dk_km / (v_oc if rr['lat'] > -62 else v_ant)
        for loc in ('00', '10', ''):
            try:
                st_b = iris.get_waveforms(net, sta, loc, 'BHZ', t0_utc - 120, t0_utc + trt + 220)
                if len(st_b) == 0:
                    continue
                inv_b = iris.get_stations(starttime=t0_utc - 120, endtime=t0_utc + trt + 220,
                                          network=net, station=sta, location=loc, channel='BHZ', level='response')
                st_b.merge(method=1, fill_value=0.0)
                trb = st_b[0]; trb.data = trb.data.astype(np.float64); trb.detrend('demean'); trb.taper(0.02)
                trb.remove_response(inventory=inv_b, output='DISP', pre_filt=(0.01, 0.018, 6.0, 8.0))
                tr_hf = trb.copy().filter('bandpass', freqmin=1.0, freqmax=4.0, corners=4, zerophase=True)
                tr_lp = trb.copy().filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)
                s_hf = tr_hf.slice(t0_utc + tp - 35, t0_utc + tp + 95).data
                n_hf = tr_hf.slice(t0_utc - 100, t0_utc + tp - 45).data
                s_lp = tr_lp.slice(t0_utc + trt - 120, t0_utc + trt + 160).data
                n_lp = tr_lp.slice(t0_utc - 100, t0_utc + tp - 45).data
                if len(s_hf) > 40 and len(n_hf) > 40 and len(s_lp) > 40:
                    p_um = float(np.max(np.abs(s_hf)) * 1e6)
                    p_sn = p_um / max(float(np.median(np.abs(n_hf)) * 1.4826 * 1e6), 1e-12)
                    l_um = float(np.max(np.abs(s_lp)) * 1e6)
                    l_sn = l_um / max(float(np.median(np.abs(n_lp)) * 1.4826 * 1e6), 1e-12)
                    if l_sn >= 8.0:
                        ssi_best = round(float(np.log10(max(l_um, 1e-9) / max(p_um, 1e-9))), 2)
                        p_snr_best = round(p_sn, 1)
                        lp_snr_best = round(l_sn, 1)
                        ssi_sta = rr['station']
                        ssi_dist = dk_km
                        break
            except Exception:
                continue
        if np.isfinite(ssi_best):
            break

    # Assign physical source class!
    if usgs_match_post:
        sclass = 'USGS_CATALOGED'
    elif elat < -66.5 and (elon > -20 and elon < 165):
        # East Antarctic margin / continent!
        if np.isfinite(p_snr_best) and p_snr_best < 15.0:
            sclass = 'EAST_ANTARCTIC_LP_GIANT'
        else:
            sclass = 'ANTARCTIC_TECTONIC_OR_ICE'
    elif np.isfinite(ssi_best) and ssi_best >= 2.25 and (np.isnan(p_snr_best) or p_snr_best < 25.0):
        sclass = 'SLOW_OCEANIC_TRANSFORM'
    elif np.isfinite(p_snr_best) and p_snr_best >= 25.0:
        sclass = 'NORMAL_OCEANIC_TECTONIC'
    else:
        sclass = 'UNCAT_LP_CANDIDATE'

    return {
        'name': tgt['name'],
        't_time': tgt['t_time'],
        'reloc_t0': str(t0_utc),
        'lat': round(elat, 2),
        'lon': round(elon, 2),
        'v_ant': v_ant, 'v_oc': v_oc,
        'n_obs': len(obs),
        'n_inliers': n_inl,
        'mad_inl_s': round(mad_inl, 1),
        'baz_diff_deg': round(baz_diff, 1),
        'az_gap_deg': round(az_gap, 1),
        'Ms_20': round(ms_med, 2) if np.isfinite(ms_med) else np.nan,
        'n_clean_T': n_clean_t,
        'med_TZ': med_tz,
        'VR_CSF': vr_csf, 'phi_CSF': phi_csf,
        'VR_DC': vr_dc, 'str_DC': str_dc,
        'ssi_sta': ssi_sta, 'ssi_dist_km': ssi_dist,
        'P_HF_snr': p_snr_best, 'LP_snr': lp_snr_best,
        'SSI': ssi_best,
        'med_R_spec': round(rspec_med, 2) if np.isfinite(rspec_med) else np.nan,
        'usgs_match': usgs_match_post,
        'source_class': sclass,
        'closest_stas': ','.join(rad_df['station'].head(4).tolist()),
        'note': tgt['note'],
    }


def main():
    t0 = time.time()
    targets, df_u = build_target_list()
    print(f"[3/4] Running 34-station pan-Antarctic relocation + CSF/DC + SSI audit on {len(targets)} events...", flush=True)
    rows = []
    for i, tgt in enumerate(targets, 1):
        try:
            r = analyze_single_giant(tgt, df_u)
            if r is not None:
                rows.append(r)
                print(f"  [{i:2d}/{len(targets)}] {r['name']:28s} -> ({r['lat']:6.2f},{r['lon']:7.2f}) "
                      f"inl={r['n_inliers']:2d}/{r['n_obs']:2d} MAD={r['mad_inl_s']:4.1f}s Ms={r['Ms_20']} "
                      f"SSI={r['SSI']}({r['ssi_sta']}, P_SNR={r['P_HF_snr']}) VR_DC={r['VR_DC']} VR_CSF={r['VR_CSF']} "
                      f"[{r['source_class']}] {r['usgs_match']}", flush=True)
            else:
                print(f"  [{i:2d}/{len(targets)}] {tgt['name']:28s} -> insufficient stations (<6)", flush=True)
        except Exception as e:
            print(f"  [{i:2d}/{len(targets)}] {tgt['name']:28s} -> ERROR: {e}", flush=True)

    df_out = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, 'time_uncat_lp_giants_full_audit.csv')
    df_out.to_csv(out_csv, index=False)
    print(f"\n[4/4] TASK 2 COMPLETE ({time.time()-t0:.0f}s)! Saved {len(df_out)} audited events to {out_csv}", flush=True)
    if len(df_out) > 0:
        cols = ['name', 'reloc_t0', 'lat', 'lon', 'n_inliers', 'mad_inl_s', 'Ms_20',
                'med_TZ', 'VR_DC', 'VR_CSF', 'SSI', 'P_HF_snr', 'med_R_spec', 'source_class', 'usgs_match']
        print("\n=== FULL TIME UNCATALOGED LP GIANTS SUMMARY ===")
        print(df_out[cols].to_string(index=False))


if __name__ == '__main__':
    main()
