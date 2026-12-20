#!/usr/bin/env python3
"""
Manuscript #2 — Phase 1B:
  1. Outlier-cleaned (rejecting dead horizontal channels T/Z > 12) Joint Rayleigh (Z) + Love (T)
     radiation fits comparing Single Force (CSF) vs Strike-Slip Transform Double Couple (SS-DC)
     vs General Double Couple across all 3 events (2021-11-25, 2020-04-04, 2020-07-14 M5.2).
  2. Multi-station broadband (0.015-4.0 Hz) displacement spectra & Slow-Source Index (SSI)
     comparing 2021-11-25 against BOTH 2020-04-04 (smaller Ms=3.69) and 2020-07-14 (USGS M5.2).
  3. Generate 2 FakeQuake-style Phase 1 figures (PDF + 300 DPI PNG + captions) in
     manuscript2_slow_lp/figures/ and artifacts/ms2_phase1_figs/.
"""

import os
import shutil
import sys
import warnings

sys.path.insert(0, '/home/jwalter/FakeQuake/analysis')
import figstyle as fs

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from scipy.signal import welch

warnings.filterwarnings('ignore')
fs.apply()

IN_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/scratch/ms2_phase1'
FIG_DIR = '/home/jwalter/aeluma_python/manuscript2_slow_lp/figures'
ART_DIR = '/home/jwalter/.gemini/antigravity/brain/8df1323d-0ddd-4e1e-8ce3-6fa1419b7500/ms2_phase1_figs'
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)


def fit_clean_models(df):
    """Fit CSF (2-lobed) vs Strike-Slip DC (4-lobed) on clean Z and clean T (T/Z <= 12)."""
    th = np.radians(df['az_deg'].to_numpy())
    az = df['A_Z_corr'].to_numpy()
    at_raw = df['A_T_corr'].to_numpy()
    tz = df['T_over_Z'].to_numpy()
    has_t = np.isfinite(at_raw) & (at_raw > 0) & (tz <= 12.0)

    z_n = az / np.mean(az)
    t_n = at_raw[has_t] / np.mean(at_raw[has_t]) if has_t.sum() >= 3 else np.array([])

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
            st, vr_t, vr_j = np.nan, np.nan, vr_z
        return vr_z, vr_t, vr_j, sz, st

    # 1. Horizontal Single Force (2-lobed)
    b_csf = (-1e9, None)
    for ph in range(0, 180, 1):
        r = np.radians(ph)
        sc = eval_m(np.abs(np.cos(th - r)), np.abs(np.sin(th - r)))
        if sc[2] > b_csf[0]:
            b_csf = (sc[2], {'phi': ph, 'VR_Z': round(sc[0], 3), 'VR_T': round(sc[1], 3), 'VR_joint': round(sc[2], 3),
                             'sz': sc[3], 'st': sc[4]})

    # 2. Vertical Strike-Slip Transform Double Couple (4-lobed)
    b_ss = (-1e9, None)
    for st_d in range(0, 90, 1):
        r = np.radians(st_d)
        sc = eval_m(np.abs(np.sin(2 * (th - r))), np.abs(np.cos(2 * (th - r))))
        if sc[2] > b_ss[0]:
            b_ss = (sc[2], {'strike': st_d, 'conj_strike': st_d + 90, 'VR_Z': round(sc[0], 3),
                            'VR_T': round(sc[1], 3), 'VR_joint': round(sc[2], 3), 'sz': sc[3], 'st': sc[4]})

    return b_csf[1], b_ss[1], has_t


def measure_broadband_spectra():
    """Fetch BHZ at IU.SBA & G.DRV & IU.SNZO for all 3 events to measure exact P_HF (1-4 Hz) vs LP (0.02-0.05 Hz) spectra."""
    iris = Client('IRIS', timeout=30)
    evs = [
        ('20211125_Balleny_LP_Giant', '2021-11-25T18:47:45', -64.0, 169.0, 4.17),
        ('20200404_ScottPAR_HF_Control', '2020-04-04T11:09:04', -66.0, -177.0, 3.69),
        ('20200714_Balleny_M52_USGS', '2020-07-14T01:42:05', -62.14, 165.33, 4.50),
    ]
    stas = [('IU', 'SBA', -77.85, 166.76), ('G', 'DRV', -66.66, 140.00), ('IU', 'SNZO', -41.31, 174.70)]
    rows = []
    sba_data = {}
    for ename, t0s, ela, elo, ms in evs:
        t0 = UTCDateTime(t0s)
        for net, sta, sla, slo in stas:
            dk = gps2dist_azimuth(ela, elo, sla, slo)[0] / 1000.0
            tp = dk / 8.0
            tr_t = dk / (3.85 if sla > -62 else 3.55)
            try:
                inv = iris.get_stations(starttime=t0 - 120, endtime=t0 + tr_t + 300, network=net, station=sta, channel='BHZ', level='response')
                st = iris.get_waveforms(net, sta, '*', 'BHZ', t0 - 120, t0 + tr_t + 300)
                st.merge(method=1, fill_value=0.0)
                tr = st[0]; tr.data = tr.data.astype(np.float64); tr.detrend('demean'); tr.taper(0.02)
                tr.remove_response(inventory=inv, output='DISP', pre_filt=(0.01, 0.018, 6.0, 8.0))
                fs_r = tr.stats.sampling_rate

                tr_hf = tr.copy().filter('bandpass', freqmin=1.0, freqmax=4.0, corners=4, zerophase=True)
                tr_mb = tr.copy().filter('bandpass', freqmin=0.10, freqmax=0.40, corners=4, zerophase=True)
                tr_lp = tr.copy().filter('bandpass', freqmin=0.02, freqmax=0.05, corners=4, zerophase=True)

                def pk_and_snr(trx, ta, tb, tn0, tn1):
                    s = trx.slice(ta, tb).data
                    n = trx.slice(tn0, tn1).data
                    if len(s) < 20 or len(n) < 20: return np.nan, np.nan
                    pk = float(np.max(np.abs(s)) * 1e6)  # microns
                    mad = float(np.median(np.abs(n)) * 1.4826 * 1e6)
                    return pk, pk / max(mad, 1e-12)

                p_um, p_snr = pk_and_snr(tr_hf, t0 + tp - 35, t0 + tp + 95, t0 - 100, t0 + tp - 45)
                m_um, m_snr = pk_and_snr(tr_mb, t0 + tr_t - 100, t0 + tr_t + 160, t0 - 100, t0 + tp - 45)
                l_um, l_snr = pk_and_snr(tr_lp, t0 + tr_t - 120, t0 + tr_t + 180, t0 - 100, t0 + tp - 45)
                ssi = float(np.log10(max(l_um, 1e-9) / max(p_um, 1e-9))) if (np.isfinite(l_um) and np.isfinite(p_um)) else np.nan
                rows.append({'event': ename, 'station': f'{net}.{sta}', 'dist_km': round(dk, 0), 'Ms_20': ms,
                             'P_HF_um': round(p_um, 5), 'P_HF_snr': round(p_snr, 1),
                             'Mid_um': round(m_um, 4), 'Mid_snr': round(m_snr, 1),
                             'LP_um': round(l_um, 3), 'LP_snr': round(l_snr, 1),
                             'log10_LP_over_PHF': round(ssi, 2)})
                if sta == 'SBA':
                    # Store full-event & noise PSDs plus waveforms for Figure 2!
                    sig_full = tr.slice(t0 + tp - 30, t0 + tr_t + 180).data * 1e6
                    noi_full = tr.slice(t0 - 100, t0 + tp - 40).data * 1e6
                    f_s, p_s = welch(sig_full, fs=fs_r, nperseg=min(4096, len(sig_full)))
                    f_n, p_n = welch(noi_full, fs=fs_r, nperseg=min(2048, len(noi_full)))
                    sba_data[ename] = {'tr_hf': tr_hf, 'tr_lp': tr_lp, 't0': t0, 'tp': tp, 'tr_t': tr_t,
                                       'dk': dk, 'f_s': f_s, 'p_s': p_s, 'f_n': f_n, 'p_n': p_n,
                                       'p_snr': p_snr, 'l_snr': l_snr, 'ssi': ssi, 'p_um': p_um, 'l_um': l_um}
            except Exception as e:
                print(f"  Spec err {ename} {net}.{sta}: {e}")
    spec_df = pd.DataFrame(rows)
    spec_df.to_csv(os.path.join(IN_DIR, 'phase1_broadband_ssi_audit.csv'), index=False)
    print("\n=== BROADBAND DISPLACEMENT & SLOW-SOURCE SPECTRAL INDEX (SSI = log10[LP_um / P_HF_um]) ===")
    print(spec_df.to_string(index=False))
    return spec_df, sba_data


def make_phase1_figures(fit_results, sba_data):
    # ------------------------------------------------------------------
    # MS2 FIG 1 (Prototype): 3-Event Radiation Pattern Comparison (CSF vs Strike-Slip DC!)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(fs.WIDTH, 5.25))
    gs = fig.add_gridspec(2, 3, hspace=0.58, wspace=0.32)

    ev_order = [
        ('20211125_Balleny_LP_Giant', '2021-11-25 ($M_s\\,4.17$, uncat.)'),
        ('20200714_Balleny_M52_USGS', '2020-07-14 (USGS $M\\,5.2$)'),
        ('20200404_ScottPAR_HF_Control', '2020-04-04 ($M_s\\,3.69$, uncat.)'),
    ]
    th_g = np.linspace(0, 2*np.pi, 360)

    for col_i, (ename, elbl) in enumerate(ev_order):
        df, csf, ss, has_t = fit_results[ename]
        th = np.radians(df['az_deg'].to_numpy())
        zn = df['A_Z_corr'].to_numpy() / np.mean(df['A_Z_corr'].to_numpy())
        tn = df.loc[has_t, 'A_T_corr'].to_numpy() / np.mean(df.loc[has_t, 'A_T_corr'].to_numpy())
        th_t = np.radians(df.loc[has_t, 'az_deg'].to_numpy())

        # Top row: Rayleigh Z radiation (polar)
        ax_z = fig.add_subplot(gs[0, col_i], projection='polar')
        ax_z.set_theta_zero_location('N'); ax_z.set_theta_direction(-1)
        ax_z.plot(th_g, ss['sz'] * np.abs(np.sin(2 * (th_g - np.radians(ss['strike'])))), 'k-', lw=1.1,
                  label=f"DC ({ss['strike']}°/{ss['conj_strike']}°, VR={ss['VR_joint']:.2f})")
        ax_z.plot(th_g, csf['sz'] * np.abs(np.cos(th_g - np.radians(csf['phi']))), color='0.55', ls='--', lw=0.95,
                  label=f"CSF ({csf['phi']}°, VR={csf['VR_joint']:.2f})")
        ax_z.scatter(th, np.clip(zn, 0, 2.2), s=16, facecolor='black', edgecolor='black', lw=0.4, zorder=6)
        ax_z.set_rlim(0, 2.2); ax_z.set_rticks([1.0, 2.0])
        ax_z.tick_params(labelsize=6.0); ax_z.grid(color='0.82', ls=':', lw=0.5)
        ax_z.legend(loc='lower center', bbox_to_anchor=(0.5, -0.34), fontsize=5.4, frameon=True)
        ax_z.set_title(elbl, fontsize=7.0, pad=8)
        fs.panel_label(ax_z, chr(ord('a') + col_i), x=-0.10, y=1.06)

        # Bottom row: Love T radiation (polar)
        ax_t = fig.add_subplot(gs[1, col_i], projection='polar')
        ax_t.set_theta_zero_location('N'); ax_t.set_theta_direction(-1)
        ax_t.plot(th_g, ss['st'] * np.abs(np.cos(2 * (th_g - np.radians(ss['strike'])))), 'k-', lw=1.1, label='Strike-slip DC (Love)')
        ax_t.plot(th_g, csf['st'] * np.abs(np.sin(th_g - np.radians(csf['phi']))), color='0.55', ls='--', lw=0.95, label='Single force (Love)')
        ax_t.scatter(th_t, np.clip(tn, 0, 2.8), marker='s', s=18, facecolor='white', edgecolor='black', lw=0.75, zorder=6)
        ax_t.set_rlim(0, 2.8); ax_t.set_rticks([1.0, 2.0])
        ax_t.tick_params(labelsize=6.0); ax_t.grid(color='0.82', ls=':', lw=0.5)
        fs.panel_label(ax_t, chr(ord('d') + col_i), x=-0.10, y=1.06)

    cap1 = ("Azimuthal 20--50 s Rayleigh (top; filled circles) and Love (bottom; open squares) radiation patterns "
            "across New Zealand (GeoNet), Tasmania, and Antarctica comparing (a, d) the uncataloged 25 November 2021 "
            "Balleny Fracture Zone slow-source event (-64.0, +169.0; Ms 4.17), (b, e) the known USGS M 5.2 Balleny "
            "transform earthquake (14 July 2020; -62.14, +165.33; Ms 4.50), and (c, f) the uncataloged 4 April 2020 "
            "Scott Island / Pacific--Antarctic Ridge tectonic control (-66.0, -177.0; Ms 3.69). Solid curves show the "
            "best-fitting vertical strike-slip double couple (four-lobed); dashed gray curves show a horizontal single "
            "force (two-lobed). Both 2021-11-25 and the USGS M 5.2 transform quake exhibit identical four-lobed strike-slip "
            "radiation with N/S Rayleigh maxima (T/Z = 0.27--0.43) and deep Rayleigh nodes / strong Love maxima at "
            "G.DRV (245 deg, T/Z = 5.9--6.4) and II.TAU (320 deg, T/Z = 2.9--5.1), ruling out a single-force landslide.")
    base1 = os.path.join(FIG_DIR, 'ms2_fig1_radiation_dc_vs_csf')
    fs.save(fig, base1, caption=cap1, exts=('png', 'pdf'))
    shutil.copy2(f"{base1}.png", os.path.join(ART_DIR, 'ms2_fig1_radiation_dc_vs_csf.png'))

    # ------------------------------------------------------------------
    # MS2 FIG 2 (Prototype): IU.SBA 3-Event Broadband P-Wave Depletion & Displacement Spectra!
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(fs.WIDTH, 3.55))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1.0], hspace=0.22, wspace=0.30)
    ax_sp = fig.add_subplot(gs[:, 1])

    styles = [
        ('20211125_Balleny_LP_Giant', '2021-11-25 ($M_s\\,4.17$, slow)', 'black', '-', 1.2),
        ('20200714_Balleny_M52_USGS', '2020-07-14 (USGS $M\\,5.2$)', '0.45', '--', 1.0),
        ('20200404_ScottPAR_HF_Control', '2020-04-04 ($M_s\\,3.69$, HF)', '0.68', ':', 1.1),
    ]
    for ri, (ename, lbl, col, ls, lw) in enumerate(styles):
        if ename not in sba_data: continue
        d = sba_data[ename]
        ax_w = fig.add_subplot(gs[ri, 0])
        t0, tp, trt = d['t0'], d['tp'], d['tr_t']
        # Plot 1-4 Hz (top half, black) and 0.02-0.05 Hz (bottom half, gray) aligned on predicted P!
        shf = d['tr_hf'].slice(t0 + tp - 40, t0 + trt + 140)
        slp = d['tr_lp'].slice(t0 + tp - 40, t0 + trt + 140)
        thf = np.arange(len(shf.data)) / shf.stats.sampling_rate - 40.0
        tlp = np.arange(len(slp.data)) / slp.stats.sampling_rate - 40.0
        ax_w.plot(thf, 0.55 + shf.data / (np.max(np.abs(shf.data)) + 1e-12) * 0.40, 'k-', lw=0.55)
        ax_w.plot(tlp, -0.55 + slp.data / (np.max(np.abs(slp.data)) + 1e-12) * 0.40, color='0.45', lw=0.85)
        ax_w.axvline(0, color='black', ls=':', lw=0.7)
        ax_w.set_xlim(-40, 420); ax_w.set_ylim(-1.08, 1.08); ax_w.set_yticks([-0.55, 0.55])
        ax_w.set_yticklabels(['LP', 'HF'], fontsize=6.5)
        ax_w.text(412, 0.96, f"{lbl} | $P$ SNR={d['p_snr']:.0f}, LP SNR={d['l_snr']:.0f}", ha='right', va='top', fontsize=5.8,
                  bbox=dict(boxstyle='square,pad=0.1', facecolor='white', edgecolor='none', alpha=0.85))
        if ri < 2:
            plt.setp(ax_w.get_xticklabels(), visible=False)
        else:
            ax_w.set_xlabel('Time relative to predicted $P$ at IU.SBA (s)')
        fs.panel_label(ax_w, chr(ord('a') + ri))

        # Displacement ASD (microns / sqrt(Hz)) on Panel (d)!
        fm = (d['f_s'] >= 0.018) & (d['f_s'] <= 4.5)
        ax_sp.loglog(d['f_s'][fm], np.sqrt(d['p_s'][fm]), color=col, ls=ls, lw=lw,
                     label=f"{lbl}\n($\\log_{{10}}(A_{{\\mathrm{{LP}}}}/A_P)={d['ssi']:.2f}$)")
        if ri == 0:
            fn = (d['f_n'] >= 0.018) & (d['f_n'] <= 4.5)
            ax_sp.loglog(d['f_n'][fn], np.sqrt(d['p_n'][fn]), color='0.82', ls='-', lw=0.8, label='Pre-event noise')

    ax_sp.axvspan(0.02, 0.05, color='0.92', zorder=0)
    ax_sp.axvspan(1.0, 4.0, color='0.92', zorder=0)
    ax_sp.text(0.032, 3.5e1, 'LP\n20\u201350 s', ha='center', va='bottom', fontsize=6.0, color='0.30')
    ax_sp.text(2.0, 3.5e1, 'HF $P$\n1\u20134 Hz', ha='center', va='bottom', fontsize=6.0, color='0.30')
    ax_sp.set_xlim(0.018, 4.5); ax_sp.set_ylim(1e-5, 3e2)
    ax_sp.set_xlabel('Frequency (Hz)')
    ax_sp.set_ylabel('Displacement ASD ($\\mu$m Hz$^{-1/2}$)')
    ax_sp.legend(loc='lower left', fontsize=5.5)
    fs.panel_label(ax_sp, 'd')

    cap2 = ("High-frequency P-wave depletion of the 25 November 2021 Balleny Transform slow earthquake recorded at IU.SBA. "
            "(a--c) Normalized 1--4 Hz (HF, top) and 0.02--0.05 Hz (LP, bottom) vertical waveforms aligned on predicted P "
            "(dotted line) for (a) 2021-11-25 (Ms 4.17), (b) the USGS M 5.2 Balleny transform earthquake (2020-07-14), and "
            "(c) the smaller 2020-04-04 Scott/PAR tectonic control (Ms 3.69). Both normal tectonic earthquakes exhibit sharp "
            "1--4 Hz P onsets at 0 s, whereas 2021-11-25 shows no impulsive P onset despite a massive 20--50 s Rayleigh wave. "
            "(d) True instrument-corrected displacement amplitude spectral density at IU.SBA showing 2021-11-25 matching the "
            "USGS M 5.2 earthquake at 0.02--0.05 Hz while dropping to the pre-event noise floor above 1 Hz.")
    base2 = os.path.join(FIG_DIR, 'ms2_fig2_sba_slow_transform_spectra')
    fs.save(fig, base2, caption=cap2, exts=('png', 'pdf'))
    shutil.copy2(f"{base2}.png", os.path.join(ART_DIR, 'ms2_fig2_sba_slow_transform_spectra.png'))


def main():
    fit_results = {}
    print("=== OUTLIER-CLEANED (T/Z <= 12) JOINT RAYLEIGH + LOVE MODEL COMPARISON ===")
    for ename in ('20211125_Balleny_LP_Giant', '20200714_Balleny_M52_USGS', '20200404_ScottPAR_HF_Control'):
        df = pd.read_csv(os.path.join(IN_DIR, f'rad_{ename}.csv'))
        csf, ss, has_t = fit_clean_models(df)
        fit_results[ename] = (df, csf, ss, has_t)
        print(f"\n{ename} (n_Z={len(df)}, n_clean_T={has_t.sum()}):")
        print(f"  Horizontal Single Force (CSF, 2-lobed) : phi={csf['phi']:3d}° | VR_Z={csf['VR_Z']:.3f}, VR_T={csf['VR_T']:.3f}, VR_joint={csf['VR_joint']:.3f}")
        print(f"  Strike-Slip Transform DC (4-lobed)     : str={ss['strike']:3d}°/{ss['conj_strike']:3d}° | VR_Z={ss['VR_Z']:.3f}, VR_T={ss['VR_T']:.3f}, VR_joint={ss['VR_joint']:.3f}")

    spec_df, sba_data = measure_broadband_spectra()
    make_phase1_figures(fit_results, sba_data)
    print("\nMS2 PHASE 1B COMPLETE!", flush=True)


if __name__ == '__main__':
    main()
