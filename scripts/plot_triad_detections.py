#!/usr/bin/env python3
"""Plot triad-level detections that contributed to a selected event.

For a given day and event epoch (or lat/lon match from selection CSV), this script:
 - reads the day's triadsraw file (triad indices, time vector, and detection matrices)
 - computes triad centroids and predicted arrival times for the event
 - selects triads that show a detection (e.g., large tritsum) near the predicted arrival
 - produces a multi-panel figure showing:
    * map of stations and triads with contributing triads highlighted
    * per-triad beam time series (tritsum/ampbeam) with detection markers
    * raw station traces for each triad's stations with arrival and triad detection times marked

Usage example:
  python3 scripts/plot_triad_detections.py --project_folder /scratch2/time/day_volumes --day 20200228 --event_epoch 1582859435 --out_dir ./triad_dets

"""
import argparse
import os
import sys
from pathlib import Path
import numpy as np
import glob
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

# allow importing local scripts
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    from scripts import event_viewer
except Exception:
    # import via file location if package import fails
    import importlib.util
    spec = importlib.util.spec_from_file_location('event_viewer', os.path.join(REPO_ROOT, 'scripts', 'event_viewer.py'))
    event_viewer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(event_viewer)

try:
    # Try direct import (if scripts is a package)
    from scripts.plot_triad_geometry import read_triads_header
except Exception:
    # Fallback: load by file path
    import importlib.util
    spec = importlib.util.spec_from_file_location('plot_triad_geometry', os.path.join(REPO_ROOT, 'scripts', 'plot_triad_geometry.py'))
    pg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pg)
    read_triads_header = getattr(pg, 'read_triads_header')
from geopy.distance import geodesic
from obspy import UTCDateTime


def read_triads_full(filename):
    """Read triadsraw file and return header + matrices.

    Returns dict with keys: stalats, stalons, indtri, flo, fhi, mwin, tt (float array),
    velsave, azsave, xcsave, rmssave, asave, tritsum, ttbeam, ampbeam (each ntri x mwin)
    """
    out = {}
    with open(filename, 'rb') as fh:
        def _read_floats(count):
            if count == 0:
                return np.array([], dtype=np.float32)
            data = fh.read(int(count) * 4)
            return np.frombuffer(data, dtype=np.float32)
        def _read_ints(count):
            if count == 0:
                return np.array([], dtype=np.int32)
            data = fh.read(int(count) * 4)
            return np.frombuffer(data, dtype=np.int32)
        # read header (reuse code semantics from read_triads_header)
        import struct
        nsta = int(struct.unpack('f', fh.read(4))[0])
        stalats = _read_floats(nsta)
        stalons = _read_floats(nsta)
        ntri = int(struct.unpack('f', fh.read(4))[0])
        # triad indices as int32 in Fortran order
        if ntri > 0:
            arr = _read_ints(ntri * 3)
            try:
                indtri = arr.reshape((ntri, 3), order='F')
            except Exception:
                indtri = arr.reshape((ntri, 3), order='C')
            if np.min(indtri) >= 1 and np.max(indtri) <= nsta:
                indtri = indtri - 1
        else:
            indtri = np.empty((0,3), dtype=int)
        flo, fhi = _read_floats(2)
        mwin = int(struct.unpack('f', fh.read(4))[0])
        tt = _read_floats(mwin)
        # Now read 8 matrices (ntri * mwin each) in the order written by driver
        matrices = {}
        names = ['velsave','azsave','xcsave','rmssave','asave','tritsum','ttbeam','ampbeam']
        for n in names:
            data = _read_floats(int(ntri * mwin))
            if data.size != 0:
                # Matrices are stored in Fortran (column-major) order matching MATLAB and read_rawTriads_simple
                matrices[n] = data.reshape((ntri, mwin), order='F')
            else:
                matrices[n] = np.zeros((ntri, mwin), dtype=np.float32)

    out.update(dict(stalats=stalats, stalons=stalons, indtri=indtri, flo=flo, fhi=fhi, mwin=mwin, tt=tt))
    out.update(matrices)
    return out


def find_triads_for_event(day_folder, seismicflag, event, tol_s=120.0, min_tritsum=None, top_k=12, surface_vel=None):
    """Return list of triad indices that show detections near event time.

    Uses tritsum peaks near predicted arrival time for triad centroid.
    """
    # locate triadsraw file
    fnpattern = os.path.join(day_folder, f'triadsraw_*_flag{seismicflag}.out')
    files = glob.glob(fnpattern)
    if not files:
        raise FileNotFoundError('No triadsraw file found for day: ' + day_folder)
    # pick first match
    fn = files[0]
    print('Reading triads file', fn)
    tri = read_triads_full(fn)
    stalats = tri['stalats']; stalons = tri['stalons']; indtri = tri['indtri']; tt = tri['tt']; tritsum = tri['tritsum']; ampbeam = tri['ampbeam']

    # compute triad centroids
    ntri = indtri.shape[0]
    centroids = []
    for j in range(ntri):
        ids = indtri[j,:]
        lat = np.mean(stalats[ids])
        lon = np.mean(stalons[ids])
        centroids.append((lat, lon))

    # starting epoch (midnight of day) used when computing tt
    day = os.path.basename(os.path.normpath(day_folder))
    start_epoch = UTCDateTime(f"{day}T00:00:00.0").timestamp

    if surface_vel is not None:
        print(f'[INFO] Using surface velocity {surface_vel} km/s to predict arrivals')

    selected = []
    for j in range(ntri):
        latc, lonc = centroids[j]
        # distance from event to centroid (km)
        try:
            dist = geodesic((event['lat'], event['lon']), (latc, lonc)).km
        except Exception:
            # fallback haversine
            def hav(lat1, lon1, lat2, lon2):
                import math
                R=6371.0
                rlat1, rlon1, rlat2, rlon2 = map(math.radians, [lat1, lon1, lat2, lon2])
                dlat = rlat2 - rlat1; dlon = rlon2 - rlon1
                a = math.sin(dlat/2)**2 + math.cos(rlat1)*math.cos(rlat2)*math.sin(dlon/2)**2
                c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
                return R * c
            dist = hav(event['lat'], event['lon'], latc, lonc)
        # predicted arrival: if surface_vel (km/s) is provided use that; otherwise use event vslow (s/km)
        vslow = event.get('vslow')
        if surface_vel is not None:
            # surface_vel is in km/s -> predicted = epoch + dist / velocity
            predicted = float(event['epoch']) + dist / float(surface_vel)
        else:
            if vslow is None or vslow == 0:
                predicted = float(event['epoch'])
            else:
                predicted = float(event['epoch']) + dist * float(vslow)
        # convert predicted to seconds since start_epoch
        rel_t = predicted - start_epoch
        # find nearest index in tt
        if tt.size == 0:
            continue
        idx_pred = int(np.argmin(np.abs(tt - rel_t)))
        # limit search window in indices corresponding to tol_s seconds
        dt = tt[1] - tt[0] if tt.size > 1 else 1.0
        win = max(1, int(round(tol_s / max(1e-6, dt))))
        i0 = max(0, idx_pred - win); i1 = min(tritsum.shape[1]-1, idx_pred + win)
        seg = tritsum[j, i0:i1+1]
        max_val = float(np.max(seg)) if seg.size>0 else -np.inf
        min_val = float(np.min(seg)) if seg.size>0 else np.inf
        dyn = max_val - min_val
        max_idx = int(np.argmax(seg)) + i0 if seg.size>0 else None
        max_time = start_epoch + tt[max_idx] if max_idx is not None else None
        # additional metrics in case tritsum is uninformative
        amp_seg = ampbeam[j, i0:i1+1]
        amp_max = float(np.max(np.abs(amp_seg))) if amp_seg.size>0 else 0.0
        xcarr = tri.get('xcsave', None)
        xc_seg = xcarr[j, i0:i1+1] if (xcarr is not None and xcarr.size>0) else np.zeros_like(seg)
        xc_max = float(np.max(np.abs(xc_seg))) if xc_seg.size>0 else 0.0
        # choose metric: prefer tritsum if it has non-trivial dynamic range, else xcsave or ampbeam
        metric_val = max_val
        metric_name = 'tritsum'
        if dyn < 1e-3:
            # tritsum is unpopulated (constant -10); pick peak from ampbeam or xcsave instead
            if xc_max > 1e-6:
                metric_val = xc_max
                metric_name = 'xcsave'
                max_idx = int(np.argmax(np.abs(xc_seg))) + i0 if xc_seg.size > 0 else max_idx
            elif amp_max > 1e-6:
                metric_val = amp_max
                metric_name = 'ampbeam'
                max_idx = int(np.argmax(np.abs(amp_seg))) + i0 if amp_seg.size > 0 else max_idx
            else:
                metric_val = max_val
                metric_name = 'tritsum'
            ttbeam_arr = tri.get('ttbeam', None)
            if max_idx is not None:
                tb_v = float(ttbeam_arr[j, max_idx]) if (ttbeam_arr is not None and ttbeam_arr.size > 0) else 0.0
                max_time = start_epoch + (tb_v if tb_v > 0.0 else float(tt[max_idx]))
        # apply simple threshold to select (if min_tritsum is None we'll pick top_k after loop)
        if min_tritsum is not None:
            if metric_val > min_tritsum:
                selected.append(dict(tri_index=j, centroid=(latc, lonc), dist=dist, predicted=predicted, rel_t=rel_t, max_val=max_val, max_idx=max_idx, max_time=max_time, metric_val=metric_val, metric_name=metric_name))
        else:
            selected.append(dict(tri_index=j, centroid=(latc, lonc), dist=dist, predicted=predicted, rel_t=rel_t, max_val=max_val, max_idx=max_idx, max_time=max_time, metric_val=metric_val, metric_name=metric_name))
    # sort by selected metric descending
    selected = sorted(selected, key=lambda x: x['metric_val'], reverse=True)
    # if no explicit threshold provided, limit to top_k triads
    if min_tritsum is None:
        selected = selected[:int(top_k)]
    tri.update({'stalats':stalats,'stalons':stalons,'indtri':indtri,'tt':tt,'ampbeam':ampbeam,'tritsum':tritsum})
    return tri, selected


def make_triad_figure(day_folder, event, tri_data, selected_triads, stations, out_png, max_triads=6, pre=5.0, post=30.0, show_all_triads=False, summary_only=False, heatmap_rows=60, separate_heatmap=False, normalize_rows=False):
    """Create a triad diagnostic figure.

    selected_triads: list of triad info dicts (sorted by selection metric)
    max_triads: number of triads to plot in detail (-1 for all)
    show_all_triads: if True, map and heatmap will include all selected triads
    """
    # Determine triads for detailed panels
    if max_triads < 0:
        tri_sel = selected_triads[:]  # all
    else:
        tri_sel = selected_triads[:max_triads]
    # For map/heatmap we may want to show the full selected set if requested
    if show_all_triads:
        tri_for_map = selected_triads[:]
    else:
        tri_for_map = tri_sel
    n = len(tri_sel)
    if n == 0:
        raise ValueError('No triads selected for event')

    # Build base figure: left column map, right column stacked triad-beam+station traces
    fig = plt.figure(figsize=(12, 3 + n * 2.5))
    # map
    ax_map = fig.add_axes([0.02, 0.02, 0.30, 0.96])
    ax_map.set_title('Triads contributing to event')
    # plot all stations
    stalats = tri_data['stalats']; stalons = tri_data['stalons']
    ax_map.scatter(stalons, stalats, c='lightgray', s=20)
    # label all
    for i,(lat,lon) in enumerate(zip(stalats, stalons)):
        ax_map.text(lon, lat, f'{i}', fontsize=6)

    # plot selected triads with better styling and label the metric used
    for k, triinfo in enumerate(tri_sel):
        j = triinfo['tri_index']
        ids = tri_data['indtri'][j,:]
        poly_lons = tri_data['stalons'][ids].tolist() + [tri_data['stalons'][ids[0]]]
        poly_lats = tri_data['stalats'][ids].tolist() + [tri_data['stalats'][ids[0]]]
        ax_map.plot(poly_lons, poly_lats, '-', linewidth=1.6, label=f'triad {j}', zorder=3, alpha=0.8)
        # centroid
        latc, lonc = triinfo['centroid']; ax_map.scatter(lonc, latc, s=50, marker='*', color='red', zorder=5)
        # annotate detection time and metric if available
        metric_name = triinfo.get('metric_name', 'tritsum')
        metric_val = triinfo.get('metric_val', 0.0)
        if triinfo.get('max_time') is not None:
            try:
                utcstr = UTCDateTime(triinfo['max_time']).strftime('%Y-%m-%d %H:%M:%S UTC')
            except Exception:
                utcstr = f'{triinfo["max_time"]:.1f}s'
            ax_map.text(lonc, latc, f" {j} ({metric_name}={metric_val:.2g})\n{utcstr}", fontsize=7)
        else:
            ax_map.text(lonc, latc, f" {j} ({metric_name}={metric_val:.2g})", fontsize=7)

    ax_map.set_xlabel('Lon'); ax_map.set_ylabel('Lat')

    # right side: per-triad stacked plotting
    # Heatmap panel: show tritsum (or fallback metric) across selected triads × time
    try:
        hm_left = 0.35
        hm_bottom = 0.96 - 0.18
        hm_width = 0.62
        hm_height = 0.16
        ax_hm = fig.add_axes([hm_left, hm_bottom, hm_width, hm_height])
        ax_hm.set_title('Triad tritsum heatmap (selected triads)')
        # build matrix of tritsum for triads shown on the map/heatmap (tri_for_map)
        tt = tri_data['tt']
        n_map = len(tri_for_map)
        # cap the number of rows to keep the heatmap readable (user can set via heatmap_rows)
        MAX_HEATMAP_ROWS = int(heatmap_rows)
        if n_map > MAX_HEATMAP_ROWS:
            print(f'[INFO] {n_map} triads to show on heatmap; limiting to top {MAX_HEATMAP_ROWS} for readability')
            tri_for_heat = tri_for_map[:MAX_HEATMAP_ROWS]
        else:
            tri_for_heat = tri_for_map
        m = np.zeros((len(tri_for_heat), tt.size), dtype=float)
        tri_indices = []
        for ii, triinfo in enumerate(tri_for_heat):
            j = triinfo['tri_index']
            tri_indices.append(j)
            row = tri_data['tritsum'][j, :].astype(float)
            m[ii, :] = row
        # If tritsum is essentially flat, use ampbeam as fallback and annotate
        dynamic = m.max() - m.min()
        fallback_used = False
        if dynamic < 1e-6:
            # use ampbeam matrix scaled
            mm = np.zeros_like(m)
            for ii, j in enumerate(tri_indices):
                mm[ii, :] = tri_data['ampbeam'][j, :]
            m = mm
            fallback_used = True
        # Mask invalid values
        m_mask = np.ma.masked_invalid(m)
        # robust vmin/vmax using percentiles but handle constant arrays
        try:
            vmin = np.nanpercentile(m_mask, 5)
            vmax = np.nanpercentile(m_mask, 95)
        except Exception:
            vmin = np.nanmin(m_mask)
            vmax = np.nanmax(m_mask)
        if np.isclose(vmin, vmax):
            vmin = np.nanmin(m_mask) - 1.0
            vmax = np.nanmax(m_mask) + 1.0
        im = ax_hm.imshow(m_mask, aspect='auto', origin='lower', extent=(tt[0], tt[-1], 0, n), cmap='viridis', vmin=vmin, vmax=vmax)
        ax_hm.set_ylabel('selected triad (row)')
        ax_hm.set_xlabel('Seconds since day start')
        # annotate predicted times for each triad as small ticks on heatmap (y at row +/- 0.4)
        for ii, triinfo in enumerate(tri_for_heat):
            rp = triinfo.get('rel_t')
            if rp is not None and rp >= tt[0] and rp <= tt[-1]:
                ax_hm.plot([rp, rp], [ii + 0.1, ii + 0.9], color='green', linewidth=0.7)
            # mark detected peak
            if triinfo.get('max_idx') is not None:
                dt = tri_data['tt'][triinfo['max_idx']]
                if dt >= tt[0] and dt <= tt[-1]:
                    ax_hm.plot([dt, dt], [ii + 0.1, ii + 0.9], color='red', linewidth=0.6)
        cbar = fig.colorbar(im, ax=ax_hm, orientation='vertical', fraction=0.05, pad=0.02)
        cbar.ax.tick_params(labelsize=6)
        if fallback_used:
            ax_hm.text(0.98, 0.98, 'ampbeam used (tritsum flat)', transform=ax_hm.transAxes, ha='right', va='top', fontsize=7, color='white', bbox=dict(facecolor='black', alpha=0.4))
        # Optionally write a separate high-quality heatmap
        try:
            if separate_heatmap:
                rows = m_mask.copy()
                # normalize rows individually if requested
                if normalize_rows:
                    rows2 = np.zeros_like(rows, dtype=float)
                    for r in range(rows.shape[0]):
                        rowr = rows[r, :]
                        if np.all(np.isnan(rowr)):
                            rows2[r, :] = rowr
                        else:
                            rmin = np.nanpercentile(rowr, 5)
                            rmax = np.nanpercentile(rowr, 95)
                            if np.isclose(rmin, rmax):
                                rows2[r, :] = rowr - rmin
                            else:
                                rows2[r, :] = (rowr - rmin) / (rmax - rmin)
                    rows = rows2
                try:
                    vmin2 = np.nanpercentile(rows, 5)
                    vmax2 = np.nanpercentile(rows, 95)
                except Exception:
                    vmin2 = np.nanmin(rows); vmax2 = np.nanmax(rows)
                if np.isclose(vmin2, vmax2):
                    vmin2 = np.nanmin(rows) - 1.0; vmax2 = np.nanmax(rows) + 1.0
                fig2, ax2 = plt.subplots(figsize=(10, max(2, 0.25 * rows.shape[0] + 1)))
                cax = ax2.imshow(rows, aspect='auto', origin='lower', extent=(tt[0], tt[-1], 0, rows.shape[0]), cmap='magma', vmin=vmin2, vmax=vmax2)
                ax2.set_xlabel('Seconds since day start')
                ax2.set_ylabel('selected triad (row)')
                # annotate predicted and detected times, and mark detected rows strongly
                detected_info = []
                for ii, triinfo in enumerate(tri_for_heat):
                    # predicted arrival marker
                    if triinfo.get('rel_t') is not None:
                        rt = triinfo['rel_t']
                        if rt >= tt[0] and rt <= tt[-1]:
                            ax2.plot([rt, rt], [ii + 0.05, ii + 0.95], color='lime', linewidth=0.6)
                    # triad peak marker (time of detection)
                    if triinfo.get('max_idx') is not None:
                        dt = tri_data['tt'][triinfo['max_idx']]
                        if dt >= tt[0] and dt <= tt[-1]:
                            ax2.plot([dt, dt], [ii + 0.05, ii + 0.95], color='cyan', linewidth=0.6)
                            # store detection info for later annotation (row index, detection time, offset from predicted)
                            rel_pred = triinfo.get('rel_t') if triinfo.get('rel_t') is not None else np.nan
                            detected_info.append((ii, dt, dt - rel_pred))
                # Annotate detections with a small red circle at the detection time and a numeric offset label (seconds from predicted)
                if len(detected_info) > 0:
                    # compute day's epoch start for absolute UTC time labels
                    dayname = os.path.basename(os.path.normpath(day_folder))
                    start_epoch = UTCDateTime(f"{dayname}T00:00:00.0").timestamp
                    for (ii, dt, offset_s) in detected_info:
                        # red circle marker
                        ax2.plot(dt, ii + 0.5, marker='o', color='red', markersize=4, zorder=6)
                        # label showing offset in seconds relative to predicted arrival
                        try:
                            # include absolute UTC time (HH:MM:SS) plus offset in seconds
                            try:
                                abs_time = UTCDateTime(start_epoch + float(dt)).strftime('%H:%M:%S')
                            except Exception:
                                abs_time = ''
                            lbl = f"{abs_time} / {offset_s:+.1f}s"
                        except Exception:
                            lbl = ''
                        # place label slightly to the right of marker, but clamp within axis
                        x_text = dt + (tt[-1] - tt[0]) * 0.01
                        if x_text > tt[-1]:
                            x_text = dt - (tt[-1] - tt[0]) * 0.02
                        ax2.text(x_text, ii + 0.5, lbl, color='red', fontsize=6, va='center', ha='left', bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
                # add a legend explaining symbols
                from matplotlib.lines import Line2D
                legend_elems = [Line2D([0], [0], color='lime', lw=1, label='predicted arrival'),
                                Line2D([0], [0], color='cyan', lw=1, label='triad peak'),
                                Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=6, label='triad detection (offset)')]
                ax2.legend(handles=legend_elems, fontsize=6, loc='upper right', framealpha=0.8)
                cbar2 = fig2.colorbar(cax, ax=ax2, fraction=0.03)
                cbar2.ax.tick_params(labelsize=6)
                # y labels if not too many
                if rows.shape[0] <= 80:
                    ax2.set_yticks(np.arange(0, rows.shape[0]) + 0.5)
                    ax2.set_yticklabels([str(tri_for_heat[r]['tri_index']) for r in range(rows.shape[0])], fontsize=6)
                heat_png = os.path.splitext(out_png)[0] + '_heatmap.png'
                fig2.tight_layout()
                fig2.savefig(heat_png, dpi=200)
                plt.close(fig2)
                print('Wrote heatmap to', heat_png)
        except Exception as e:
            print('Failed to write separate heatmap:', e)
    except Exception:
        # If heatmap fails, continue to per-triad plotting
        pass

    # If user requested summary-only output, save figure now and write a compact CSV summary
    # This avoids creating the detailed per-triad panels which speeds up batch runs
    if summary_only:
        outdir = os.path.dirname(out_png)
        if outdir and not os.path.exists(outdir):
            os.makedirs(outdir, exist_ok=True)
        try:
            fig.text(0.5, 0.01, 'Summary figure: map + heatmap only', ha='center', va='bottom', fontsize=8, bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
        except Exception:
            pass
        fig.savefig(out_png, dpi=150, bbox_inches='tight')
        plt.close(fig)
        # write CSV summary for triads shown on the map/heatmap
        try:
            import csv
            csvp = os.path.splitext(out_png)[0] + '_triad_summary.csv'
            with open(csvp, 'w', newline='') as fh:
                writer = csv.writer(fh)
                writer.writerow(['tri_index','centroid_lat','centroid_lon','dist_km','metric_name','metric_val','max_time_iso','max_idx','rel_pred_s'])
                for triinfo in tri_for_map:
                    max_time_iso = ''
                    if triinfo.get('max_time') is not None:
                        try:
                            max_time_iso = UTCDateTime(triinfo['max_time']).strftime('%Y-%m-%dT%H:%M:%S')
                        except Exception:
                            max_time_iso = str(triinfo.get('max_time'))
                    writer.writerow([triinfo['tri_index'], f"{triinfo['centroid'][0]:.6f}", f"{triinfo['centroid'][1]:.6f}", f"{triinfo['dist']:.2f}", triinfo.get('metric_name',''), f"{triinfo.get('metric_val',0):.6g}", max_time_iso, triinfo.get('max_idx',''), f"{triinfo.get('rel_t',0):.2f}"])
            print('Wrote triad summary CSV to', csvp)
        except Exception as e:
            print('Failed to write triad summary CSV:', e)
        return

    for k, triinfo in enumerate(tri_sel):
        top = 0.96 - k * (0.9 / max(1, n))
        height = 0.9 / max(1, n)
        ax_beam = fig.add_axes([0.35, top - 0.35 * height, 0.62, 0.25 * height])
        ax_traces = fig.add_axes([0.35, top - 0.75 * height, 0.62, 0.50 * height])
        j = triinfo['tri_index']
        tt = tri_data['tt']; tritsum = tri_data['tritsum'][j,:]; amp = tri_data['ampbeam'][j,:]
        # times relative to day start
        day = os.path.basename(os.path.normpath(day_folder))
        start_epoch = UTCDateTime(f"{day}T00:00:00.0").timestamp
        abs_times = tt + start_epoch
        # plot tritsum and amp (normalized)
        ax_beam.plot(tt, tritsum, label='tritsum')
        ax_beam.plot(tt, amp / (np.max(np.abs(amp)) + 1e-12) * np.max(np.abs(tritsum)), label='amp (scaled)', alpha=0.7)
        # mark event predicted time and detected peak, shade detection window
        rel_pred = triinfo['rel_t']
        ax_beam.axvline(rel_pred, color='green', linestyle='--', label='predicted')
        # detection peak
        if triinfo.get('max_idx') is not None:
            det_t = tri_data['tt'][triinfo['max_idx']]
            ax_beam.axvline(det_t, color='red', linestyle=':', label='triad peak')
            # compute shading pad based on tt spacing
            try:
                dt = float(tri_data['tt'][1] - tri_data['tt'][0]) if len(tri_data['tt'])>1 else 1.0
            except Exception:
                dt = 1.0
            pad = max(1.0, dt * 2.0)
            ax_beam.axvspan(det_t - pad, det_t + pad, color='red', alpha=0.08)
            ax_beam.text(det_t + pad, 0.9 * np.max(tritsum), f"det @{det_t:.1f}s\n{metric_name}={metric_val:.2g}", color='red', fontsize=6)
        # also shade predicted region (small)
        try:
            dt = float(tri_data['tt'][1] - tri_data['tt'][0]) if len(tri_data['tt'])>1 else 1.0
        except Exception:
            dt = 1.0
        ppad = max(1.0, dt * 2.0)
        ax_beam.axvspan(rel_pred - ppad, rel_pred + ppad, color='green', alpha=0.06)
        ax_beam.set_xlabel('Seconds since day start')
        ax_beam.set_ylabel('Triad beam')
        ax_beam.legend(fontsize=6)

        # now plot raw traces for the three stations
        ids = tri_data['indtri'][j,:]
        max_len = 0
        y = 0
        for sidx, sta_idx in enumerate(ids):
            sta_code = None
            # resolve station code via nearest-neighbor mapping (inventory coords may not match exactly)
            best = None; bd = 1e12
            for code, (lat, lon) in stations.items():
                try:
                    d = geodesic((tri_data['stalats'][sta_idx], tri_data['stalons'][sta_idx]), (lat, lon)).km
                except Exception:
                    # fallback haversine
                    import math
                    rlat1, rlon1, rlat2, rlon2 = map(math.radians, [tri_data['stalats'][sta_idx], tri_data['stalons'][sta_idx], lat, lon])
                    a = math.sin((rlat2-rlat1)/2)**2 + math.cos(rlat1)*math.cos(rlat2)*math.sin((rlon2-rlon1)/2)**2
                    d = 6371.0 * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
                if d < bd:
                    bd = d; best = code
            sta_code = best
            if sta_code is None:
                # fallback to numeric index
                sta_code = f'idx{sta_idx}'
            # record nearest distance for debug
            if stations and sta_code in stations:
                nearest_km = geodesic((tri_data['stalats'][sta_idx], tri_data['stalons'][sta_idx]), stations[sta_code]).km
            else:
                nearest_km = None
            # compute station arrival (event predicted)
            dist = triinfo['dist']
            vslow = event.get('vslow')
            if vslow is None or vslow == 0:
                arrival = float(event['epoch'])
            else:
                arrival = float(event['epoch']) + geodesic((event['lat'], event['lon']), (tri_data['stalats'][sta_idx], tri_data['stalons'][sta_idx])).km * float(vslow)
            # load station window around its arrival
            mfile = event_viewer.find_mseed_for_station(day_folder, sta_code)
            tr = None
            if mfile is not None:
                tr = event_viewer.load_trace_window(mfile, sta_code, arrival, pre=pre, post=post, fmin=None, fmax=None, resample_rate=50, taper=0.5, pad=5.0)
            if tr is None:
                # draw placeholder label
                ax_traces.text(-pre, -y, f'{sta_code} (no data)', fontsize=6, color='gray')
                y += 1
                continue
            data = tr.data.astype(float)
            data = data - np.nanmean(data)
            amp98 = float(np.nanpercentile(np.abs(data), 98)) if tr.stats.npts>0 else 1.0
            scale = amp98 if amp98>1e-12 else np.max(np.abs(data))
            norm = data / (scale if scale else 1.0)
            times = np.arange(tr.stats.npts) * float(tr.stats.delta) - pre
            ax_traces.plot(times, norm * 0.5 + (sidx * 1.2), color='black')
            # mark predicted arrival for station (relative to station window this is at t=0)
            ax_traces.axvline(0.0, color='red', linewidth=0.6)
            # mark triad peak time relative to day start converted to station window coordinates
            if triinfo.get('max_time') is not None:
                tri_peak_rel = triinfo['max_time'] - arrival
                ax_traces.axvline(tri_peak_rel, color='blue', linewidth=0.6, linestyle=':')
                # annotate detection location/time on the trace
                # clamp annotation x to plotting window to avoid expanding figure bbox
                xtext = tri_peak_rel + 0.5
                xmin = -float(pre) + 0.5
                xmax = float(post) - 0.5
                if xtext < xmin:
                    xtext = xmin
                if xtext > xmax:
                    xtext = xmax
                ax_traces.text(xtext, sidx * 1.2, f'DET {tri_peak_rel:.1f}s', color='blue', fontsize=6, bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
                ax_traces.text(post + 0.5, sidx * 1.2, f'{sta_code} ({int(dist)} km) dNN={nearest_km:.1f}km' if nearest_km is not None else f'{sta_code} ({int(dist)} km)', fontsize=6)
            y += 1
        ax_traces.set_xlim(-pre, post)
        ax_traces.set_ylim(-0.5, max(1.2 * len(ids) + 0.5, 1.0))
        ax_traces.set_xlabel('Seconds relative to station arrival')
        ax_traces.set_yticks([])

    # Save figure
    outdir = os.path.dirname(out_png)
    if outdir and not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)
    # add explanatory caption about detection markers
    try:
        fig.text(0.5, 0.99, 'Red shaded: triad detection window (peak). Green shaded: predicted arrival window. Blue line: triad detection on traces.', ha='center', va='top', fontsize=8, bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
    except Exception:
        pass
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Wrote triad detection figure to', out_png)
    # Also write a CSV summary next to the PNG for quick inspection
    try:
        import csv
        csvp = os.path.splitext(out_png)[0] + '_triad_summary.csv'
        with open(csvp, 'w', newline='') as fh:
            writer = csv.writer(fh)
            writer.writerow(['tri_index','centroid_lat','centroid_lon','dist_km','metric_name','metric_val','max_time_iso','max_idx','rel_pred_s'])
            for triinfo in tri_sel:
                max_time_iso = ''
                if triinfo.get('max_time') is not None:
                    try:
                        max_time_iso = UTCDateTime(triinfo['max_time']).strftime('%Y-%m-%dT%H:%M:%S')
                    except Exception:
                        max_time_iso = str(triinfo.get('max_time'))
                writer.writerow([triinfo['tri_index'], f"{triinfo['centroid'][0]:.6f}", f"{triinfo['centroid'][1]:.6f}", f"{triinfo['dist']:.2f}", triinfo.get('metric_name',''), f"{triinfo.get('metric_val',0):.6g}", max_time_iso, triinfo.get('max_idx',''), f"{triinfo.get('rel_t',0):.2f}"])
        print('Wrote triad summary CSV to', csvp)
    except Exception as e:
        print('Failed to write triad summary CSV:', e)


def main():
    parser = argparse.ArgumentParser(description='Plot triad-level detections for a selected event')
    parser.add_argument('--project_folder', type=str, required=True)
    parser.add_argument('--day', type=str, required=False, default=None, help='Optional day (YYYYMMDD). Required for single-event mode; ignored in batch --event_csv mode if omitted')
    parser.add_argument('--seismicflag', type=int, default=6)
    parser.add_argument('--event_epoch', type=int, default=None, help='Epoch of event (if omitted, supply --lat/--lon)')
    parser.add_argument('--lat', type=float, default=None)
    parser.add_argument('--lon', type=float, default=None)
    parser.add_argument('--event_csv', type=str, default=None, help='CSV file with selected events (lat,lon rows)')
    parser.add_argument('--out_dir', type=str, default='./triad_plots')
    parser.add_argument('--max_triads', type=int, default=6)
    parser.add_argument('--show_all_triads', action='store_true', help='If set, show all selected triads on the map and heatmap (detailed panels still limited by --max_triads unless set to -1)')
    parser.add_argument('--use_surface_vel', action='store_true', help='If set, compute predicted arrivals using a surface wave velocity (km/s) instead of event vslow')
    parser.add_argument('--surface_vel', type=float, default=3.5, help='Surface wave velocity in km/s used when --use_surface_vel is set (default: 3.5 km/s)')
    parser.add_argument('--summary_only', action='store_true', help='Produce compact map+heatmap-only figures (no detailed per-triad panels)')
    parser.add_argument('--separate_heatmap', action='store_true', help='Also save the triad heatmap as a separate, higher-resolution figure (named *_heatmap.png)')
    parser.add_argument('--heatmap_rows', type=int, default=60, help='Maximum number of heatmap rows to show (default: 60)')
    parser.add_argument('--normalize_rows', action='store_true', help='Normalize each heatmap row individually (helps when values vary a lot between triads)')
    parser.add_argument('--tol_s', type=float, default=120.0)
    parser.add_argument('--min_tritsum', type=float, default=None, help='Minimum triad tritsum value to consider a detection; if omitted, top_k triads are used')
    parser.add_argument('--pre', type=float, default=5.0)
    parser.add_argument('--post', type=float, default=30.0)
    args = parser.parse_args()

    # If an event CSV is supplied, batch over rows
    if args.event_csv:
        import csv
        # Build list of day folders under project_folder
        day_folders = [os.path.join(args.project_folder, d) for d in os.listdir(args.project_folder) if os.path.isdir(os.path.join(args.project_folder, d)) and d.isdigit() and len(d) == 8]
        day_folders = sorted(day_folders)
        with open(args.event_csv, 'r') as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                try:
                    lat = float(r.get('lat'))
                    lon = float(r.get('lon'))
                except Exception:
                    continue
                # search through days to find a matching event
                found = False
                for day_folder in day_folders:
                    events = event_viewer.parse_sourcelocs_for_day(day_folder, args.seismicflag)
                    for e in events:
                        if e.get('lat') is None or e.get('lon') is None:
                            continue
                        if abs(float(e['lat']) - lat) <= 1e-4 and abs(float(e['lon']) - lon) <= 1e-4:
                            ev = e
                            found = True
                            break
                    if found:
                        break
                if not found:
                    print(f'No matching event for {lat},{lon} in project folder — skipping')
                    continue
                day = os.path.basename(os.path.normpath(day_folder))
                print(f'Found event for {lat},{lon} in day {day}')
                stations = event_viewer.read_inventory_from_day(day_folder)
                surface_vel = args.surface_vel if args.use_surface_vel else None
                tri_data, selected = find_triads_for_event(day_folder, args.seismicflag, ev, tol_s=args.tol_s, min_tritsum=args.min_tritsum, surface_vel=surface_vel)
                print(f'Event {lat},{lon} (day {day}) — found {len(selected)} triads')
                out_png = os.path.join(args.out_dir, f"triads_{day}_{int(ev.get('epoch') or 0)}_{ev.get('lat'):.4f}_{ev.get('lon'):.4f}.png")
                make_triad_figure(day_folder, ev, tri_data, selected, stations, out_png, max_triads=args.max_triads, pre=args.pre, post=args.post, show_all_triads=args.show_all_triads, summary_only=args.summary_only, heatmap_rows=args.heatmap_rows, separate_heatmap=args.separate_heatmap, normalize_rows=args.normalize_rows)
        return

    # find single event dict
    ev = None
    if args.event_epoch is not None:
        events = event_viewer.parse_sourcelocs_for_day(os.path.join(args.project_folder, args.day), args.seismicflag)
        for e in events:
            if e.get('epoch') == args.event_epoch:
                ev = e; break
    else:
        # attempt to match by lat/lon
        events = event_viewer.parse_sourcelocs_for_day(os.path.join(args.project_folder, args.day), args.seismicflag)
        for e in events:
            if args.lat is not None and args.lon is not None and abs(float(e.get('lat',999)) - args.lat) < 1e-4 and abs(float(e.get('lon',999)) - args.lon) < 1e-4:
                ev = e; break
    if ev is None:
        print('Could not locate event for provided epoch/lat/lon in day folder')
        return

    day_folder = os.path.join(args.project_folder, args.day)
    # read station inventory for station code mapping
    stations = event_viewer.read_inventory_from_day(day_folder)

    surface_vel = args.surface_vel if args.use_surface_vel else None
    tri_data, selected = find_triads_for_event(day_folder, args.seismicflag, ev, tol_s=args.tol_s, min_tritsum=args.min_tritsum, surface_vel=surface_vel)
    print(f'Found {len(selected)} triads with tritsum > {args.min_tritsum} within {args.tol_s}s of predicted arrival')

    out_png = os.path.join(args.out_dir, f"triads_{args.day}_{int(ev.get('epoch') or 0)}_{ev.get('lat'):.4f}_{ev.get('lon'):.4f}.png")
    make_triad_figure(day_folder, ev, tri_data, selected, stations, out_png, max_triads=args.max_triads, pre=args.pre, post=args.post, show_all_triads=args.show_all_triads, summary_only=args.summary_only, heatmap_rows=args.heatmap_rows, separate_heatmap=args.separate_heatmap, normalize_rows=args.normalize_rows)


if __name__ == '__main__':
    main()
