#!/usr/bin/env python3
"""Event viewer utility.

Creates a small event map and waveform panel for a single detection event.

Usage (example):
  python3 scripts/event_viewer.py --project_folder /scratch2/time/day_volumes --day 20210309 --event_epoch 1615249200

The script will:
 - read SourceLocs_*_flag{N}.txt for the requested day and event
 - read the station inventory (dailyinventory.xml) for station locations
 - compute arrival times using distance * vslow (s/km) and event epoch
 - read per-station MSEED files (Z-channel by default) and plot a short time window
 - mark arrival times on each seismogram

This is a non-interactive viewer that writes a PNG for an event.
"""

import argparse, os, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

try:
    from obspy import read, read_inventory, UTCDateTime
except Exception:
    read = None
    read_inventory = None
    UTCDateTime = None

try:
    from pyproj import Geod
    geod = Geod(ellps='WGS84')
except Exception:
    geod = None
def parse_sourcelocs_for_day(day_folder, seismicflag):
    """Return list of event dicts for a day folder by parsing SourceLocs files.

    Each dict contains: epoch (int), lat, lon, emin, emaj, elang, vslow, nTri (if present)
    """
    out = []
    path = os.path.join(day_folder, f'SourceLocs_*_flag{seismicflag}.txt')
    files = glob.glob(path)
    for f in files:
        with open(f, 'r') as fh:
            lines = [l.rstrip('\n') for l in fh.readlines() if l.strip()]
        if len(lines) <= 1:
            continue
        # inspect header tokens (first line) to map common column names
        header = lines[0]
        header_tokens = [t for t in header.replace(',', ' ').split()]
        ht = [t.lower() for t in header_tokens]
        use_index_map = {}
        for i, token in enumerate(ht):
            if 'lat' not in use_index_map and (token in ('lat', 'latitude') or 'lat' in token):
                use_index_map['lat'] = i
            if 'lon' not in use_index_map and (token in ('lon', 'longitude') or 'lon' in token):
                use_index_map['lon'] = i
            # Match Vslow / Vslow(s/km) / slowness explicitly, excluding VslowErr
            if 'vslow' not in use_index_map and ('err' not in token) and (
                token in ('vslow', 'slowness') or token.startswith('vslow(')
            ):
                use_index_map['vslow'] = i
            if 'nTri' not in use_index_map and (token in ('ntri', 'ntriad') or 'ntri' in token):
                use_index_map['nTri'] = i

        for line in lines[1:]:
            toks = line.split()
            if len(toks) < 6:
                continue

            # Detect epoch at first token if it's a large integer-like
            try:
                epoch = int(float(toks[0]))
                if epoch < 1000000000:  # not a unix timestamp
                    # try to find the epoch later (common variants put it at the end)
                    epoch = None
            except Exception:
                epoch = None

            # Find lat/lon as a pair of floats in valid ranges scanning tokens
            lat = lon = None
            lat_idx = lon_idx = None
            for i in range(len(toks) - 1):
                try:
                    a = float(toks[i]); b = float(toks[i + 1])
                except Exception:
                    continue
                if -90 <= a <= 90 and -180 <= b <= 180:
                    lat, lon = a, b
                    lat_idx = i; lon_idx = i + 1
                    break
                if -90 <= b <= 90 and -180 <= a <= 180:
                    lat, lon = b, a
                    lat_idx = i + 1; lon_idx = i
                    break
            # prefer header mapping if available
            if 'lat' in use_index_map and 'lon' in use_index_map:
                try:
                    lat = float(toks[use_index_map['lat']])
                    lon = float(toks[use_index_map['lon']])
                    lat_idx = use_index_map['lat']; lon_idx = use_index_map['lon']
                except Exception:
                    # fallback to scanned values
                    pass
            if lat is None:
                continue

            # Skip obviously invalid coordinates (0,0) which are placeholders in some files
            try:
                if float(lat) == 0.0 and float(lon) == 0.0:
                    # most valid events will not be exactly at 0,0 — skip
                    continue
            except Exception:
                pass

            # vslow is usually after lat/lon; prefer header mapping then search forward for next float that could be slowness
            vslow = None
            if 'vslow' in use_index_map:
                try:
                    vslow = float(toks[use_index_map['vslow']])
                    vslow_idx = use_index_map['vslow']
                except Exception:
                    vslow = None
            if vslow is None and lat_idx is not None:
                for j in range(lat_idx + 1, min(len(toks), lat_idx + 20)):
                    try:
                        val = float(toks[j])
                    except Exception:
                        continue
                    # Heuristic: vslow is usually small positive or zero; values > 100 are unlikely
                    if -1000 < val < 1000:
                        vslow = val
                        vslow_idx = j
                        break
            # nTri often near end; prefer header mapping then fallback to scanning
            nTri = -1
            if 'nTri' in use_index_map:
                try:
                    nTri = int(round(float(toks[use_index_map['nTri']])))
                except Exception:
                    nTri = -1
            else:
                for j in range(len(toks) - 1, -1, -1):
                    try:
                        iv = int(round(float(toks[j])))
                        if 0 <= iv <= 1000:
                            nTri = iv
                            break
                    except Exception:
                        continue

            event = dict(epoch=epoch, lat=lat, lon=lon, vslow=vslow, nTri=nTri, raw=line, file=os.path.basename(f))
            out.append(event)
    return out


def read_inventory_from_day(day_folder):
    """Try to load dailyinventory.xml from the day folder and return station dict.

    Returns dict: station_code -> (lat, lon)
    """
    invfile = os.path.join(day_folder, 'dailyinventory.xml')
    stations = {}
    if read_inventory is None:
        print('obspy not available: cannot read StationXML')
        return stations
    if not os.path.exists(invfile):
        print('No dailyinventory.xml found in', day_folder)
        return stations
    try:
        inv = read_inventory(invfile)
    except Exception as e:
        print('Failed to read inventory:', e)
        return stations
    for net in inv:
        for sta in net:
            name = sta.code
            if sta.latitude is None or sta.longitude is None:
                continue
            stations[name] = (float(sta.latitude), float(sta.longitude))
    return stations


def distance_km(lat1, lon1, lat2, lon2):
    if geod is None:
        # fallback haversine
        from math import radians, sin, cos, sqrt, atan2
        R = 6371.0
        rlat1, rlon1, rlat2, rlon2 = map(radians, [lat1, lon1, lat2, lon2])
        dlat = rlat2 - rlat1
        dlon = rlon2 - rlon1
        a = sin(dlat/2)**2 + cos(rlat1)*cos(rlat2)*sin(dlon/2)**2
        c = 2 * atan2(sqrt(a), sqrt(1-a))
        return R * c
    else:
        az1, az2, dist_m = geod.inv(lon1, lat1, lon2, lat2)
        return dist_m / 1000.0


def find_mseed_for_station(day_folder, station, channel_pattern='HHZ'):
    # glob for station files with channel pattern; support a list of fallback patterns
    if isinstance(channel_pattern, (list, tuple)):
        patterns = channel_pattern
    else:
        patterns = [channel_pattern]
    # common fallbacks that include Z channels if user passes a single pattern
    common_z = ['HHZ', 'BHZ', 'EHZ', 'HH1', 'HH2', 'HHE', 'HHZ']
    # If the provided pattern is a single token like 'HHZ', extend with fallbacks
    if len(patterns) == 1:
        for p in common_z:
            if p not in patterns:
                patterns.append(p)

    for pat in patterns:
        pats = [os.path.join(day_folder, f'*{station}*{pat}*mseed'), os.path.join(day_folder, f'*.{station}.*{pat}*mseed')]
        for p in pats:
            files = glob.glob(p)
            if files:
                # pick first match
                return files[0]
    # As a last resort, return any mseed file that contains the station token
    anyp = os.path.join(day_folder, f'*{station}*mseed')
    files = glob.glob(anyp)
    if files:
        return files[0]
    return None


def load_trace_window(mseed_file, station, arrival_time, pre=5.0, post=30.0, fmin=None, fmax=None, resample_rate=None, taper=0.5, pad=5.0):
    if read is None or UTCDateTime is None:
        return None
    try:
        st = read(mseed_file)
    except Exception as e:
        print('Failed to read mseed', mseed_file, e)
        return None
    # try to find trace with station code and Z channel
    tr = None
    for candidate in st:
        if hasattr(candidate.stats, 'station') and candidate.stats.station and station in candidate.stats.station:
            # prefer Z or HHZ
            chan = candidate.stats.channel.upper()
            if 'Z' in chan:
                tr = candidate
                break
    if tr is None and len(st) > 0:
        tr = st[0]
    if tr is None:
        return None
    start = UTCDateTime(arrival_time - pre)
    end = UTCDateTime(arrival_time + post)
    # extended window to avoid filter edge effects
    ext_start = UTCDateTime(arrival_time - pre - pad)
    ext_end = UTCDateTime(arrival_time + post + pad)
    try:
        tr_window = tr.copy()
        # ensure floating dtype so trimming + filling works robustly
        tr_window.data = tr_window.data.astype(float)
        # trim to an extended window (pre+post plus pad) and fill gaps with zeros
        tr_window.trim(ext_start, ext_end, pad=True, fill_value=0.0)
        # demean before tapering/filtering so DC offsets do not create filter-edge spikes
        try:
            tr_window.data = tr_window.data - np.nanmean(tr_window.data)
        except Exception:
            pass
        # apply a taper across the padded edges to reduce spectral leakage
        try:
            dt0 = float(getattr(tr_window.stats, 'delta', (post + pre + 2.0 * pad) / max(1, tr_window.stats.npts)))
            npts = tr_window.stats.npts
            pad_samples = max(0, int(round(float(pad) / dt0)))
            # taper length should not exceed pad length
            taper_samples = max(0, min(pad_samples, int(round(float(taper) / dt0))))
            if taper_samples > 0 and pad_samples * 2 + 1 < npts:
                win = np.ones(npts)
                # cosine taper samples
                t = np.linspace(0.0, np.pi / 2.0, taper_samples)
                fade = np.sin(t) ** 2
                # apply left edge taper over taper_samples starting at 0
                win[:taper_samples] = fade
                # apply right edge taper over taper_samples ending at npts
                win[-taper_samples:] = fade[::-1]
                tr_window.data = tr_window.data * win
        except Exception:
            pass

        # optionally filter
        if fmin is not None and fmax is not None and hasattr(tr_window, 'filter'):
            try:
                # Use a 2-pole butterworth bandpass for quick visualization
                tr_window.filter('bandpass', freqmin=float(fmin), freqmax=float(fmax), corners=2, zerophase=True)
            except Exception as e:
                # ignore filter errors and continue
                print('Filter failed or not available for', station, e)
        # optionally resample to reasonable rate for plotting (reduce data size)
        if resample_rate is not None:
            try:
                sr = float(tr_window.stats.sampling_rate)
                if abs(sr - float(resample_rate)) > 1e-3:
                    tr_window.resample(float(resample_rate))
            except Exception as e:
                print('Resample failed for', station, e)
    except Exception as e:
        print('Trim/processing failed for', station, e)
        return None
    # After filtering/resampling on the extended window, crop back to the central (pre/post) window
    try:
        # recompute dt (might have changed after resample)
        dtf = float(getattr(tr_window.stats, 'delta', (post + pre) / max(1, tr_window.stats.npts)))
        pad_samples_final = max(0, int(round(float(pad) / dtf)))
        center_n = max(1, int(round((pre + post) / dtf)))
        start_idx = pad_samples_final
        end_idx = start_idx + center_n
        if end_idx <= tr_window.stats.npts:
            central = tr_window.copy()
            central.data = tr_window.data[start_idx:end_idx].astype(float)
            central.stats.npts = central.data.size
            central.stats.starttime = UTCDateTime(arrival_time - pre)
            tr_window = central
    except Exception:
        pass

    # If the final central window is entirely NaN or zeros, it's not usable — try to detect that and return None
    try:
        data = tr_window.data
        if np.all(np.isnan(data)) or np.all(data == 0):
            # try to find another candidate trace in the stream (different channels / loc ids)
            for candidate in st:
                if candidate is tr:
                    continue
                # prefer Z channels if available
                if hasattr(candidate.stats, 'station') and station in candidate.stats.station:
                    try:
                        cand = candidate.copy()
                        cand.data = cand.data.astype(float)
                        cand.trim(start, end, pad=True, fill_value=np.nan)
                        if not (np.all(np.isnan(cand.data)) or np.all(cand.data == 0)):
                            return cand
                    except Exception:
                        continue
            return None
    except Exception:
        pass

    return tr_window


def plot_event(event, stations, day_folder, output_png, max_stations=20, pre=5.0, post=30.0, channel='HHZ', fmin=None, fmax=None, resample_rate=None, seismicflag=5, normalize=True, taper=0.5, pad=5.0, closest_only=False, plot_all_stations=False, stack_by_index=False, align_to_closest=False, use_surface_vel=False, surface_vel=3.5, trace_spacing=1.5, amp_frac=0.12, stack_amp_frac=0.7, force_spacing=False):
    """Create an event figure and save to output_png."""
    lat, lon = event['lat'], event['lon']
    vslow = event['vslow']
    epoch = event['epoch']

    # auto-default filtering and resample_rate independently based on seismicflag
    # so passing --resample_rate alone does NOT disable the seismicflag bandpass filter.
    if seismicflag == 6:
        default_fmin, default_fmax, default_rs = 1.0, 4.0, 50.0
    elif seismicflag >= 5:
        default_fmin, default_fmax, default_rs = 0.5, 10.0, 50.0
    elif seismicflag == 4:
        default_fmin, default_fmax, default_rs = 0.5, 8.0, 50.0
    else:
        default_fmin, default_fmax, default_rs = 1.0, 20.0, 100.0

    if fmin is None and fmax is None:
        fmin, fmax = default_fmin, default_fmax
    if resample_rate is None:
        resample_rate = default_rs

    # compute distances and arrival times
    info = []
    for sta, (slat, slon) in stations.items():
        dist = distance_km(lat, lon, slat, slon)
        # if vslow unknown (or zero), fall back to using event epoch as arrival time so viewers can still show windows
        if use_surface_vel:
            # surface_vel is in km/s -> arrival = epoch + dist / velocity
            arrival = float(epoch) + dist / float(surface_vel)
            arrival_mode = f'surface_vel({surface_vel} km/s)'
        else:
            if vslow is None or (isinstance(vslow, (int, float)) and vslow <= 0):
                arrival = float(epoch)
                arrival_mode = 'epoch'
            else:
                arrival = float(epoch) + dist * float(vslow)
                arrival_mode = 'vslow'
        info.append((sta, slat, slon, dist, arrival))

    # sort by distance and keep top N
    info_sorted = sorted(info, key=lambda x: x[3])[:max_stations]

    # find the closest station and its arrival (used as the reference time)
    if len(info_sorted) > 0:
        closest = min(info_sorted, key=lambda x: x[3])
        closest_sta, closest_slat, closest_slon, closest_dist, closest_arrival = closest
    else:
        closest_sta = None
        closest_dist = 0.0
        closest_arrival = None

    # Prepare figure with map and waveform panel
    ntr = len(info_sorted)
    fig = plt.figure(figsize=(10, 3 + 0.8 * ntr))
    # list of stations that end up having a plotted trace (for diagnostics)
    plotted_stations = []

    # Map on the left (small)
    ax_map = fig.add_axes([0.02, 0.02, 0.25, 0.96])
    ax_map.set_title('Event map')
    # bounding box
    lats = [r[1] for r in info_sorted] + [lat]
    lons = [r[2] for r in info_sorted] + [lon]
    # Optionally plot all stations (from station inventory) as faint gray points so user sees coverage
    if plot_all_stations and stations:
        try:
            all_lats = [v[0] for v in stations.values() if v[0] is not None and v[1] is not None]
            all_lons = [v[1] for v in stations.values() if v[0] is not None and v[1] is not None]
            if all_lats and all_lons:
                ax_map.scatter(all_lons, all_lats, c='lightgray', s=15, zorder=2)
        except Exception:
            pass
    # only plot stations used for waveform panel in blue
    plot_lats = [r[1] for r in info_sorted if r[1] is not None and r[2] is not None]
    plot_lons = [r[2] for r in info_sorted if r[1] is not None and r[2] is not None]
    if plot_lats and plot_lons:
        ax_map.scatter(plot_lons, plot_lats, c='blue', s=30, zorder=4)
    # plot event loc
    if lat is not None and lon is not None and not (float(lat) == 0.0 and float(lon) == 0.0):
        ax_map.scatter(lon, lat, c='red', s=60, marker='*')
    for sta, slat, slon, dist, arr in info_sorted:
        ax_map.text(slon, slat, sta, fontsize=6)
    ax_map.set_xlabel('Lon'); ax_map.set_ylabel('Lat')

    # Waveform panel to the right
    ax_wave = fig.add_axes([0.32, 0.02, 0.66, 0.96])
    # show whether we're using vslow-derived arrivals or epoch fallback
    # present UTC datetime for the event time
    try:
        utc_time = UTCDateTime(float(epoch)).strftime('%Y-%m-%d %H:%M:%S UTC')
    except Exception:
        utc_time = str(epoch)
    bp_str = f'{fmin}-{fmax} Hz' if (fmin is not None and fmax is not None) else 'raw'
    ax_wave.set_title(f'Event @ {utc_time} ({bp_str}, arrival_mode={arrival_mode}, vslow={vslow}) — {len(info_sorted)} stations')
    # We'll update the title later to include how many traces we actually plotted

    # y spacing: one subplot per trace using offsets
    base_y = 0
    # vertical spacing between stacked traces (in y-units when stack_by_index)
    ystep = float(trace_spacing)
    yticks = []
    ylabels = []
    # compute the maximum relative distance span for axis scaling if needed
    rel_dists = []
    for x in info_sorted:
        rel_dists.append(float(x[3]) - float(closest_dist) if closest_dist is not None else float(x[3]))

    for i, (sta, slat, slon, dist, arrival) in enumerate(info_sorted):
        mfile = find_mseed_for_station(day_folder, sta, channel)
        x = None
        y = None
        if mfile is not None and arrival is not None:
            tr = load_trace_window(mfile, sta, arrival, pre=pre, post=post, fmin=fmin, fmax=fmax, resample_rate=resample_rate, taper=taper, pad=pad)
            if tr is not None:
                # record that this station provided a usable trace
                plotted_stations.append(sta)
                # use library stats to determine sampling delta and samples
                data = tr.data.astype(float)
                npts = tr.stats.npts
                dt = float(getattr(tr.stats, 'delta', (post + pre) / max(1, npts)))
                # times relative to the station arrival
                times = np.arange(npts) * dt - pre
                # Optionally adjust times to be relative to the closest station arrival
                # If align_to_closest is False (default) then each trace uses its own arrival
                # time for the plotting window (i.e., times = [-pre, +post]).
                if align_to_closest and closest_arrival is not None:
                    time_offset = arrival - float(closest_arrival)
                    times = times + time_offset

                # Demean first
                data = data - np.nanmean(data)

                # Robust normalization: use 98th percentile of absolute amplitude to avoid single-sample spikes dominating
                amp98 = float(np.nanpercentile(np.abs(data), 98)) if npts > 0 else 0.0
                eps = 1e-12
                scale = amp98 if amp98 > eps else (np.nanmax(np.abs(data)) if np.nanmax(np.abs(data)) > eps else None)
                if normalize and scale is not None:
                    norm = data / scale
                else:
                    norm = data
                # Determine vertical placement for the trace
                # Determine vertical placement for the trace
                # If force_spacing is set, use index-based spacing regardless of stack_by_index
                use_index_spacing = stack_by_index or force_spacing
                if use_index_spacing:
                    # evenly space traces by index so that each station occupies a separate row
                    y = (i + 1) * ystep
                    # scale amplitude to occupy a fraction of the spacing
                    amp_scale = ystep * float(stack_amp_frac)
                else:
                    # plot using station distance as y coordinate so we can overlay slope lines
                    # for closest_only mode, make y relative to the closest station's distance (so closest -> y=0)
                    if closest_only and closest_dist is not None:
                        y = dist - float(closest_dist)
                    else:
                        y = dist
                    amp_span = max(1e-6, (max([r[3] for r in info_sorted]) - min([r[3] for r in info_sorted])) or 1.0)
                    amp_scale = amp_span * float(amp_frac)
                # In closest_only mode we still plot all stations but with times aligned to the closest arrival
                ax_wave.plot(times, norm * amp_scale + y, color='black', linewidth=0.8)
                # highlight the closest station
                if sta == closest_sta:
                    ax_wave.plot(times, norm * amp_scale + y, color='red', linewidth=1.4)
                else:
                    # draw other stations more lightly to keep emphasis on the closest
                    ax_wave.plot(times, norm * amp_scale + y, color='gray', linewidth=0.8, alpha=0.9)
                # mark predicted arrival at t=0 (vertical line spanning plot)
                ax_wave.axvline(0.0, color='red', linewidth=0.6, alpha=0.7)
                ax_wave.text(post + 0.5, y, f'{sta} ({dist:.1f} km)', fontsize=7, verticalalignment='center')
                # record ytick for plotted trace
                yticks.append(y)
                ylabels.append(sta)
        # if station missing or we failed to obtain a usable window, mark dashed line and label
        if mfile is None or (mfile is not None and tr is None):
            y = base_y + (-i) * ystep
            ax_wave.text(0.0, y, f'{sta} (no data)', fontsize=7, color='gray')
            # only append no-data labels if they weren't plotted
            if sta not in ylabels:
                yticks.append(y)
                ylabels.append(sta)
        # if we plotted a waveform, we already created y
        # (we already appended yticks/ylabels in that case)

    ax_wave.set_xlabel('Seconds relative to predicted arrival')
    # convert yticks to station distances (if closest_only then show distances relative to closest station)
    def _get_label_y(lab):
        d = next((r[3] for r in info_sorted if r[0] == lab), 0.0)
        if closest_only and closest_dist is not None:
            return d - float(closest_dist)
        return d

    if stack_by_index:
        # When stacking by index, use recorded y values for tick placement
        ax_wave.set_yticks(yticks)
    else:
        ax_wave.set_yticks([ _get_label_y(lab) for lab in ylabels ])
    ax_wave.set_yticklabels(ylabels)

    # Determine x-axis limits so that all plotted station arrival windows are visible.
    # For each plotted station the visible window relative to the closest arrival is
    # [arrival - closest_arrival - pre, arrival - closest_arrival + post]. Use the min/max
    # across plotted stations; if the span is enormous, fall back to the default [-pre, post].
    try:
        # If we're not aligning traces to the closest arrival, show the full clipped
        # waveform window anchored at the station's own arrival: [-pre, post]. This
        # displays the entire trimmed window for each trace without shifting.
        if not align_to_closest:
            ax_wave.set_xlim(-float(pre), float(post))
        else:
            if closest_arrival is not None and plotted_stations:
                offsets = []
                for sta in plotted_stations:
                    # find arrival for station
                    rec = next((r for r in info_sorted if r[0] == sta), None)
                    if rec is None:
                        continue
                    _, _, _, _, arrival = rec
                    offsets.append(float(arrival) - float(closest_arrival))
                if offsets:
                    xmin = min(offsets) - float(pre)
                    xmax = max(offsets) + float(post)
                    span = xmax - xmin
                    MAX_SPAN = 3600.0  # 1 hour safety cap
                    if span <= MAX_SPAN:
                        ax_wave.set_xlim(xmin, xmax)
                    else:
                        print(f'Arrival offsets span {span:.1f}s exceeds {MAX_SPAN}s; using default window (-{pre},{post})')
                        ax_wave.set_xlim(-pre, post)
                else:
                    ax_wave.set_xlim(-pre, post)
            else:
                ax_wave.set_xlim(-pre, post)
    except Exception:
            ax_wave.set_xlim(-float(pre), float(post))

    # Ensure y axis starts at the closest station (0) when in closest_only mode
    try:
        if closest_only and rel_dists:
            y_low = 0.0
            y_high = max(rel_dists) * 1.1 if len(rel_dists) > 0 else 1.0
            ax_wave.set_ylim(y_low, y_high)
        else:
            # leave default autoscaling but add a small margin
            cur_ylim = ax_wave.get_ylim()
            margin = (cur_ylim[1] - cur_ylim[0]) * 0.05
            ax_wave.set_ylim(cur_ylim[0] - margin, cur_ylim[1] + margin)
    except Exception:
        pass

    # Overlay sloped arrival lines anchored at the closest station (time=0 at closest station)
    # Add line for event vslow if available
    y_min = min([r[3] for r in info_sorted]) if info_sorted else 0.0
    y_max = max([r[3] for r in info_sorted]) if info_sorted else 0.0
    ys = np.linspace(y_min, y_max, 200)
    # function to plot a slope line for vslow_val (s/km) on a given axis
    def plot_vslow_line_on_axis(ax, ys_local, vslow_val, color='green', label=None, linestyle='--'):
        if vslow_val is None:
            return None
        try:
            v = float(vslow_val)
        except Exception:
            return None
        # When using closest_only mode, ys_local are distances relative to closest station (y=0 at closest),
        # so time shift is t = ys_local * vslow
        if closest_only:
            ts = ys_local * v
        else:
            # for absolute distances ys_local is absolute distances; compute relative times using closest_dist
            ts = (ys_local - float(closest_dist)) * v
        # plot and return the Line2D object
        ln, = ax.plot(ts, ys_local, color=color, linestyle=linestyle, linewidth=0.9, label=label)
        return ln

    # commonly-used phase velocities (km/s) -> convert to slowness s/km
    phases = [('P', 6.0), ('S', 3.5), ('Surf', 3.0)]

    # Draw velocity-fan info on the main waveform axis (ax_wave)
    max_rel = max(rel_dists) if rel_dists else (y_max - y_min if y_max > y_min else 1.0)
    ys_rel = np.linspace(0.0 if closest_only else y_min, max_rel if closest_only else y_max, 300)
    # event vslow: single central line (no fan) — only overlay fans on the waveform
    # if traces are aligned to a common reference (align_to_closest=True). When
    # we do NOT align traces, the waveform x-axis is station-relative (0..post) and
    # global fan lines would not line up with t=0 at each station. In that case,
    # draw a small inset showing the velocity fan in distance-vs-time coordinates
    # instead so the velocity information is still available without shifting traces.
    fan_specs = {
        'P': (5.0, 8.0, 'blue'),
        'S': (3.0, 4.5, 'orange'),
        'Surf': (2.5, 4.0, 'brown')
    }
    if align_to_closest:
        # event vslow: single central line (no fan)
        if vslow is not None and vslow != 0:
            vcenter = float(vslow)
            plot_vslow_line_on_axis(ax_wave, ys_rel if closest_only else ys, vcenter, color='purple', label=f'event vslow {vcenter:.4f}s/km', linestyle='-')
        # phase speed fans (P,S,Surf) — sweep ranges and central representative lines
        for name, vel in phases:
            rng = fan_specs.get(name, (1.0, 10.0, 'gray'))
            vmin, vmax, color = rng
            # single representative velocity line for this phase (the midpoint of recommended range)
            central_v = 1.0 / ((vmin + vmax) / 2.0)
            plot_vslow_line_on_axis(ax_wave, ys_rel if closest_only else ys, central_v, color=color, linestyle='--', label=f'{name} (v~{(vmin+vmax)/2.0:.1f} km/s)')
        else:
            # Create a small inset axis (distance vs time) showing the velocity fan
            try:
                inset = fig.add_axes([0.70, 0.60, 0.25, 0.30])
                inset.set_title('Velocity fan (time vs distance)', fontsize=8)
                # distance range
                dmin = min([r[3] for r in info_sorted]) if info_sorted else 0.0
                dmax = max([r[3] for r in info_sorted]) if info_sorted else 1.0
                ds = np.linspace(dmin, dmax, 200)

                # compute station arrival times relative to event epoch (t_rel = arrival - epoch)
                t_rels = []
                for r in info_sorted:
                    sta, slat, slon, dist, arrival = r
                    t_rel = float(arrival) - float(epoch) if epoch is not None else float(arrival)
                    t_rels.append((sta, dist, t_rel))

                # plot the event central vslow line (if available)
                if vslow is not None and vslow != 0:
                    inset.plot(ds * float(vslow), ds, color='purple', linewidth=1.0, label=f'event vslow {float(vslow):.4f}s/km')

                # draw phase fans (slowness ranges) as shaded/line regions
                for name in fan_specs:
                    vmin, vmax, color = fan_specs[name]
                    # convert speed (km/s) to slowness (s/km)
                    smin = 1.0 / vmax
                    smax = 1.0 / vmin
                    inset.plot(ds * smin, ds, color=color, linestyle='--', linewidth=0.8)
                    inset.plot(ds * smax, ds, color=color, linestyle='--', linewidth=0.8, alpha=0.6)

                # plot station arrival markers and annotate distance
                for sta, dist, t_rel in t_rels:
                    # only plot stations with non-negative relative times
                    if t_rel is None:
                        continue
                    inset.plot(t_rel, dist, marker='o', markersize=3, color='black')
                    inset.text(t_rel, dist, f' {sta} ({dist:.0f}km)', fontsize=6, verticalalignment='center')

                # set axis labels and limits: show from 0 to max arrival+post for context
                tmax = max([t for (_, _, t) in t_rels] + [0.0])
                inset.set_xlabel('Time since epoch (s)')
                inset.set_ylabel('Distance (km)')
                inset.set_xlim(0, max(float(post), tmax + float(post) * 0.1))
                inset.set_ylim(dmin, dmax)
                inset.grid(True, linewidth=0.3)
            except Exception:
                pass
    # annotate the origin/time info on the right-hand subplot
    try:
        origin_label = f'Origin: {closest_sta} @ {UTCDateTime(float(closest_arrival)).strftime("%Y-%m-%d %H:%M:%S UTC") if closest_arrival is not None else "unknown"}'
        ax_wave.text(0.98, 0.98, origin_label, transform=ax_wave.transAxes, horizontalalignment='right', verticalalignment='top', fontsize=8, bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
    except Exception:
        pass
    ax_wave.legend(loc='upper right', fontsize=7)

    # Diagnostics: how many traces plotted
    try:
        plotted_count = len(plotted_stations)
        if plotted_count >= 0:
            print(f'Wrote event plot to {output_png} (plotted {plotted_count} traces): {plotted_stations}')
        else:
            print(f'Wrote event plot to {output_png}')
    except Exception:
        print(f'Wrote event plot to {output_png}')
    # Print resulting x-axis limits for debugging/verification
    try:
        print(f'Event plot xlim: {ax_wave.get_xlim()} (post={post}, pre={pre}, align_to_closest={align_to_closest})')
    except Exception:
        pass
    # Save figure to disk
    try:
        # Ensure output directory exists
        outdir = os.path.dirname(output_png)
        if outdir and not os.path.exists(outdir):
            os.makedirs(outdir, exist_ok=True)
        plt.savefig(output_png, dpi=200, bbox_inches='tight')
    except Exception as e:
        try:
            fig.savefig(output_png, dpi=200, bbox_inches='tight')
        except Exception as e2:
            print('Failed to save figure to', output_png, e, e2)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Event viewer for a day and event')
    parser.add_argument('--project_folder', type=str, required=True)
    parser.add_argument('--day', type=str, required=True)
    parser.add_argument('--seismicflag', type=int, default=5)
    parser.add_argument('--event_epoch', type=int, default=None, help='Unix epoch timestamp of event')
    parser.add_argument('--index', type=int, default=None, help='Index into SourceLocs list (0-based)')
    parser.add_argument('--max_stations', type=int, default=20)
    parser.add_argument('--pre', type=float, default=5.0)
    parser.add_argument('--post', type=float, default=30.0)
    parser.add_argument('--channel', type=str, default='HHZ')
    parser.add_argument('--output_png', type=str, default='event_view.png')
    parser.add_argument('--fmin', type=float, default=None, help='Bandpass low frequency (Hz)')
    parser.add_argument('--fmax', type=float, default=None, help='Bandpass high frequency (Hz)')
    parser.add_argument('--resample_rate', type=float, default=None, help='Optional resample rate (Hz) for plotting to reduce samples')
    parser.add_argument('--taper', type=float, default=0.5, help='Taper length in seconds applied to window edges to reduce spectral leakage')
    parser.add_argument('--pad', type=float, default=5.0, help='Padding length in seconds to add before filtering to avoid edge effects (pad >= taper recommended)')
    parser.add_argument('--closest-only', action='store_true', help='Only plot the closest station trace and show velocity lines in an inset')
    parser.add_argument('--align-to-closest', action='store_true', dest='align_to_closest', help='Shift traces in time so they are aligned to the closest station arrival (default: False; show each station relative to its own arrival)')
    parser.add_argument('--stack-by-index', action='store_true', help='Stack traces by index instead of distance so they are equally spaced vertically')
    parser.add_argument('--use-surface-vel', action='store_true', dest='use_surface_vel', help='If set, compute predicted arrivals using a surface wave velocity (km/s) instead of event vslow')
    parser.add_argument('--surface-vel', type=float, dest='surface_vel', default=3.5, help='Surface wave velocity in km/s used when --use-surface-vel is set (default: 3.5 km/s)')
    parser.add_argument('--trace-spacing', type=float, dest='trace_spacing', default=1.5, help='Vertical spacing between stacked traces when using --stack-by-index (default: 1.5)')
    parser.add_argument('--amp-frac', type=float, dest='amp_frac', default=0.12, help='Fraction of the distance span used to scale waveform amplitude when not stacking by index (default: 0.12)')
    parser.add_argument('--stack-amp-frac', type=float, dest='stack_amp_frac', default=0.7, help='Fraction of trace spacing used to scale waveform amplitude when stacking by index (default: 0.7)')
    parser.add_argument('--normalize', dest='normalize', action='store_true', help='Normalize each window (default)', default=True)
    parser.add_argument('--no-normalize', dest='normalize', action='store_false', help='Do not normalize windows', default=None)
    args = parser.parse_args()

    day_folder = os.path.join(args.project_folder, args.day)
    if not os.path.isdir(day_folder):
        print('Day folder not found:', day_folder)
        return

    events = parse_sourcelocs_for_day(day_folder, args.seismicflag)
    if not events:
        print('No SourceLocs events found for', day_folder)
        return

    # pick event
    event = None
    if args.event_epoch is not None:
        for e in events:
            if e['epoch'] == args.event_epoch:
                event = e
                break
    if event is None and args.index is not None:
        if 0 <= args.index < len(events):
            event = events[args.index]
    if event is None:
        # fallback: pick first that has lat/lon and vslow
        for e in events:
            if e.get('lat') is not None and e.get('vslow') not in (None, 0):
                event = e
                break

    if event is None:
        print('Could not select an event')
        return

    stations = read_inventory_from_day(day_folder)
    if not stations:
        print('No stations found in inventory; reading StationLocs files (lat/lon only)')
        # build station names from mseed filenames in folder
        ms = glob.glob(os.path.join(day_folder, '*HHZ*mseed'))
        for m in ms:
            # get station token e.g. 2E.LOUS..HHZ__20210309__20210309.mseed
            bn = os.path.basename(m)
            toks = bn.split('.')
            if len(toks) >= 2:
                code = toks[1]
                if code not in stations:
                    stations[code] = (None, None)

    # print event time in UTC for clarity
    try:
        et = UTCDateTime(float(event.get('epoch'))) if event.get('epoch') is not None else None
        if et is not None:
            event_time_utc = et.strftime('%Y-%m-%d %H:%M:%S UTC')
        else:
            event_time_utc = 'unknown'
    except Exception:
        event_time_utc = str(event.get('epoch'))
    print('Selected event (UTC):', event_time_utc)
    # also print raw event dict for reference
    print('Selected event (raw):', event)
    # Clarify how predicted arrival times are computed
    if args.use_surface_vel:
        print(f'Arrival time calc: epoch + distance_km / surface_vel (surface_vel={args.surface_vel} km/s)')
    else:
        print('Arrival time calc: epoch + distance_km * vslow (vslow in seconds/km). If vslow missing or <=0, fallback arrival is event epoch.')
    print('Station sample:', list(stations.keys())[:10])

    # If normalize is None allow default True; pass seismicflag for defaults
    if args.normalize is None:
        args.normalize = True
    plot_event(event, stations, day_folder, args.output_png, max_stations=args.max_stations, pre=args.pre, post=args.post, channel=args.channel, fmin=args.fmin, fmax=args.fmax, resample_rate=args.resample_rate, seismicflag=args.seismicflag, normalize=args.normalize, taper=args.taper, pad=args.pad, closest_only=args.closest_only, stack_by_index=args.stack_by_index, align_to_closest=args.align_to_closest, use_surface_vel=args.use_surface_vel, surface_vel=args.surface_vel, trace_spacing=args.trace_spacing, amp_frac=args.amp_frac, stack_amp_frac=args.stack_amp_frac)
    print('Wrote', args.output_png)


if __name__ == '__main__':
    main()
