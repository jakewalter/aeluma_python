#!/usr/bin/env python3
"""
AELUMA Multiprocessing Driver
Parallel processing of multiple date folders using Python multiprocessing

AELUMA_multiprocessing_driver1.py --seismicflag 4 --makeplots --max_workers 1 --skip_confirmation
"""

import os
import sys

# Set environment variables for completely non-interactive operation
os.environ['MPLBACKEND'] = 'Agg'
os.environ['DISPLAY'] = ''  # Disable X11 display
if 'DISPLAY' in os.environ:
    del os.environ['DISPLAY']
# Disable cartopy data downloads
os.environ['CARTOPY_USER_BACKGROUNDS'] = 'false'
os.environ['CARTOPY_CONFIG_DIR'] = '/tmp'
# Additional matplotlib safeguards
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

import glob
import argparse
import multiprocessing as mp
from datetime import datetime, date
import re
import threading
import time
from pathlib import Path

# Ensure the repository root (the folder containing this script) is on sys.path so
# child processes and remote runs (where cwd may differ) can import the local
# `lib` package unambiguously.
try:
    REPO_ROOT = str(Path(__file__).resolve().parent)
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
except Exception:
    # Best-effort; if this fails, imports may still work depending on invocation
    REPO_ROOT = None
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend for multiprocessing
    import matplotlib.pyplot as plt
    # Ensure completely non-interactive mode
    plt.ioff()  # Turn off interactive mode
    HAVE_MATPLOTLIB = True
except Exception:
    HAVE_MATPLOTLIB = False
    plt = None

# Configure cartopy for offline operation before importing
try:
    import cartopy
    cartopy.config['pre_existing_data_dir'] = '/tmp'
    cartopy.config['data_dir'] = '/tmp'
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAVE_CARTOPY = True
except Exception:
    HAVE_CARTOPY = False
    ccrs = None
    cfeature = None
try:
    from matplotlib.lines import Line2D
except Exception:
    Line2D = None

def process_single_date(date_folder_path, project_folder, seismicflag, makeplots=False, overwrite=False, per_job_logs=False, rmin_override=None, cull_debug=False, rtmx_override=None):
    """
    Process a single date folder using the AELUMA driver
    
    Args:
        date_folder_path (str): Path to the YYYYMMDD date folder
        project_folder (str): Base project folder path
        seismicflag (int): Detection type (0: infrasound, 1: seismic, 3: surface wave, 4: surface wave AELUMA_driver1 params, 5: short-distance high-frequency)
        makeplots (bool): Whether to generate network plots
        rmin_override (float): Override minimum station spacing (km)
        rtmx_override (float): Override maximum triad side length (km)
        
    Returns:
        dict: Processing results and status
    """
    
    import signal
    import time
    
    class WorkerTimeoutError(Exception):
        pass
    
    def timeout_handler(signum, frame):
        raise WorkerTimeoutError("Worker process timed out")
    
    try:
        # Set up worker-level timeout (4 hours max per worker)
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(14400)  # 4 hour timeout
        
        start_time = time.time()
        # If requested, redirect stdout/stderr in worker to a per-job logfile inside the date folder
        if per_job_logs:
            try:
                date_basename = os.path.basename(date_folder_path)
                logfile = os.path.join(date_folder_path, f'worker_{date_basename}.log')
                # Open file in append mode so we don't destroy prior logs
                lf = open(logfile, 'a', buffering=1)
                sys.stdout.write(f"[WORKER-LOG] Redirecting stdout/stderr to {logfile}\n")
                sys.stdout.flush()
                sys.stderr = lf
                sys.stdout = lf
            except Exception as e:
                # If we absolutely cannot open logfile, continue with default stdout
                print(f"[WORKER] Could not create per-job logfile {logfile}: {e}", flush=True)
        print(f"[WORKER] Starting process for {os.path.basename(date_folder_path)} (PID: {os.getpid()})", flush=True)
        # Extract date from folder name
        folder_name = os.path.basename(date_folder_path)
        
        # Validate YYYYMMDD format
        if not re.match(r'^\d{8}$', folder_name):
            return {
                'folder': folder_name,
                'status': 'SKIPPED',
                'reason': 'Invalid date format (not YYYYMMDD)',
                'error': None
            }
        
        # Parse the date
        year = int(folder_name[:4])
        month = int(folder_name[4:6])
        day = int(folder_name[6:8])
        
        try:
            process_date = date(year, month, day)
        except ValueError as e:
            return {
                'folder': folder_name,
                'status': 'SKIPPED', 
                'reason': f'Invalid date: {e}',
                'error': str(e)
            }
        
        # Import the AELUMA processing function (simplified version)
        result = run_aeluma_for_date(year, month, day, date_folder_path, project_folder, seismicflag, makeplots, overwrite, rmin_override=rmin_override, cull_debug=cull_debug, rtmx_override=rtmx_override)
        
        # Clear the timeout
        signal.alarm(0)
        
        elapsed_time = time.time() - start_time
        print(f"[WORKER] Completed {folder_name} in {elapsed_time:.1f} seconds", flush=True)
        
        return {
            'folder': folder_name,
            'status': 'SUCCESS',
            'year': year,
            'month': month, 
            'day': day,
            'result': result,
            'error': None,
            'processing_time': elapsed_time
        }
        
    except WorkerTimeoutError:
        signal.alarm(0)  # Clear alarm
        print(f"[TIMEOUT] Worker timed out after 4 hours for folder: {os.path.basename(date_folder_path)} (seismicflag={seismicflag})", flush=True)
        return {
            'folder': os.path.basename(date_folder_path),
            'status': 'ERROR',
            'reason': 'Worker process timed out after 4 hours',
            'error': 'WorkerTimeoutError'
        }
        
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        signal.alarm(0)  # Clear alarm
        # Return full traceback so the caller can log details for debugging
        return {
            'folder': os.path.basename(date_folder_path),
            'status': 'ERROR',
            'reason': 'Processing failed',
            'error': str(e),
            'traceback': tb
        }

def run_aeluma_for_date(year, month, day, data_folder, project_folder, seismicflag, makeplots=False, overwrite=False, rmin_override=None, cull_debug=False, rtmx_override=None):
    """
    Run AELUMA processing for a specific date
    This is a simplified version of the main AELUMA_driver1.py logic
    """
    
    # Import required modules at function level to avoid multiprocessing issues
    import numpy as np
    from obspy import read_inventory, Stream, UTCDateTime, read
    import glob
    import pandas as pd
    import struct
    import os
    
    # Output binary file to the same data folder
    date_str = f'{year:04d}{month:02d}{day:02d}'
    output_dir = data_folder
    fname = os.path.join(output_dir, f'triadsraw_{date_str}_flag{seismicflag}.out')
    # Check if file exists and handle overwrite BEFORE any data loading
    if os.path.exists(fname):
        if not overwrite:
            raise ValueError(f"Output file {os.path.basename(fname)} already exists. Use --overwrite to allow replacing previous analysis.")
        old_size = os.path.getsize(fname)
        print(f"[INFO] Overwriting existing file: {os.path.basename(fname)} (was {old_size} bytes)")
        try:
            # Ensure file is writable
            os.chmod(fname, 0o666)
        except (OSError, PermissionError):
            # If we can't change permissions, try to delete and recreate
            try:
                os.remove(fname)
                print(f"[INFO] Removed existing file before recreating")
            except (OSError, PermissionError) as e:
                raise ValueError(f"Cannot overwrite existing file {fname}: {e}")
    
    # Import specific functions from lib
    from lib.jday import jday
    from lib.jul2cal import jul2cal
    from lib.distmatrix import distmatrix
    from lib.maketriads import maketriads
    
    # Calculate Julian day
    julday = jday(year, month, day)
    
    print(f"[INFO] Processing {year}-{month:02d}-{day:02d} (Julian day {julday})", flush=True)
    
    # Output binary file to the same data folder
    output_dir = data_folder
    
    # Processing parameters based on seismicflag
    if seismicflag == 1:  # Seismic detection
        flo = 1
        fhi = 10  # must be <= fsmin/2
        fsmin = 20  # Minimum sample rate (allows for proper Nyquist)
        fsmax = 200
        fsenv = 5  # envelope sampling rate is dt=1/fsenv
        twin = 120  # time window length for beam-forming (in seconds)
        snrcut = 1.6  # skip station/window if envelope rms < snrcut
        Tcons = 10  # consistency limit, in seconds
    elif seismicflag == 3:  # Surface wave detection
        flo = 0.02
        fhi = 0.08
        fsmin = 1
        fsmax = 2
        fsenv = 1  # 1 sample per second (do not decimate)
        twin = 480  # = 8 minutes (nearly enough samples/window)
        snrcut = 0  # no minimum size for waveforms
        Tcons = 30
    elif seismicflag == 4:  # Surface wave detection (AELUMA_driver1.py parameters)
        flo = 0.02
        fhi = 0.08
        fsmin = 1  # Minimum allowable sample rate
        fsmax = 2  # Maximum allowable sample rate  
        fsenv = 1  # 1 sample per second (do not decimate)
        twin = 480  # 8 minutes (nearly enough samples/window)
        snrcut = 0  # No minimum size for waveforms (could change later)
        Tcons = 30
    elif seismicflag == 5:  # Short-distance high-frequency detection
        flo = 0.08
        fhi = 0.5
        fsmin = 1   # Allow lowest possible sample rate
        fsmax = 200  # Allow highest possible sample rate
        fsenv = 1   # 1 sample per second (do not decimate)
        twin = 480  # 8 minutes (longer window for permissive detection)
        snrcut = 0  # No minimum SNR
        Tcons = 30   # More permissive consistency limit
    elif seismicflag == 6:  # Distant source detection (400-500 km range)
        flo = 1.0
        fhi = 4.0
        fsmin = 10   # Standard seismic sample rates
        fsmax = 200
        fsenv = 5    # 5 samples per second
        twin = 300   # 5 minutes to capture 500 km travel time at 3 km/s
        snrcut = 1.4 # Slightly lower for distant/attenuated signals
        Tcons = 30   # Increased for distant sources
    else:  # Infrasound detection (seismicflag == 0)
        flo = 0.5
        fhi = 4.0
        fsmin = 20
        fsmax = 200
        fsenv = 1  # 1 sample per second
        twin = 1800  # = 30 minutes
        snrcut = 1.6
        Tcons = 120
    
    # Common parameters - adjust rmin based on seismicflag
    tstep = twin / 2
    rtmx = 1000
    if seismicflag == 5 or seismicflag == 6:
        rmin = 5  # Use 5 km minimum to allow triads from closely-spaced stations
    else:
        rmin = 20  # Standard minimum distance
    minang = 15
    maxang = 150
    
    # Apply command-line overrides
    if rmin_override is not None:
        rmin = rmin_override
        print(f"[INFO] Using rmin override: {rmin} km")
    if rtmx_override is not None:
        rtmx = rtmx_override
        print(f"[INFO] Using rtmx override: {rtmx} km")
    # makeplots parameter is passed from command line, don't override it
    
    # STA/LTA parameters for envelope processing (seismic detection)
    if seismicflag == 1:
        tsta = 3      # Short time average window (seconds)
        tlta = 120    # Long time average window (seconds)
    elif seismicflag == 5:
        tsta = 3      # Slightly longer STA for stability
        tlta = 90     # Slightly longer LTA for stability
    elif seismicflag == 6:
        tsta = 5      # STA for distant source detection
        tlta = 150    # LTA for distant source detection
    else:
        tsta = 8      # For infrasound (not used for surface waves)
        tlta = 1200   # For infrasound (not used for surface waves)
    
    # Load station inventory
    xml_files = glob.glob(os.path.join(data_folder, '*.xml'))
    print(f"[DEBUG] Found {len(xml_files)} XML files in {data_folder}")
    
    if not xml_files:
        raise ValueError(f"No XML inventory files found in {data_folder}")
    
    # Load stations
    stations = []
    for xml_file in xml_files:
        print(f"[DEBUG] Processing XML file: {os.path.basename(xml_file)}")
        try:
            inv = read_inventory(xml_file)
            for net in inv:
                for sta in net:
                    stations.append({
                        'code': sta.code,
                        'latitude': sta.latitude,
                        'longitude': sta.longitude,
                        'network': net.code
                    })
        except Exception as e:
            print(f"[WARNING] Failed to read {xml_file}: {e}")
            continue
    
    print(f"[DEBUG] Loaded {len(stations)} stations from XML files")
    
    if len(stations) < 3:
        raise ValueError(f"Insufficient stations found: {len(stations)}")
    
    stas = pd.DataFrame(stations)
    stalons = np.array(stas.longitude)
    stalats = np.array(stas.latitude)
    
    # Station culling (simplified)
    nstat = len(stalats)
    print(f"[INFO] {nstat} stations loaded")
    print(f"[DEBUG] Station coordinate ranges: lat=[{np.min(stalats):.2f}, {np.max(stalats):.2f}], lon=[{np.min(stalons):.2f}, {np.max(stalons):.2f}]")
    
    # Remove stations too close together
    if rmin_override is not None:
        rmin = float(rmin_override)
    distmat, distmin, distmin2, distmin3 = distmatrix(stalats, stalons)
    mindist = np.min((distmin + distmin2) / 2)
    
    while mindist < rmin and nstat > 3:
        ii = np.argmin((distmin + distmin2) / 2)
        if cull_debug:
            # we can print station code if present
            code_removed = stas.iloc[ii]['code'] if 'code' in stas.columns else f'idx{ii}'
            avgd = ((distmin + distmin2) / 2)[ii]
            print(f"[CULL] Removing station {code_removed} (index {ii}) avg pairwise distance {avgd:.3f} km (rmin={rmin})", flush=True)
        ind = np.setdiff1d(np.arange(nstat), ii)
        stas = stas.iloc[ind].reset_index(drop=True)
        stalons = np.array(stas.longitude)
        stalats = np.array(stas.latitude)
        nstat = len(stalats)
        if nstat <= 3:
            break
        distmat, distmin, distmin2, distmin3 = distmatrix(stalats, stalons)
        mindist = np.min((distmin + distmin2) / 2)
    
    print(f"[INFO] {nstat} stations after distance culling")
    
    # Load waveform data
    starting = UTCDateTime(f"{year}-{month:02d}-{day:02d}T00:00:00.0")
    stopping = starting + 86430
    print(f"[DEBUG] Loading waveform data for time window: {starting} to {stopping}")
    
    stream1 = Stream()
    stations_with_data = 0
    mseed_files_found = 0
    
    for code in stas.code:
        try:
            mseed_files = glob.glob(os.path.join(data_folder, f'*{code}*HZ*mseed'))
            mseed_files_found += len(mseed_files)
            
            if mseed_files:
                print(f"[DEBUG] Loading data for station {code}: {len(mseed_files)} files")
                st1 = read(mseed_files[0])
                # Ensure trace data are float arrays to avoid downstream dtype casting issues (e.g., trim pad with 0.0)
                for trc in st1:
                    if not np.issubdtype(trc.data.dtype, np.floating):
                        trc.data = trc.data.astype(np.float64)
                # Don't force resample - preserve original sample rate
                print(f"[DEBUG] Original sample rate for {code}: {st1[0].stats.sampling_rate} Hz")
                st1.trim(starting, stopping, pad=True, fill_value=0.0)
                stream1 += st1[0]
                stations_with_data += 1
            else:
                # Include date in the debug message so logs show which YYYYMMDD folder is missing data
                print(f"[DEBUG] No MSEED files found for station {code} (date: {date_str})")
        except Exception as e:
            import traceback
            print(f"[WARNING] Failed to load data for station {code}: {e}\n" + traceback.format_exc())
            continue
    
    print(f"[DEBUG] Found {mseed_files_found} total MSEED files")
    print(f"[DEBUG] Successfully loaded data for {stations_with_data} stations")
    
    if stations_with_data < 3:
        raise ValueError(f"Insufficient stations with data: {stations_with_data}")
    
    print(f"[INFO] {stations_with_data} stations with data")
    
    # Form triads (simplified)
    # Update station coordinates to match data availability
    available_stations = [tr.stats.station for tr in stream1]
    stas_filtered = stas[stas.code.isin(available_stations)].reset_index(drop=True)
    savelats = np.array(stas_filtered.latitude)
    savelons = np.array(stas_filtered.longitude)
    
    icl = 1
    ics = 2
    ntri, indtri = maketriads(savelons, savelats, icl, minang, maxang, rtmx, ics)
    
    if ntri == 0:
        raise ValueError("No valid triads formed")
    
    print(f"[INFO] {ntri} triads formed")
    
    # Calculate triad centroids
    clon = np.zeros(ntri)
    clat = np.zeros(ntri)
    for jj in range(ntri):
        trilats = savelats[indtri[jj, :]]
        trilons = savelons[indtri[jj, :]]
        clon[jj] = np.mean(trilons)
        clat[jj] = np.mean(trilats)
    
    # ==============================================================================
    # WAVEFORM PROCESSING AND BEAMFORMING ANALYSIS (like AELUMA_driver1.py)
    # ==============================================================================
    
    print(f"[INFO] Starting waveform processing and beamforming analysis...")
    
    # Load and process waveform data for each station
    nstat = len(savelats)
    expected_env_len = int(round(86400 * fsenv))
    datadec = np.zeros((nstat, expected_env_len))  # Full 24-hour buffer at envelope sample rate fsenv
    
    # Build lookup for station coordinates so processed stations stay aligned even if any are skipped
    sta_coord_map = {row['code']: (float(row['latitude']), float(row['longitude'])) for _, row in stas_filtered.iterrows()}
    
    # Process each station's waveform data
    jstat = 0
    processed_stations = []
    proc_lats = []
    proc_lons = []
    
    for i, tr in enumerate(stream1):
        if jstat >= nstat:
            break
            
        try:
            # Get station info
            station_code = tr.stats.station
            srate = tr.stats.sampling_rate
            
            # Basic quality checks (tolerance avoids float modulo precision errors)
            print(f"[DEBUG] Station {station_code}: srate={srate} (type: {type(srate)}), fsmin={fsmin} (type: {type(fsmin)}), seismicflag={seismicflag}")
            if abs((srate / fsenv) - round(srate / fsenv)) > 1e-6:
                print(f"[WARN] Skipping {station_code}: sample rate not compatible with fsenv")
                continue
            if not (srate >= fsmin):
                print(f"[WARN] Skipping {station_code}: sample rate too low (srate={srate}, fsmin={fsmin}, comparison: {srate >= fsmin})")
                continue
                
            # Get time parameters (use function parameters)
            from lib.epoch import epoch
            julday_for_epoch = jday(year, month, day)
            
            t0 = epoch(year, julday_for_epoch, 0, 0, 0)
            tend = epoch(year, julday_for_epoch, 23, 59, 60)
            
            # Process waveform data
            a = tr.data.copy()
            # Ensure waveform data is float to avoid downstream in-place casting issues
            if not np.issubdtype(a.dtype, np.floating):
                a = a.astype(np.float64)
            if len(a) == 0:
                continue
                
            # Remove mean and bandpass filter
            a = a - np.mean(a)
            from lib.mybandpassw import mybandpassw
            outdat = mybandpassw(a.reshape(-1, 1), srate, flo, fhi)
            
            # Handle different output formats from mybandpassw
            if outdat.ndim == 2:
                outdat = outdat[:, 0]  # Take first column if 2D
            elif outdat.ndim == 1:
                pass  # Already 1D, use as is
            else:
                raise ValueError(f"Unexpected outdat shape: {outdat.shape}")
            
            # Compute decimation factors
            ndec = int(np.floor(srate / (2 * fhi)))
            nmult = srate / fsenv
            from lib.mfactor import mfactor
            nfact = mfactor(int(nmult))
            idum = np.where(np.array(nfact) <= ndec)[0]
            if len(idum) > 0:
                ndec = nfact[idum[-1]]
            else:
                ndec = 1
            ndec2 = nmult / ndec
            
            # Decimate waveform (ensure float dtype)
            fdatdec = np.asarray(outdat[::ndec], dtype=np.float64)
            
            # Form envelopes or use raw waveforms based on ifenv
            if seismicflag == 1:  # Seismic - use envelopes
                from scipy.signal import hilbert
                from lib.smooth import smooth
                
                srated = srate / ndec
                dum = np.imag(hilbert(fdatdec))
                hilbdata = np.sqrt(fdatdec * fdatdec + dum * dum)
                
                # STA/LTA processing
                datsta = smooth(hilbdata, int(round(tsta * srated)))
                datlta = smooth(datsta[::int(ndec2)], int(round(tlta * srated / ndec2)))
                datarat = datsta[::int(ndec2)] / (datlta + 1e-10)  # Avoid division by zero
                
                # Debug output for seismic processing
                print(f"[DEBUG] Station {station_code} seismic processing:")
                print(f"[DEBUG]   Sample rate: {srate}, decimated rate: {srated}")
                print(f"[DEBUG]   STA window: {tsta}s, LTA window: {tlta}s")
                print(f"[DEBUG]   Hilbert envelope range: [{np.min(hilbdata):.3f}, {np.max(hilbdata):.3f}]")
                print(f"[DEBUG]   STA/LTA ratio range: [{np.min(datarat):.3f}, {np.max(datarat):.3f}]")
                
            elif seismicflag == 5:  # Short-distance high-frequency - use envelopes with different parameters
                from scipy.signal import hilbert
                from lib.smooth import smooth
                
                srated = srate / ndec
                dum = np.imag(hilbert(fdatdec))
                hilbdata = np.sqrt(fdatdec * fdatdec + dum * dum)
                
                # STA/LTA processing with shorter windows for high-frequency signals
                datsta = smooth(hilbdata, int(round(tsta * srated)))
                datlta = smooth(datsta[::int(ndec2)], int(round(tlta * srated / ndec2)))
                datarat = datsta[::int(ndec2)] / (datlta + 1e-10)  # Avoid division by zero
                
                # Debug output for short-distance processing
                print(f"[DEBUG] Station {station_code} short-distance high-freq processing:")
                print(f"[DEBUG]   Sample rate: {srate}, decimated rate: {srated}")
                print(f"[DEBUG]   STA window: {tsta}s, LTA window: {tlta}s")
                print(f"[DEBUG]   Frequency band: {flo}-{fhi} Hz")
                print(f"[DEBUG]   Hilbert envelope range: [{np.min(hilbdata):.3f}, {np.max(hilbdata):.3f}]")
                
            elif seismicflag == 6:  # Distant source detection - use envelopes like seismic
                from scipy.signal import hilbert
                from lib.smooth import smooth
                
                srated = srate / ndec
                dum = np.imag(hilbert(fdatdec))
                hilbdata = np.sqrt(fdatdec * fdatdec + dum * dum)
                
                # STA/LTA processing for distant sources
                datsta = smooth(hilbdata, int(round(tsta * srated)))
                datlta = smooth(datsta[::int(ndec2)], int(round(tlta * srated / ndec2)))
                datarat = datsta[::int(ndec2)] / (datlta + 1e-10)  # Avoid division by zero
                
                # Debug output for distant source processing
                print(f"[DEBUG] Station {station_code} distant source processing:")
                print(f"[DEBUG]   Sample rate: {srate}, decimated rate: {srated}")
                print(f"[DEBUG]   STA window: {tsta}s, LTA window: {tlta}s")
                print(f"[DEBUG]   Frequency band: {flo}-{fhi} Hz")
                print(f"[DEBUG]   Hilbert envelope range: [{np.min(hilbdata):.3f}, {np.max(hilbdata):.3f}]")
                print(f"[DEBUG]   STA/LTA ratio range: [{np.min(datarat):.3f}, {np.max(datarat):.3f}]")
                
            else:  # Surface waves or infrasound - use waveforms directly
                datarat = fdatdec[::int(ndec2)]
            
            # Ensure data fits in the expected array size
            max_len = min(len(datarat), datadec.shape[1])
            datadec[jstat, :max_len] = datarat[:max_len]
            processed_stations.append(station_code)
            if station_code in sta_coord_map:
                lat_c, lon_c = sta_coord_map[station_code]
            else:
                lat_c, lon_c = float(savelats[i]), float(savelons[i])
            proc_lats.append(lat_c)
            proc_lons.append(lon_c)
            jstat += 1
            
        except Exception as e:
            print(f"[WARN] Failed to process station {tr.stats.station}: {e}")
            continue
    
    print(f"[INFO] Successfully processed {jstat} stations for beamforming")
    
    # Update arrays to match processed stations (keeping coordinates aligned with datadec rows)
    datadec = datadec[:jstat, :]
    savelats = np.array(proc_lats, dtype=np.float64)
    savelons = np.array(proc_lons, dtype=np.float64)
    nstat = jstat
    
    # Debug: Print data ranges before SNR cutoff
    if jstat > 0:
        max_vals = np.max(datadec, axis=1)
        min_vals = np.min(datadec, axis=1)
        print(f"[DEBUG] Data ranges before SNR cutoff:")
        print(f"[DEBUG]   Max values range: [{np.min(max_vals):.3f}, {np.max(max_vals):.3f}]")
        print(f"[DEBUG]   Min values range: [{np.min(min_vals):.3f}, {np.max(min_vals):.3f}]")
        print(f"[DEBUG]   SNR cutoff threshold: {snrcut}")
        
        # For seismic detection, the STA/LTA ratios may be much lower than expected
        # Adjust SNR cutoff for seismic detection
        if seismicflag == 1 or seismicflag == 5 or seismicflag == 6:
            # For STA/LTA ratios, typical detection thresholds are much lower
            stations_above_threshold = np.sum(max_vals > snrcut)
            print(f"[DEBUG]   Stations above SNR threshold {snrcut}: {stations_above_threshold}/{jstat}")
            
            if stations_above_threshold < 3:
                # Lower the SNR cutoff for seismic/short-distance/distant detection
                adjusted_snrcut = np.percentile(max_vals, 70)  # Use 70th percentile
                print(f"[DEBUG]   Adjusting SNR cutoff from {snrcut} to {adjusted_snrcut:.3f} for seismic/distant detection")
                snrcut = max(0.1, adjusted_snrcut)  # Ensure it's not too low
    
    # Apply SNR cutoff
    if snrcut > 0:
        ibig = np.where(np.max(datadec, axis=1) > snrcut)[0]
        print(f"[DEBUG] Stations passing SNR cutoff > {snrcut}: {len(ibig)}/{nstat}")
        
        if len(ibig) < 3:
            print(f"[WARN] Too few stations ({len(ibig)}) pass SNR cutoff. Lowering threshold...")
            # If too few stations pass, use a more lenient cutoff
            sorted_maxes = np.sort(np.max(datadec, axis=1))[::-1]  # Sort descending
            if len(sorted_maxes) >= 3:
                snrcut = sorted_maxes[min(5, len(sorted_maxes)-1)]  # Take 6th highest or last
                print(f"[INFO] Using adjusted SNR cutoff: {snrcut:.3f}")
                ibig = np.where(np.max(datadec, axis=1) > snrcut)[0]
            else:
                print(f"[WARN] Using all available stations due to insufficient data")
                ibig = np.arange(nstat)
        
        datadec = datadec[ibig, :]
        savelats = savelats[ibig]
        savelons = savelons[ibig]
        nstat = len(ibig)
        print(f"[INFO] {nstat} stations pass SNR cutoff > {snrcut:.3f}")
    
    # Remake triads with filtered stations
    if nstat >= 3:
        ntri, indtri = maketriads(savelons, savelats, icl, minang, maxang, rtmx, ics)
        print(f"[INFO] {ntri} triads formed after filtering")
    else:
        raise ValueError(f"Insufficient stations after filtering: {nstat}")

    # Sanitize triads BEFORE beamforming so detection matrices and indtri always have matching rows
    try:
        from lib.sanitize_triads import sanitize_triads
        indtri_orig = indtri.copy()
        indtri_sanitized, sanitize_report = sanitize_triads(indtri, len(savelats), savelats, savelons, min_area_m2=0.0)
        if indtri_sanitized.shape[0] != indtri.shape[0]:
            backup_file = os.path.join(output_dir, f'triadsraw_{date_str}_flag{seismicflag}.orig_indtri.npy')
            np.save(backup_file, indtri_orig)
            print(f"[INFO] Backed up original triad indices to {backup_file}")
            indtri = indtri_sanitized
            ntri = indtri.shape[0]
            print(f"[INFO] Sanitized triads before beamforming: original {sanitize_report['original_count']} -> {sanitize_report['final_count']}")
    except Exception as e:
        print(f"[WARN] sanitize_triads not available or failed: {e}")

    if ntri == 0:
        raise ValueError("No valid triads remain after sanitization")
    
    # ==============================================================================
    # BEAMFORMING ANALYSIS
    # ==============================================================================
    
    print(f"[INFO] Starting beamforming analysis on {ntri} triads...")
    
    # Calculate time windows
    xlen = datadec.shape[1]
    nstep = int(tstep * fsenv)
    nwin = int(twin * fsenv)
    mwin = 1 + int(np.floor((xlen - nwin) / nstep))
    
    if mwin <= 0:
        # Fallback for short data
        mwin = 1
        nwin = min(xlen, int(twin * fsenv))
        nstep = nwin
    
    # Time vector
    tt = np.arange(mwin) * nstep / fsenv + nwin / (2 * fsenv)
    ibeg = np.arange(mwin) * nstep
    iend = np.minimum(ibeg + nwin, xlen)
    
    # Initialize detection matrices
    velsave = -10 + np.zeros((ntri, mwin))
    azsave = 380 + np.zeros((ntri, mwin))
    tritsum = -10 + np.zeros((ntri, mwin))
    asave = np.zeros((ntri, mwin))
    ttbeam = np.zeros((ntri, mwin))
    ampbeam = np.zeros((ntri, mwin))
    xcsave = np.zeros((ntri, mwin))
    rmssave = np.zeros((ntri, mwin))
    
    # Process each triad
    from lib.triad_taup import triad_taup
    
    for jtri in range(ntri):
        try:
            # Progress reporting for long-running beamforming
            if ntri > 10 and jtri % max(1, ntri // 10) == 0:
                progress = (jtri / ntri) * 100
                print(f"[INFO] Beamforming progress: {progress:.1f}% ({jtri}/{ntri} triads)", flush=True)
            
            # Get triad data
            tridat = datadec[indtri[jtri, :], :].T
            trilats = savelats[indtri[jtri, :]]
            trilons = savelons[indtri[jtri, :]]
            sloc = np.column_stack([trilons, trilats])
            
            # Determine ifenv and minimum phase velocity (km/s) based on seismicflag
            ifenv_triad = 1 if seismicflag == 1 or seismicflag == 5 or seismicflag == 6 else 0
            if seismicflag == 0:
                vmin_taup = 0.25
            elif seismicflag in (3, 4, 5):
                vmin_taup = 0.5
            else:
                vmin_taup = 1.0
            
            # Perform beamforming (triad_taup projects lon/lat degrees to local km)
            plvec, azvec, xcor, fitvec, ttvec, ampvec = triad_taup(
                tridat, fsenv, sloc, mwin, ibeg.astype(int), iend.astype(int), snrcut, ifenv_triad,
                vmin=vmin_taup, coords_in_deg=True
            )
            
            # Store results
            velsave[jtri, :] = plvec
            azsave[jtri, :] = azvec
            rmssave[jtri, :] = fitvec
            xcsave[jtri, :] = xcor
            ttbeam[jtri, :] = ttvec
            ampbeam[jtri, :] = ampvec
            
        except Exception as e:
            print(f"[WARN] Beamforming failed for triad {jtri}: {e}", flush=True)
            # Keep default values for this triad
            
    print(f"[INFO] Beamforming analysis complete. Found {mwin} time windows.", flush=True)
    
    # ==============================================================================
    # PREPARE FOR FILE WRITING
    # ==============================================================================
    clon = np.zeros(ntri)
    clat = np.zeros(ntri)
    for jj in range(ntri):
        trilats = savelats[indtri[jj, :]]
        trilons = savelons[indtri[jj, :]]
        clon[jj] = np.mean(trilons)
        clat[jj] = np.mean(trilats)
    
    # Write binary output file
    date_str = f'{year:04d}{month:02d}{day:02d}'
    fname = os.path.join(output_dir, f'triadsraw_{date_str}_flag{seismicflag}.out')
    # Check if file exists and handle overwrite
    if os.path.exists(fname):
        if not overwrite:
            raise ValueError(f"Output file {os.path.basename(fname)} already exists. Use --overwrite to allow replacing previous analysis.")
        old_size = os.path.getsize(fname)
        print(f"[INFO] Overwriting existing file: {os.path.basename(fname)} (was {old_size} bytes)")
        try:
            # Ensure file is writable
            os.chmod(fname, 0o666)
        except (OSError, PermissionError):
            # If we can't change permissions, try to delete and recreate
            try:
                os.remove(fname)
                print(f"[INFO] Removed existing file before recreating")
            except (OSError, PermissionError) as e:
                raise ValueError(f"Cannot overwrite existing file {fname}: {e}")

    # Calculate expected file size with actual detection data
    expected_size = (
        4 +  # nsta (float32)
        len(savelats) * 4 +  # station latitudes
        len(savelons) * 4 +  # station longitudes  
        4 +  # ntri (float32)
        indtri.size * 4 +  # triad indices
        2 * 4 +  # flo, fhi
        4 +  # mwin (float32)
        mwin * 4 +  # time vector
        8 * ntri * mwin * 4  # 8 detection matrices (ntri * mwin * 4 bytes each)
    )
    
    # Binary output format with detailed logging
    try:
        with open(fname, 'wb') as fid:
            nsta = len(savelats)
            
            # Write number of stations
            bytes_written = fid.write(struct.pack('f', nsta))
            print(f"[DEBUG]   Wrote nsta: {nsta} ({bytes_written} bytes)")
            
            # Write station latitudes
            lat_bytes = np.array(savelats, dtype=np.float32).tobytes()
            bytes_written = fid.write(lat_bytes)
            print(f"[DEBUG]   Wrote station lats: {len(savelats)} values ({bytes_written} bytes)")
            
            # Write station longitudes
            lon_bytes = np.array(savelons, dtype=np.float32).tobytes()
            bytes_written = fid.write(lon_bytes)
            print(f"[DEBUG]   Wrote station lons: {len(savelons)} values ({bytes_written} bytes)")
            
            # Write number of triads
            bytes_written = fid.write(struct.pack('f', ntri))
            print(f"[DEBUG]   Wrote ntri: {ntri} ({bytes_written} bytes)")
            
            # Write triad indices using int32 in Fortran order to match MATLAB column-major layout
            tri_bytes = np.asarray(indtri, dtype=np.int32).tobytes(order='F')
            bytes_written = fid.write(tri_bytes)
            print(f"[DEBUG]   Wrote triad indices (int32): {indtri.shape} ({bytes_written} bytes)")
            
            # Write frequency band
            freq_bytes = np.array([flo, fhi], dtype=np.float32).tobytes()
            bytes_written = fid.write(freq_bytes)
            print(f"[DEBUG]   Wrote frequencies: [{flo}, {fhi}] ({bytes_written} bytes)")
            
            # Write number of time windows 
            bytes_written = fid.write(struct.pack('f', mwin))
            print(f"[DEBUG]   Wrote mwin: {mwin} ({bytes_written} bytes)")
            
            # Write time vector
            time_bytes = np.array(tt, dtype=np.float32).tobytes()
            bytes_written = fid.write(time_bytes)
            print(f"[DEBUG]   Wrote time vector: {len(tt)} values ({bytes_written} bytes)")
            
            # Write 8 detection matrices (each ntri x mwin)
            matrix_dict = {
                'velsave': velsave,
                'azsave': azsave, 
                'xcsave': xcsave,
                'rmssave': rmssave,
                'asave': asave,
                'tritsum': tritsum,
                'ttbeam': ttbeam,
                'ampbeam': ampbeam
            };
            
            for matrix_name, matrix_data in matrix_dict.items():
                # Write in Fortran (column-major) order to match MATLAB and read_rawTriads_simple
                matrix_bytes = np.array(matrix_data, dtype=np.float32).tobytes(order='F')
                bytes_written = fid.write(matrix_bytes)
                print(f"[DEBUG]   Wrote {matrix_name}: {matrix_data.shape} ({bytes_written} bytes)")
        
        actual_size = os.path.getsize(fname)
        print(f"[INFO] Successfully wrote binary file: {os.path.basename(fname)}")
        print(f"[INFO]   Actual file size: {actual_size} bytes")
        print(f"[INFO]   Expected vs Actual: {expected_size} vs {actual_size} bytes")
        
        if actual_size != expected_size:
            print(f"[WARNING] File size mismatch! Expected {expected_size}, got {actual_size}")
        
    except (OSError, PermissionError) as e:
        raise ValueError(f"Failed to write output file {fname}: {e}")
    
    # Validate the output file
    print(f"[DEBUG] Starting file validation for {os.path.basename(fname)}")
    try:
        validation = validate_binary_file(fname)
        if validation['status'] != 'SUCCESS':
            print(f"[ERROR] File validation failed: {validation['message']}")
        else:
            print(f"[DEBUG] File validation completed successfully")
    except Exception as ve:
        print(f"[ERROR] File validation threw exception: {ve}")
        validation = {'status': 'ERROR', 'message': f'Validation exception: {ve}'}
    
    # ==============================================================================
    # PLOTTING (if enabled)
    # ==============================================================================
    plot_files = []
    if makeplots:
        try:
            print(f"[INFO] Creating network visualization plots...")
            
            # Ensure matplotlib is in non-interactive mode for this process
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            plt.ioff()  # Ensure interactive mode is off
            
            # Try to use cartopy but fall back to basic matplotlib if it fails
            use_cartopy = True
            try:
                # Configure cartopy for completely offline operation
                import cartopy
                cartopy.config['pre_existing_data_dir'] = '/tmp'
                cartopy.config['data_dir'] = '/tmp'
                import cartopy.crs as ccrs
                import cartopy.feature as cfeature
            except Exception as ce:
                print(f"[WARN] Cartopy failed, using basic matplotlib: {ce}")
                use_cartopy = False
            
            # Determine if this is Antarctic data based on mean latitude
            mean_lat = np.mean(savelats)
            is_antarctic = mean_lat < -60
            is_arctic = mean_lat > 60
            
            print(f'[INFO] Creating map visualization for data at mean latitude {mean_lat:.1f}°')
            
            if use_cartopy:
                # Use cartopy projections
                if is_antarctic:
                    # Use South Polar Stereographic projection for Antarctic data
                    proj = ccrs.SouthPolarStereo()
                    extent = [-180, 180, -90, -60]  # Full Antarctic view
                    projection_name = "Antarctic"
                    print('[INFO] Using South Polar Stereographic projection for Antarctic data')
                elif is_arctic:
                    # Use North Polar Stereographic projection for Arctic data
                    proj = ccrs.NorthPolarStereo()
                    extent = [-180, 180, 60, 90]  # Full Arctic view
                    projection_name = "Arctic"
                    print('[INFO] Using North Polar Stereographic projection for Arctic data')
                else:
                    # Use PlateCarree for mid-latitude data
                    proj = ccrs.PlateCarree()
                    lon_range = np.max(savelons) - np.min(savelons)
                    lat_range = np.max(savelats) - np.min(savelats)
                    extent = [np.min(savelons) - 0.1*lon_range, np.max(savelons) + 0.1*lon_range,
                             np.min(savelats) - 0.1*lat_range, np.max(savelats) + 0.1*lat_range]
                    projection_name = "PlateCarree"
                    print('[INFO] Using PlateCarree projection for mid-latitude data')
                
                # Create the map
                fig = plt.figure(figsize=(12, 10))
                ax = plt.axes(projection=proj)
                
                if is_antarctic:
                    # Zoom to Antarctic region (-180 to 180 lon, -90 to -60 lat)
                    ax.set_extent([-180, 180, -90, -60], crs=ccrs.PlateCarree())
                elif is_arctic:
                    # Zoom to Arctic region (-180 to 180 lon, 60 to 90 lat)
                    ax.set_extent([-180, 180, 60, 90], crs=ccrs.PlateCarree())
                else:
                    ax.set_extent(extent, crs=ccrs.PlateCarree())
                
                # Add basic geographic features (avoid downloads by using minimal features)
                # Skip complex features that might trigger downloads in headless environments
                try:
                    # Only add basic gridlines which don't require data downloads
                    ax.gridlines(draw_labels=False, alpha=0.3, linestyle='--', color='gray')
                    print("[DEBUG] Added basic gridlines")
                except Exception as ge:
                    print(f"[WARN] Could not add gridlines: {ge}")
                    # Continue without gridlines if they fail
                
                # Plot all stations as small black circles
                ax.scatter(savelons, savelats, c='black', s=20, alpha=0.7, 
                          transform=ccrs.PlateCarree(), label=f'Stations (n={len(savelats)})', zorder=3)
                
                # Draw triad connections using great-circle paths
                for jtri in range(ntri):
                    triad_stations = indtri[jtri, :]
                    tri_lons = savelons[triad_stations]
                    tri_lats = savelats[triad_stations]
                    
                    # Draw each edge of the triangle as a great-circle path
                    for j in range(3):
                        start_lon, start_lat = tri_lons[j], tri_lats[j]
                        end_lon, end_lat = tri_lons[(j+1) % 3], tri_lats[(j+1) % 3]
                        
                        # Use cartopy's geodesic plotting for great-circle paths
                        ax.plot([start_lon, end_lon], [start_lat, end_lat], 
                               'blue', alpha=0.4, linewidth=1,
                               transform=ccrs.Geodetic(), zorder=2)
                
                # Plot triad centroids as larger red X markers
                ax.scatter(clon, clat, c='red', s=100, marker='x', linewidth=3,
                          transform=ccrs.PlateCarree(), label=f'Triad Centroids (n={len(clon)})', zorder=4)
                
            else:
                # Fallback to basic matplotlib if cartopy fails
                print('[INFO] Using basic matplotlib plotting (cartopy unavailable)')
                fig = plt.figure(figsize=(12, 10))
                ax = plt.axes()
                
                # Simple lat/lon plot
                ax.scatter(savelons, savelats, c='black', s=20, alpha=0.7, 
                          label=f'Stations (n={len(savelats)})', zorder=3)
                
                # Draw triad connections as straight lines
                for jtri in range(ntri):
                    triad_stations = indtri[jtri, :]
                    tri_lons = savelons[triad_stations]
                    tri_lats = savelats[triad_stations]
                    
                    # Draw each edge of the triangle
                    for j in range(3):
                        start_lon, start_lat = tri_lons[j], tri_lats[j]
                        end_lon, end_lat = tri_lons[(j+1) % 3], tri_lats[(j+1) % 3]
                        ax.plot([start_lon, end_lon], [start_lat, end_lat], 
                               'blue', alpha=0.4, linewidth=1, zorder=2)
                
                # Plot triad centroids
                ax.scatter(clon, clat, c='red', s=100, marker='x', linewidth=3,
                          label=f'Triad Centroids (n={len(clon)})', zorder=4)
                
                ax.set_xlabel('Longitude')
                ax.set_ylabel('Latitude')
                ax.grid(True, alpha=0.3)
                projection_name = "Basic"
            
            # Add title and legend
            title = f'AELUMA Seismic Network and Triad Centroids'
            if use_cartopy:
                if is_antarctic:
                    title += ' (Antarctic Data)'
                elif is_arctic:
                    title += ' (Arctic Data)'
            else:
                title += f' ({projection_name} Plot)'
            
            date_str = f'{year:04d}-{month:02d}-{day:02d}'
            title += f'\\n{date_str}'
            
            plt.title(title, fontsize=14, pad=20, fontweight='bold')
            
            # Create custom legend entries
            if use_cartopy:
                from matplotlib.lines import Line2D
                legend_elements = [
                    Line2D([0], [0], marker='o', color='w', markerfacecolor='black', 
                           markersize=6, label=f'Stations (n={len(savelats)})'),
                    Line2D([0], [0], color='blue', alpha=0.4, linewidth=2, 
                           label=f'Triad Connections'),
                    Line2D([0], [0], marker='x', color='red', linewidth=2, markersize=10,
                           linestyle='None', label=f'Triad Centroids (n={len(clon)})')
                ]
                ax.legend(handles=legend_elements, loc='upper right', framealpha=0.9)
            else:
                ax.legend(loc='upper right', framealpha=0.9)
            
            # Add information text
            info_text = f'Date: {date_str}\\nStations: {len(savelats)}\\nTriads: {len(clon)}'
            if use_cartopy:
                ax.text(0.02, 0.02, info_text, transform=ax.transAxes, 
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                       fontsize=10, verticalalignment='bottom')
            else:
                # For basic matplotlib, use data coordinates
                ax.text(0.02, 0.02, info_text, transform=ax.transAxes,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                       fontsize=10, verticalalignment='bottom')
            
            plt.tight_layout()
            
            # Save the plot to the same directory as the data
            date_str_filename = f'{year:04d}{month:02d}{day:02d}'
            if use_cartopy:
                if is_antarctic:
                    map_filename = f'aeluma_network_map_{date_str_filename}_antarctic_flag{seismicflag}.png'
                elif is_arctic:
                    map_filename = f'aeluma_network_map_{date_str_filename}_arctic_flag{seismicflag}.png'
                else:
                    map_filename = f'aeluma_network_map_{date_str_filename}_flag{seismicflag}.png'
            else:
                map_filename = f'aeluma_network_map_{date_str_filename}_basic_flag{seismicflag}.png'
            
            plot_path = os.path.join(data_folder, map_filename)
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()  # Close to free memory
            
            plot_files.append(plot_path)
            print(f'[INFO] Saved network map to {map_filename}')
            
        except Exception as e:
            print(f"[WARNING] Failed to create plots: {e}")
            # Continue processing even if plotting fails
    
    return {
        'output_file': fname,
        'stations_processed': stations_with_data,
        'triads_formed': ntri,
        'file_size': os.path.getsize(fname),
        'validation': validation,
        'plot_files': plot_files
    }

def validate_binary_file(fname):
    """
    Validate and analyze a binary output file with timeout protection
    
    Args:
        fname (str): Path to the binary file
        
    Returns:
        dict: Analysis results
    """
    import struct
    import numpy as np
    import signal
    import time
    
    class ValidationTimeoutError(Exception):
        pass
    
    def timeout_handler(signum, frame):
        raise ValidationTimeoutError("Binary file validation timed out")
    
    print(f"[VALIDATE] Starting validation of {os.path.basename(fname)}", flush=True)
    
    if not os.path.exists(fname):
        return {'status': 'ERROR', 'message': f'File does not exist: {fname}'}
    
    file_size = os.path.getsize(fname)
    print(f"[VALIDATE] Analyzing file: {os.path.basename(fname)} ({file_size} bytes)", flush=True)
    
    # Set up timeout for file operations (10 minutes max)
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(600)  # 10 minute timeout
    
    try:
        with open(fname, 'rb') as fid:
            print(f"[VALIDATE] Opened file for reading", flush=True)
            
            # Read number of stations
            nsta_bytes = fid.read(4)
            if len(nsta_bytes) != 4:
                return {'status': 'ERROR', 'message': 'Could not read nsta'}
            nsta = struct.unpack('f', nsta_bytes)[0]
            print(f"[VALIDATE]   nsta: {nsta}", flush=True)
            
            # Read station latitudes
            lat_bytes = fid.read(int(nsta) * 4)
            if len(lat_bytes) != int(nsta) * 4:
                return {'status': 'ERROR', 'message': f'Could not read {int(nsta)} latitudes'}
            lats = np.frombuffer(lat_bytes, dtype=np.float32)
            print(f"[VALIDATE]   latitudes: {len(lats)} values, range=[{np.min(lats):.2f}, {np.max(lats):.2f}]", flush=True)
            
            # Read station longitudes
            lon_bytes = fid.read(int(nsta) * 4)
            if len(lon_bytes) != int(nsta) * 4:
                return {'status': 'ERROR', 'message': f'Could not read {int(nsta)} longitudes'}
            lons = np.frombuffer(lon_bytes, dtype=np.float32)
            print(f"[VALIDATE]   longitudes: {len(lons)} values, range=[{np.min(lons):.2f}, {np.max(lons):.2f}]", flush=True)
            
            # Read number of triads
            ntri_bytes = fid.read(4)
            if len(ntri_bytes) != 4:
                return {'status': 'ERROR', 'message': 'Could not read ntri'}
            ntri = struct.unpack('f', ntri_bytes)[0]
            print(f"[VALIDATE]   ntri: {ntri}", flush=True)
            
            # Read triad indices
            tri_size = int(ntri) * 3 * 4  # ntri triads, 3 indices each, 4 bytes per float
            tri_bytes = fid.read(tri_size)
            if len(tri_bytes) != tri_size:
                return {'status': 'ERROR', 'message': f'Could not read {int(ntri)} triad indices'}
            tri_indices = np.frombuffer(tri_bytes, dtype=np.float32).reshape(-1, 3)
            print(f"[VALIDATE]   triad indices: {tri_indices.shape}", flush=True)
            
            # Read frequency band
            freq_bytes = fid.read(8)  # 2 floats
            if len(freq_bytes) != 8:
                return {'status': 'ERROR', 'message': 'Could not read frequency band'}
            freqs = np.frombuffer(freq_bytes, dtype=np.float32)
            print(f"[VALIDATE]   frequency band: [{freqs[0]}, {freqs[1]}]", flush=True)
            
            # Read mwin (number of time windows)
            mwin_bytes = fid.read(4)
            if len(mwin_bytes) != 4:
                return {'status': 'ERROR', 'message': 'Could not read mwin'}
            mwin = struct.unpack('f', mwin_bytes)[0]
            print(f"[VALIDATE]   mwin: {mwin}", flush=True)
            
            # Read time vector (mwin elements)
            time_size = int(mwin) * 4
            if time_size > 0:
                time_bytes = fid.read(time_size)
                if len(time_bytes) != time_size:
                    return {'status': 'ERROR', 'message': f'Could not read {int(mwin)} time values'}
                print(f"[VALIDATE]   time vector: {int(mwin)} values", flush=True)
            else:
                print(f"[VALIDATE]   time vector: empty (mwin=0)", flush=True)
            
            # Read 8 detection matrices (each ntri x mwin)
            matrix_names = ['velsave', 'azsave', 'xcsave', 'rmssave', 'asave', 'tritsum', 'ttbeam', 'ampbeam']
            matrix_size = int(ntri) * int(mwin) * 4  # bytes per matrix
            
            print(f"[VALIDATE] Reading {len(matrix_names)} matrices of size {matrix_size} bytes each", flush=True)
            
            # Use chunked reading for large matrices to prevent hanging
            chunk_size = min(matrix_size, 1024 * 1024)  # 1MB chunks max
            
            for i, matrix_name in enumerate(matrix_names):
                if matrix_size > 0:
                    bytes_read = 0
                    while bytes_read < matrix_size:
                        remaining = matrix_size - bytes_read
                        read_size = min(chunk_size, remaining)
                        
                        matrix_chunk = fid.read(read_size)
                        if len(matrix_chunk) != read_size:
                            return {'status': 'ERROR', 'message': f'Could not read {matrix_name} matrix (chunk at {bytes_read})'}
                        
                        bytes_read += read_size
                        
                        # Progress indication for large matrices
                        if matrix_size > 1024 * 1024:  # Only for matrices > 1MB
                            progress = (bytes_read / matrix_size) * 100
                            if bytes_read % (chunk_size * 10) == 0:  # Update every 10 chunks
                                print(f"[VALIDATE]     {matrix_name}: {progress:.1f}% complete", flush=True)
                    
                    print(f"[VALIDATE]   {matrix_name}: {int(ntri)}x{int(mwin)} matrix ({i+1}/{len(matrix_names)})", flush=True)
                else:
                    print(f"[VALIDATE]   {matrix_name}: empty matrix ({i+1}/{len(matrix_names)})", flush=True)
            
            # Check if there's any remaining data
            remaining = fid.read()
            if remaining:
                print(f"[VALIDATE]   WARNING: {len(remaining)} extra bytes at end of file", flush=True)
            
            expected_size = (4 + int(nsta)*8 + 4 + int(ntri)*12 + 8 + 
                           4 + int(mwin)*4 + 8*int(ntri)*int(mwin)*4)
            print(f"[VALIDATE]   Expected size: {expected_size} bytes", flush=True)
            print(f"[VALIDATE]   Actual size: {file_size} bytes", flush=True)
            
            print(f"[VALIDATE] Validation completed successfully", flush=True)
            
            # Clear timeout
            signal.alarm(0)
            
            return {
                'status': 'SUCCESS',
                'file_size': file_size,
                'expected_size': expected_size,
                'nsta': int(nsta),
                'ntri': int(ntri),
                'mwin': int(mwin),
                'lat_range': [float(np.min(lats)), float(np.max(lats))],
                'lon_range': [float(np.min(lons)), float(np.max(lons))],
                'freq_band': [float(freqs[0]), float(freqs[1])]
            }
            
    except ValidationTimeoutError:
        signal.alarm(0)
        print(f"[VALIDATE] Validation timed out after 10 minutes", flush=True)
        return {'status': 'ERROR', 'message': 'File validation timed out'}
        
    except Exception as e:
        signal.alarm(0)
        print(f"[VALIDATE] Exception during validation: {e}", flush=True)
        return {'status': 'ERROR', 'message': f'Failed to read file: {e}'}

def find_date_folders(project_folder):
    """
    Find all YYYYMMDD format folders in the project directory
    
    Args:
        project_folder (str): Base project folder path
        
    Returns:
        list: List of date folder paths
    """
    
    date_folders = []

    # Robust discovery: search recursively for YYYYMMDD folders.
    # Some users keep date folders nested; look up to `max_depth` levels below
    # the provided project_folder (default 3). We'll print diagnostics so
    # callers can see why a folder was accepted or skipped.
    max_depth = 3
    project_norm = os.path.normpath(project_folder)

    for root, dirs, files in os.walk(project_folder):
        # Determine relative depth from project_folder
        rel = os.path.relpath(root, project_norm)
        if rel == '.':
            depth = 0
        else:
            depth = rel.count(os.sep) + 1

        if depth > max_depth:
            # Skip deeper folders to avoid scanning entire filesystems
            continue

        base = os.path.basename(root)
        if re.match(r'^\d{8}$', base):
            xml_files = glob.glob(os.path.join(root, '*.xml'))
            mseed_files = glob.glob(os.path.join(root, '*.mseed'))
            if xml_files and mseed_files:
                print(f"[DEBUG] Date folder accepted: {root} (xml={len(xml_files)}, mseed={len(mseed_files)})", flush=True)
                date_folders.append(root)
            else:
                print(f"[DEBUG] Date folder skipped (missing files): {root} (xml={len(xml_files)}, mseed={len(mseed_files)})", flush=True)

    # Sort deterministically and return
    return sorted(date_folders)

def main():
    """
    Main multiprocessing function
    """
    
    # Add command line argument parsing
    parser = argparse.ArgumentParser(description='AELUMA Multiprocessing Driver 1 - Detection Generation')
    parser.add_argument('--seismicflag', type=int, default=1, choices=[0, 1, 3, 4, 5, 6],
                       help='Detection type flag: 0=infrasound, 1=seismic, 3=surface wave, 4=surface wave (AELUMA_driver1 params), 5=short-distance high-frequency, 6=distant source (400-500km)')
    parser.add_argument('--project_folder', type=str, default='/Users/jwalter/python',
                       help='Project folder containing date directories')
    parser.add_argument('--max_workers', type=int, default=None,
                       help='Maximum number of worker processes (default: CPU count - 1)')
    parser.add_argument('--skip_deps_check', action='store_true',
                       help='Skip the pre-flight dependency import check')
    parser.add_argument('--maxtasksperchild', type=int, default=None,
                       help='(Optional) number of tasks a worker can run before being replaced (helps recover from C-extension issues)')
    parser.add_argument('--per_job_logs', action='store_true',
                       help='If set, each worker will write its stdout/stderr into a per-date logfile inside the date folder')
    parser.add_argument('--skip_confirmation', action='store_true',
                       help='Skip confirmation prompt and start processing immediately')
    parser.add_argument('--makeplots', action='store_true',
                       help='Generate network visualization plots and save to YYYYMMDD folders')
    parser.add_argument('--overwrite', action='store_true',
                        help='Allow overwriting existing output files (default: False)')
    parser.add_argument('--rmin', type=float, default=None,
                       help='Override station culling minimum pairwise distance in km (default depends on seismicflag)')
    parser.add_argument('--rtmx', type=float, default=None,
                       help='Override maximum triad side length in km (default: 1000 km)')
    parser.add_argument('--cull-debug', action='store_true',
                       help='Verbose logging during station culling (print removed stations and distances)')
    args = parser.parse_args()

    # Configuration
    project_folder = args.project_folder
    seismicflag = args.seismicflag
    makeplots = args.makeplots
    overwrite = args.overwrite
    rmin_override = args.rmin
    rtmx_override = args.rtmx
    cull_debug = args.cull_debug

    # Optional pre-flight dependency check (helps detect broken environments before launching many workers)
    if not args.skip_deps_check:
        missing = []
        deps = [
            ('numpy', 'np'),
            ('scipy', 'scipy'),
            ('obspy', 'obspy'),
            ('pandas', 'pd'),
            ('matplotlib', 'matplotlib'),
            ('cartopy', 'cartopy')
        ]
        print('[CHECK] Verifying required Python packages are importable...', flush=True)
        for pkg, alias in deps:
            try:
                __import__(pkg)
                print(f'[CHECK] {pkg} OK', flush=True)
            except Exception as e:
                print(f'[CHECK] {pkg} MISSING or failed to import: {e}', flush=True)
                missing.append(pkg)

        if missing:
            print('\n[ERROR] Missing or broken dependencies detected:', flush=True)
            for m in missing:
                print(f'  - {m}', flush=True)
            print('\nPlease install the required packages (see requirements.txt) or use a working Python environment before running the driver.', flush=True)
            print('Exiting early to avoid starting many workers.', flush=True)
            return

    if args.max_workers is None:
        max_workers = max(1, mp.cpu_count() - 1)
    else:
        max_workers = args.max_workers
    maxtasksperchild = args.maxtasksperchild
    per_job_logs = args.per_job_logs

    date_folders = find_date_folders(project_folder)
    all_folders = list(date_folders)  # Save for summary

    # Set up multiprocessing
    start_time = datetime.now()
    print(f"\nStarting parallel processing at {start_time}")
    print("-" * 60)

    # Pre-check for existing output files and skip if not overwriting
    jobs = []
    results = []
    skipped_folders = []
    for folder in date_folders:
        folder_name = os.path.basename(folder)
        output_file = os.path.join(folder, f"triadsraw_{folder_name}_flag{seismicflag}.out")
        if os.path.exists(output_file) and not overwrite:
            print(f"⚠ {folder_name}: SKIPPED - Output file already exists (use --overwrite to force)", flush=True)
            results.append({
                'folder': folder_name,
                'status': 'SKIPPED',
                'reason': 'Output file already exists',
                'error': None
            })
            skipped_folders.append(folder_name)
        else:
            jobs.append((folder, output_file))

    if not jobs:
        print("All folders skipped due to existing output files. Nothing to process.")
        print("-" * 50)
        print(f"Processing completed at {datetime.now()}")
        print(f"Total duration: {datetime.now() - start_time}")
        print(f"\nSUMMARY:")
        print(f"  Total folders: {len(all_folders)}")
        print(f"  Successful: 0")
        print(f"  Errors: 0")
        print(f"  Skipped: {len(skipped_folders)}")
        print(f"  Success rate: 0.0%")
        if skipped_folders:
            print(f"\nSKIPPED FOLDERS:")
            for f in skipped_folders:
                print(f"  {f}")
        return

    check_interval = 300  # seconds (5 minutes)
    jobs_mp = []
    def monitor_jobs():
        while True:
            running = [(folder, job) for folder, job in jobs_mp if not job.ready()]
            if running:
                print(f"[MONITOR] {len(running)} jobs still running: {[os.path.basename(f) for f, _ in running]}", flush=True)
            else:
                print(f"[MONITOR] All jobs completed.", flush=True)
                break
            time.sleep(check_interval)

    pool = None
    remaining_jobs = list(jobs)
    completed_jobs = 0
    timeout_seconds = 14400  # 4 hour timeout per job
    while remaining_jobs:
        jobs_mp = []
        try:
            # Use maxtasksperchild if provided to limit lifetime of worker processes.
            # This mitigates intermittent failures coming from C-extensions or large-memory leaks.
            if maxtasksperchild and isinstance(maxtasksperchild, int) and maxtasksperchild > 0:
                pool = mp.Pool(processes=max_workers, maxtasksperchild=maxtasksperchild)
            else:
                pool = mp.Pool(processes=max_workers)
            print(f"[MAIN] Created worker pool with {max_workers} processes for {len(remaining_jobs)} jobs")

            # Submit all jobs in this batch
            for folder, _ in remaining_jobs:
                job = pool.apply_async(process_single_date, args=(folder, project_folder, seismicflag, makeplots, overwrite, per_job_logs, rmin_override, cull_debug, rtmx_override))
                jobs_mp.append((folder, job))

            print(f"[MAIN] Submitted {len(jobs_mp)} jobs to worker pool")

            # Start monitor thread
            monitor_thread = threading.Thread(target=monitor_jobs, daemon=True)
            monitor_thread.start()

            # Collect results with timeout handling (poll all jobs in parallel)
            # Use a polling approach: check all jobs periodically and collect completed ones
            # This allows true parallel execution rather than blocking on job.get() sequentially
            next_remaining_jobs = []
            pending_jobs = list(jobs_mp)  # Copy of all submitted jobs
            poll_interval = 2.0  # seconds between polls
            
            while pending_jobs:
                # Check which jobs are ready
                completed_this_round = []
                for folder, job in pending_jobs:
                    if job.ready():
                        completed_this_round.append((folder, job))
                
                # Collect completed results
                for folder, job in completed_this_round:
                    folder_name = os.path.basename(folder)
                    try:
                        result = job.get(timeout=1)  # Should return immediately since job.ready() == True
                        results.append(result)
                        completed_jobs += 1
                        status = result['status']
                        processing_time = result.get('processing_time', 'unknown')
                        if status == 'SUCCESS':
                            print(f"✓ {folder_name}: SUCCESS in {processing_time}s ({completed_jobs}/{len(jobs_mp)})", flush=True)
                        elif status == 'SKIPPED':
                            print(f"⚠ {folder_name}: SKIPPED - {result['reason']} ({completed_jobs}/{len(jobs_mp)})", flush=True)
                        else:
                            print(f"✗ {folder_name}: ERROR - {result['reason']} ({completed_jobs}/{len(jobs_mp)})", flush=True)
                    except mp.TimeoutError:
                        # This shouldn't happen since job.ready() was True, but handle defensively
                        print(f"⏰ {folder_name}: Unexpected timeout on ready job", flush=True)
                        results.append({
                            'folder': folder_name,
                            'status': 'ERROR',
                            'reason': 'Unexpected timeout on ready job',
                            'error': 'TimeoutError'
                        })
                    except Exception as e:
                        import traceback
                        tb = traceback.format_exc()
                        print(f"✗ {folder_name}: UNEXPECTED ERROR - {str(e)}\n{tb}", flush=True)
                        results.append({
                            'folder': folder_name,
                            'status': 'ERROR',
                            'reason': 'Unexpected error',
                            'error': str(e),
                            'traceback': tb
                        })
                    
                    # Remove from pending
                    pending_jobs.remove((folder, job))
                
                # If there are still pending jobs, sleep before next poll
                if pending_jobs:
                    time.sleep(poll_interval)
                
                sys.stdout.flush()
            
            # All jobs completed successfully in this batch
            next_remaining_jobs = []

            monitor_thread.join(timeout=5)

        finally:
            if pool is not None:
                print(f"[MAIN] Closing worker pool...", flush=True)
                pool.terminate()
                pool.join()
                print(f"[MAIN] Worker pool closed", flush=True)
        remaining_jobs = next_remaining_jobs

    # Summary
    end_time = datetime.now()
    duration = end_time - start_time

    print("-" * 50)
    print(f"Processing completed at {end_time}")
    print(f"Total duration: {duration}")

    success_count = sum(1 for r in results if r['status'] == 'SUCCESS')
    error_count = sum(1 for r in results if r['status'] == 'ERROR')
    skip_count = sum(1 for r in results if r['status'] == 'SKIPPED')

    print(f"\nSUMMARY:")
    print(f"  Total folders: {len(all_folders)}")
    print(f"  Successful: {success_count}")
    print(f"  Errors: {error_count}")
    print(f"  Skipped: {skip_count}")
    print(f"  Success rate: {success_count/len(all_folders)*100:.1f}%")

    if skip_count > 0:
        print(f"\nSKIPPED FOLDERS:")
        for result in results:
            if result['status'] == 'SKIPPED':
                print(f"  {result['folder']}")

    if error_count > 0:
        print(f"\nERRORS:")
        for result in results:
            if result['status'] == 'ERROR':
                print(f"  {result['folder']}: {result['error']}")
        monitor_thread.join(timeout=5)
    # Summary
    end_time = datetime.now()
    duration = end_time - start_time

    print("-" * 50)
    print(f"Processing completed at {end_time}")
    print(f"Total duration: {duration}")

    success_count = sum(1 for r in results if r['status'] == 'SUCCESS')
    error_count = sum(1 for r in results if r['status'] == 'ERROR')
    skip_count = sum(1 for r in results if r['status'] == 'SKIPPED')

    print(f"\nSUMMARY:")
    print(f"  Total folders: {len(all_folders)}")
    print(f"  Successful: {success_count}")
    print(f"  Errors: {error_count}")
    print(f"  Skipped: {skip_count}")
    print(f"  Success rate: {success_count/len(all_folders)*100:.1f}%")

    if skip_count > 0:
        print(f"\nSKIPPED FOLDERS:")
        for result in results:
            if result['status'] == 'SKIPPED':
                print(f"  {result['folder']}")

    if error_count > 0:
        print(f"\nERRORS:")
        for result in results:
            if result['status'] == 'ERROR':
                print(f"  {result['folder']}: {result['error']}")

if __name__ == "__main__":
    main()


#0:26:52.506878 5 workers
#0:08:55.576518 20 workers