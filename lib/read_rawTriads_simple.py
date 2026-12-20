import numpy as np
import struct
from .Csetminmax import Csetminmax

def read_rawTriads(fid, xccut, fcut, Tconscut, vphmin, vphmax, Afit, hr1, hr2):
    """
    Reads in and culls triad detections from a binary file written by AELUMA_driver1.py.
    
    This version matches the format written by AELUMA_driver1.py (simplified format).
    """
    
    # Set a few defaults (match MATLAB script)
    veldefault = -1.0
    azdefault = 380.0
    xcdefault = 0.0
    taudefault = 1.0
    ttbeamdef = -60.0 # Used to mark invalid/filtered detections
    abeamdef = 0.0
    
    try:
        # Read file sequentially (mixed data types) rather than all as float32 to support int32 triad indices
        def _read_floats(fid_obj, count):
            if count == 0:
                return np.array([], dtype=np.float32)
            data = fid_obj.read(int(count) * 4)
            if len(data) != int(count) * 4:
                raise IOError(f"Unexpected EOF while reading {count} float32 values")
            return np.frombuffer(data, dtype=np.float32)
        
        def _read_ints(fid_obj, count):
            if count == 0:
                return np.array([], dtype=np.int32)
            data = fid_obj.read(int(count) * 4)
            if len(data) != int(count) * 4:
                raise IOError(f"Unexpected EOF while reading {count} int32 values")
            return np.frombuffer(data, dtype=np.int32)
        
        # Read header fields in order according to writer
        nsta_bytes = fid.read(4)
        if len(nsta_bytes) != 4:
            print("[WARN] read_rawTriads: Input file appears truncated at nsta")
            return None, None, None, None, 0
        nsta = int(struct.unpack('f', nsta_bytes)[0])
        print(f"[DEBUG] Number of stations: {nsta}")
        
        stalats = _read_floats(fid, nsta)
        stalons = _read_floats(fid, nsta)
        
        # Number of triads (stored as float32 in file by writer)
        ntri_bytes = fid.read(4)
        if len(ntri_bytes) != 4:
            print("[WARN] read_rawTriads: Input file appears truncated at ntri")
            return None, None, None, None, 0
        ntri = int(struct.unpack('f', ntri_bytes)[0])
        print(f"[DEBUG] Number of triads: {ntri}")
        
        # Triad indices may be written as int32 or float32; try float32 first (matching writer),
        # then int32, and include byte-swapped fallbacks for cross-platform compatibility.
        if ntri > 0:
            indtri_candidate = None
            start_pos = fid.tell()

            # Helper to validate candidate indices - more permissive to handle legacy files
            def _validate_indices(arr):
                if arr is None or arr.size == 0:
                    return False
                if arr.size != ntri * 3:
                    return False
                try:
                    arr_int = np.array(arr, dtype=int)
                except Exception:
                    return False
                # Check if indices are in valid range (1-based or 0-based)
                if np.min(arr_int) >= 1 and np.max(arr_int) <= nsta:
                    return True
                if np.min(arr_int) >= 0 and np.max(arr_int) < nsta:
                    return True
                # PERMISSIVE MODE: Accept even if some indices are invalid
                # This preserves legacy files where float32→int conversion may produce outliers
                # We'll filter bad detections later rather than losing entire triads
                valid_count = np.sum((arr_int >= 0) & (arr_int < nsta))
                if valid_count >= ntri * 2:  # At least 2/3 of indices are valid
                    print(f"[WARN] Accepting triad indices with {ntri * 3 - valid_count} invalid values (legacy mode)")
                    return True
                # Also check 1-based
                valid_count_1based = np.sum((arr_int >= 1) & (arr_int <= nsta))
                if valid_count_1based >= ntri * 2:
                    print(f"[WARN] Accepting triad indices with {ntri * 3 - valid_count_1based} invalid values (legacy 1-based mode)")
                    return True
                return False

            # Try reading as int32 first (preferred for modern writers)
            try:
                fid.seek(start_pos, 0)
                indtri_try = _read_ints(fid, ntri * 3)
                if indtri_try.size == ntri * 3 and _validate_indices(indtri_try):
                    indtri_candidate = indtri_try
            except Exception:
                indtri_candidate = None

            # If int32 parse didn't validate, try reading as float32 (legacy writers)
            if indtri_candidate is None:
                try:
                    fid.seek(start_pos, 0)
                    raw_float = _read_floats(fid, ntri * 3)
                    if raw_float.size == ntri * 3:
                        indtri_try = raw_float.astype(int)
                        if _validate_indices(indtri_try):
                            indtri_candidate = indtri_try
                except Exception:
                    indtri_candidate = None

            # If still not valid, attempt byte-swapped variants (common endianness issues)
            if indtri_candidate is None:
                try:
                    fid.seek(start_pos, 0)
                    raw_float = _read_floats(fid, ntri * 3)
                    raw_float_bs = raw_float.byteswap()
                    indtri_try = raw_float_bs.astype(int)
                    if _validate_indices(indtri_try):
                        indtri_candidate = indtri_try
                except Exception:
                    indtri_candidate = None

            if indtri_candidate is None:
                try:
                    fid.seek(start_pos, 0)
                    indtri_try = _read_ints(fid, ntri * 3)
                    indtri_try_bs = indtri_try.byteswap()
                    if _validate_indices(indtri_try_bs):
                        indtri_candidate = indtri_try_bs
                except Exception:
                    indtri_candidate = None

            if indtri_candidate is None:
                raise ValueError(f"Unexpected triad block data - failed to parse indices properly (ntri={ntri})")

            # reshape into ntri x 3 (MATLAB-style Fortran ordering)
            indtri = np.array(indtri_candidate, dtype=int).reshape((ntri, 3), order='F')
        else:
            indtri = np.empty((0, 3), dtype=int)
        # Detect 1-based indices (MATLAB) and convert to 0-based if needed
        if indtri.size > 0:
            raw_min = np.min(indtri)
            raw_max = np.max(indtri)
            if raw_min >= 1 and raw_max <= nsta:
                print("[DEBUG] Detected 1-based triad indices in file; converting to 0-based")
                indtri = indtri - 1

            # Ensure int dtype and check for quality issues (but don't remove for legacy compatibility)
            indtri = np.array(indtri, dtype=int)
            
            # Check for duplicate rows but don't remove them (legacy mode)
            sorted_rows = np.sort(indtri, axis=1)
            uniq_rows, uniq_idx = np.unique(sorted_rows, axis=0, return_index=True)
            if uniq_idx.size != indtri.shape[0]:
                dup_count = indtri.shape[0] - uniq_idx.size
                print(f"[WARN] read_rawTriads: found {dup_count} duplicate triad rows (keeping for legacy compatibility)")
            
            # Check for degenerate triangles but don't remove them (legacy mode)
            if indtri.size > 0:
                mask_degenerate = np.array([len(set(row)) < 3 for row in indtri.tolist()])
                if np.sum(mask_degenerate) > 0:
                    degen_count = np.sum(mask_degenerate)
                    print(f"[WARN] read_rawTriads: found {degen_count} triads with duplicated vertex indices (keeping for legacy compatibility)")
                    # Show which triads are degenerate for debugging
                    degen_ids = np.where(mask_degenerate)[0]
                    if len(degen_ids) <= 10:
                        for tid in degen_ids:
                            print(f"[WARN]   Triad {tid}: {indtri[tid]}")
            
            # Keep original ntri count - don't modify triads for legacy file compatibility
        
        # Frequency band
        fband = _read_floats(fid, 2)
        print(f"[DEBUG] Frequency band: {fband}")
        
        # Number of time windows (float32)
        mwin_bytes = fid.read(4)
        if len(mwin_bytes) != 4:
            print("[WARN] read_rawTriads: Input file appears truncated at mwin")
            return None, None, None, None, 0
        mwin = int(struct.unpack('f', mwin_bytes)[0])
        print(f"[DEBUG] Number of windows: {mwin}")
        
        # Time vector
        tt = _read_floats(fid, mwin)
        
        # Read the 8 data matrices (each ntri x mwin) as float32
        matrix_size = int(ntri) * int(mwin)
        def _read_matrix(fid_obj, nrows, ncols):
            size = int(nrows) * int(ncols)
            if size == 0:
                return np.empty((nrows, ncols), dtype=np.float32)
            data = _read_floats(fid_obj, size)
            return data.reshape((nrows, ncols), order='F')
        
        velsave = _read_matrix(fid, ntri, mwin)
        azsave = _read_matrix(fid, ntri, mwin)
        xcsave = _read_matrix(fid, ntri, mwin)
        rmssave = _read_matrix(fid, ntri, mwin)
        asave = _read_matrix(fid, ntri, mwin)
        tritsum = _read_matrix(fid, ntri, mwin)
        ttbeam = _read_matrix(fid, ntri, mwin)
        ampbeam = _read_matrix(fid, ntri, mwin)
        
        # Compute remaining bytes in file, if possible
        try:
            current_pos = fid.tell()
            fid.seek(0, 2)
            file_size = fid.tell()
            fid.seek(current_pos, 0)
            remaining_bytes = file_size - current_pos
            print(f"[DEBUG] Read all matrices successfully. Remaining bytes: {remaining_bytes}")
        except Exception:
            print(f"[DEBUG] Read all matrices successfully.")
        
        # Check for empty data early
        if ntri == 0 or mwin == 0:
            print(f"[WARN] Empty data: ntri={ntri}, mwin={mwin}")
            return np.empty((11, 0)), stalats, stalons, indtri, ntri
        
        # Apply filters and quality cuts
        print(f"\t {ntri} triads, {nsta} stations for this day")
        print(f"\t {mwin} windows of length {np.mean(np.diff(tt)):.2f} s")
        
        # Apply quality cuts similar to original code
        # Convert time from seconds to hours for comparison
        tt_hours = tt / 3600.0
        
        print(f"[DEBUG] Quality cut parameters:")
        print(f"  xccut: {xccut}, vphmin: {vphmin}, vphmax: {vphmax}")
        print(f"  azdefault: {azdefault}, veldefault: {veldefault}, Tconscut: {Tconscut}")
        print(f"  hr1: {hr1}, hr2: {hr2}")
        
        # Debug data ranges before filtering - handle empty arrays
        print(f"[DEBUG] Data ranges before filtering:")
        
        if xcsave.size > 0:
            print(f"  xcsave: min={np.min(xcsave):.3f}, max={np.max(xcsave):.3f}, mean={np.mean(xcsave):.3f}")
        else:
            print(f"  xcsave: EMPTY ARRAY (size=0)")
            
        if velsave.size > 0:
            print(f"  velsave: min={np.min(velsave):.1f}, max={np.max(velsave):.1f}, mean={np.mean(velsave):.1f}")
        else:
            print(f"  velsave: EMPTY ARRAY (size=0)")
            
        if azsave.size > 0:
            print(f"  azsave: min={np.min(azsave):.1f}, max={np.max(azsave):.1f}, mean={np.mean(azsave):.1f}")
        else:
            print(f"  azsave: EMPTY ARRAY (size=0)")
            
        if rmssave.size > 0:
            print(f"  rmssave: min={np.min(rmssave):.3f}, max={np.max(rmssave):.3f}, mean={np.mean(rmssave):.3f}")
        else:
            print(f"  rmssave: EMPTY ARRAY (size=0)")
            
        if tt_hours.size > 0:
            print(f"  tt_hours: min={np.min(tt_hours):.2f}, max={np.max(tt_hours):.2f}")
        else:
            print(f"  tt_hours: EMPTY ARRAY (size=0)")
        
        # Detailed velocity analysis to understand problematic values
        print(f"[DEBUG] Velocity value analysis:")
        
        if velsave.size > 0:
            vel_finite = np.isfinite(velsave)
            vel_infinite = np.isinf(velsave)
            vel_nan = np.isnan(velsave)
            vel_negative = velsave < 0
            vel_zero = velsave == 0
            vel_positive = velsave > 0
            
            n_total = velsave.size
            print(f"  Total velocity values: {n_total}")
            print(f"  Finite values: {np.sum(vel_finite)} ({np.sum(vel_finite)/n_total*100:.1f}%)")
            print(f"  Infinite values: {np.sum(vel_infinite)} ({np.sum(vel_infinite)/n_total*100:.1f}%)")
            print(f"  NaN values: {np.sum(vel_nan)} ({np.sum(vel_nan)/n_total*100:.1f}%)")
            print(f"  Negative values: {np.sum(vel_negative)} ({np.sum(vel_negative)/n_total*100:.1f}%)")
            print(f"  Zero values: {np.sum(vel_zero)} ({np.sum(vel_zero)/n_total*100:.1f}%)")
            print(f"  Positive values: {np.sum(vel_positive)} ({np.sum(vel_positive)/n_total*100:.1f}%)")
            
            # Find specific locations of problematic values
            inf_locations = np.where(vel_infinite)
            neg_locations = np.where(vel_negative)
            
            if len(inf_locations[0]) > 0:
                print(f"[DEBUG] Sample infinite velocity locations (first 10):")
                n_show = min(10, len(inf_locations[0]))
                for i in range(n_show):
                    tri_idx = inf_locations[0][i]
                    win_idx = inf_locations[1][i]
                    print(f"    Triad {tri_idx+1}, Window {win_idx+1}: vel=inf, xc={xcsave[tri_idx, win_idx]:.3f}, az={azsave[tri_idx, win_idx]:.1f}, rms={rmssave[tri_idx, win_idx]:.3f}")
            
            if len(neg_locations[0]) > 0:
                print(f"[DEBUG] Sample negative velocity locations (first 10):")
                n_show = min(10, len(neg_locations[0]))
                unique_neg_values = np.unique(velsave[neg_locations])
                print(f"    Unique negative values: {unique_neg_values}")
                for i in range(n_show):
                    tri_idx = neg_locations[0][i]
                    win_idx = neg_locations[1][i]
                    print(f"    Triad {tri_idx+1}, Window {win_idx+1}: vel={velsave[tri_idx, win_idx]:.1f}, xc={xcsave[tri_idx, win_idx]:.3f}, az={azsave[tri_idx, win_idx]:.1f}, rms={rmssave[tri_idx, win_idx]:.3f}")
            
            # Check if specific default/flag values are being used
            vel_is_default = velsave == veldefault  # -1.0
            print(f"[DEBUG] Values matching veldefault ({veldefault}): {np.sum(vel_is_default)} ({np.sum(vel_is_default)/n_total*100:.1f}%)")
            
            # Check for valid velocity range analysis
            vel_valid = vel_finite & vel_positive & (velsave != veldefault)
            if np.sum(vel_valid) > 0:
                valid_vels = velsave[vel_valid]
                print(f"[DEBUG] Valid velocity statistics:")
                print(f"  Count: {len(valid_vels)} ({len(valid_vels)/n_total*100:.1f}%)")
                print(f"  Range: {np.min(valid_vels):.1f} to {np.max(valid_vels):.1f}")
                print(f"  Mean: {np.mean(valid_vels):.1f}, Median: {np.median(valid_vels):.1f}")
                print(f"  25th percentile: {np.percentile(valid_vels, 25):.1f}, 75th percentile: {np.percentile(valid_vels, 75):.1f}")
                
                # Check if values are in reasonable seismic velocity range
                if np.mean(valid_vels) > 500:
                    print(f"  → Data appears to be in m/s (mean={np.mean(valid_vels):.0f} m/s = {np.mean(valid_vels)/1000:.1f} km/s)")
                else:
                    print(f"  → Data appears to be in km/s (mean={np.mean(valid_vels):.1f} km/s)")
            else:
                print(f"[DEBUG] No valid velocity values found!")
                
            print(f"[DEBUG] Quality cut thresholds: vphmin={vphmin}, vphmax={vphmax}")
            in_range = np.sum((velsave >= vphmin) & (velsave <= vphmax) & vel_valid)
            print(f"[DEBUG] Valid velocities in threshold range [{vphmin}, {vphmax}]: {in_range} ({in_range/n_total*100:.1f}%)")
        else:
            print(f"  Velocity array is EMPTY (size=0) - skipping velocity analysis")
            print(f"[DEBUG] Quality cut thresholds: vphmin={vphmin}, vphmax={vphmax}")
            print(f"[DEBUG] Cannot analyze velocity ranges - no data")
        
        # Apply quality cuts with detailed tracking
        ikeep = []
        n_fail_xc = 0
        n_fail_vel_invalid = 0
        n_fail_vel_range = 0
        n_fail_az = 0
        n_fail_rms_invalid = 0
        n_fail_rms_threshold = 0
        n_fail_time = 0
        
        for itri in range(ntri):
            for iwin in range(mwin):
                # Check all quality criteria - handle invalid velocity values
                vel_val = velsave[itri, iwin]
                xc_val = xcsave[itri, iwin]
                az_val = azsave[itri, iwin]
                rms_val = rmssave[itri, iwin]
                time_val = tt_hours[iwin]
                
                # Individual checks with tracking
                xc_ok = xc_val >= xccut
                vel_finite_ok = np.isfinite(vel_val)
                vel_range_ok = vel_finite_ok and vel_val >= vphmin and vel_val <= vphmax and vel_val != veldefault
                az_ok = az_val != azdefault
                rms_finite_ok = np.isfinite(rms_val)
                # Tconscut=0 means "no threshold" (accept all), not "must be <= 0"
                rms_threshold_ok = rms_finite_ok and (Tconscut == 0 or rms_val <= Tconscut)
                time_ok = time_val >= hr1 and time_val <= hr2
                
                # Track failures
                if not xc_ok:
                    n_fail_xc += 1
                if not vel_finite_ok:
                    n_fail_vel_invalid += 1
                elif not vel_range_ok:
                    n_fail_vel_range += 1
                if not az_ok:
                    n_fail_az += 1
                if not rms_finite_ok:
                    n_fail_rms_invalid += 1
                elif not rms_threshold_ok:
                    n_fail_rms_threshold += 1
                if not time_ok:
                    n_fail_time += 1
                
                # Overall check
                if xc_ok and vel_range_ok and az_ok and rms_threshold_ok and time_ok:
                    ikeep.append((itri, iwin))
        
        # Report detailed failure statistics
        n_total = ntri * mwin
        print(f"[DEBUG] Quality cut failure analysis (out of {n_total} total):")
        print(f"  Failed XC threshold (< {xccut}): {n_fail_xc} ({n_fail_xc/n_total*100:.1f}%)")
        print(f"  Failed velocity (invalid: inf/nan): {n_fail_vel_invalid} ({n_fail_vel_invalid/n_total*100:.1f}%)")
        print(f"  Failed velocity (out of range [{vphmin}, {vphmax}]): {n_fail_vel_range} ({n_fail_vel_range/n_total*100:.1f}%)")
        print(f"  Failed azimuth (= {azdefault}): {n_fail_az} ({n_fail_az/n_total*100:.1f}%)")
        print(f"  Failed RMS (invalid: inf/nan): {n_fail_rms_invalid} ({n_fail_rms_invalid/n_total*100:.1f}%)")
        print(f"  Failed RMS threshold (> {Tconscut}): {n_fail_rms_threshold} ({n_fail_rms_threshold/n_total*100:.1f}%)")
        print(f"  Failed time window [{hr1}, {hr2}]: {n_fail_time} ({n_fail_time/n_total*100:.1f}%)")
        print(f"[DEBUG] Passed all cuts: {len(ikeep)} ({len(ikeep)/n_total*100:.1f}%)")
        
        # Extract valid detections
        if len(ikeep) == 0:
            print("[INFO] No detections passed quality cuts.")
            return np.empty((11, 0)), stalats, stalons, indtri, ntri
        
        # Create detection matrix (11 x N_detections)
        n_detections = len(ikeep)
        detectv = np.zeros((11, n_detections))
        
        # Fill detection matrix
        for i, (tri_idx, time_idx) in enumerate(ikeep):
            # Calculate triad centroid
            tri_lats = stalats[indtri[tri_idx]]
            tri_lons = stalons[indtri[tri_idx]]
            detectv[0, i] = np.mean(tri_lats)  # trilat
            detectv[1, i] = np.mean(tri_lons)  # trilon
            # Use beamformed arrival time ttbeam (matching MATLAB read_rawTriads) when valid;
            # fall back to window center tt only if ttbeam is missing/non-positive
            tb_val = float(ttbeam[tri_idx, time_idx])
            detectv[2, i] = tb_val if (np.isfinite(tb_val) and tb_val > 0.0) else float(tt[time_idx])
            detectv[3, i] = ampbeam[tri_idx, time_idx]  # ampsig
            detectv[4, i] = xcsave[tri_idx, time_idx]   # xcorr
            detectv[5, i] = velsave[tri_idx, time_idx]  # phasevel (m/s)
            detectv[6, i] = azsave[tri_idx, time_idx]   # azmth
            # Legacy driver mapping: use tritsum -> tsumcloud (index 7), rmssave -> rmscloud (index 8),
            # asave -> acloud (index 9), and keep ntriad as index 10 (1-based triad id)
            detectv[7, i] = tritsum[tri_idx, time_idx]   # tsumcloud
            detectv[8, i] = rmssave[tri_idx, time_idx]   # rmscloud
            detectv[9, i] = asave[tri_idx, time_idx]     # acloud
            detectv[10, i] = tri_idx + 1                 # ntriad (1-based)
            
        print(f"[INFO] Found {n_detections} detections passing quality cuts")
        
        return detectv, stalats, stalons, indtri, ntri
        
    except Exception as e:
        print(f"[ERROR] An error occurred in read_rawTriads: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None, 0
