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
        # Read all data as float32
        alldata = np.fromfile(fid, dtype=np.float32)
        
        if alldata.size == 0:
            print("[WARN] read_rawTriads: Input file appears empty.")
            return None, None, None, None, 0
            
        print(f"[DEBUG] Total data elements: {alldata.size}")
        
        nfin = 0  # Data pointer
        
        # Read header information
        nsta = int(alldata[nfin]); nfin += 1
        print(f"[DEBUG] Number of stations: {nsta}")
        
        # Station latitudes and longitudes
        stalats = alldata[nfin:nfin + nsta]; nfin += nsta
        stalons = alldata[nfin:nfin + nsta]; nfin += nsta
        
        # Number of triads
        ntri = int(alldata[nfin]); nfin += 1
        print(f"[DEBUG] Number of triads: {ntri}")
        
        # Triad indices (ntri x 3)
        indtri_flat = alldata[nfin:nfin + ntri * 3]; nfin += ntri * 3
        indtri = indtri_flat.reshape((ntri, 3), order='F').astype(int) - 1  # Convert to 0-based
        
        # Frequency band
        fband = alldata[nfin:nfin + 2]; nfin += 2
        print(f"[DEBUG] Frequency band: {fband}")
        
        # Number of time windows
        mwin = int(alldata[nfin]); nfin += 1
        print(f"[DEBUG] Number of windows: {mwin}")
        
        # Time vector
        tt = alldata[nfin:nfin + mwin]; nfin += mwin
        
        # Read the 8 data matrices (each ntri x mwin)
        matrix_size = ntri * mwin
        
        velsave = alldata[nfin:nfin + matrix_size].reshape((ntri, mwin), order='F'); nfin += matrix_size
        azsave = alldata[nfin:nfin + matrix_size].reshape((ntri, mwin), order='F'); nfin += matrix_size  
        xcsave = alldata[nfin:nfin + matrix_size].reshape((ntri, mwin), order='F'); nfin += matrix_size
        rmssave = alldata[nfin:nfin + matrix_size].reshape((ntri, mwin), order='F'); nfin += matrix_size
        asave = alldata[nfin:nfin + matrix_size].reshape((ntri, mwin), order='F'); nfin += matrix_size
        tritsum = alldata[nfin:nfin + matrix_size].reshape((ntri, mwin), order='F'); nfin += matrix_size  
        ttbeam = alldata[nfin:nfin + matrix_size].reshape((ntri, mwin), order='F'); nfin += matrix_size
        ampbeam = alldata[nfin:nfin + matrix_size].reshape((ntri, mwin), order='F'); nfin += matrix_size
        
        print(f"[DEBUG] Read all matrices successfully. Remaining data: {alldata.size - nfin}")
        
        # Apply filters and quality cuts
        print(f"\t {ntri} triads, {nsta} stations for this day")
        print(f"\t {mwin} windows of length {np.mean(np.diff(tt)):.2f} s")
        
        # Apply quality cuts similar to original code
        # Convert time from seconds to hours for comparison
        tt_hours = tt / 3600.0
        
        # Create masks for valid detections
        valid_mask = (
            (xcsave >= xccut) &
            (velsave >= vphmin) & (velsave <= vphmax) &
            (azsave != azdefault) &
            (velsave != veldefault) &
            (rmssave <= Tconscut)
        )
        
        # Apply time window filter
        time_mask = (tt_hours >= hr1) & (tt_hours <= hr2)
        
        # Extract valid detections
        valid_indices = np.where(valid_mask & time_mask[np.newaxis, :])
        
        if len(valid_indices[0]) == 0:
            print("[INFO] No detections passed quality cuts.")
            return np.empty((11, 0)), stalats, stalons, indtri, ntri
        
        # Create detection matrix (11 x N_detections)
        n_detections = len(valid_indices[0])
        detectv = np.zeros((11, n_detections))
        
        # Fill detection matrix
        for i, (tri_idx, time_idx) in enumerate(zip(valid_indices[0], valid_indices[1])):
            # Calculate triad centroid
            tri_lats = stalats[indtri[tri_idx]]
            tri_lons = stalons[indtri[tri_idx]]
            detectv[0, i] = np.mean(tri_lats)  # trilat
            detectv[1, i] = np.mean(tri_lons)  # trilon
            detectv[2, i] = tt[time_idx]       # ttsig (time in seconds)
            detectv[3, i] = ampbeam[tri_idx, time_idx]  # ampsig
            detectv[4, i] = xcsave[tri_idx, time_idx]   # xcorr
            detectv[5, i] = velsave[tri_idx, time_idx]  # phasevel (m/s)
            detectv[6, i] = azsave[tri_idx, time_idx]   # azmth
            detectv[7, i] = rmssave[tri_idx, time_idx]  # taufit
            detectv[8, i] = tri_idx + 1  # ntriad (1-based)
            detectv[9, i] = 1           # midf (frequency band, 1-based)
            detectv[10, i] = ttbeam[tri_idx, time_idx]  # ttbeam
            
        print(f"[INFO] Found {n_detections} detections passing quality cuts")
        
        return detectv, stalats, stalons, indtri, ntri
        
    except Exception as e:
        print(f"[ERROR] An error occurred in read_rawTriads: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None, 0
