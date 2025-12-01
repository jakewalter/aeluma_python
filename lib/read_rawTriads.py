import numpy as np
from .Csetminmax import Csetminmax

              #fnamejd_path, xccut, conscut, velmin, velmax, abeamcut, tdiffcut, hr1, hr2
def read_rawTriads(fid, xccut, fcut, Tconscut, vphmin, vphmax, Afit, hr1, hr2):
    """
    Reads in and culls triad detections from a binary file.

    Args:
        fid (file object): Open file object (opened in 'rb' mode) to read from.
        xccut (float): Lowest allowable cross-correlation.
        fcut (float): Lowest allowable F-val (SNR cutoff for ampbeam).
        Tconscut (float): Fractional time consistency cutoff (max taufit).
        vphmin (float): Minimum phase velocity limit (km/s).
        vphmax (float): Maximum phase velocity limit (km/s).
        Afit (float): Allowable misfit in azimuth (degrees) for family check.
        hr1 (float): Start hour to read data from (0-24).
        hr2 (float): End hour to read data up to (0-24).

    Returns:
        tuple: (detectv, stalats, stalons, indtri, ntri)
            detectv (np.ndarray | None): (10, Ndetect) matrix of detections, or None.
                Rows: trilat, trilon, ttsig, ampsig, xcorr, phasevel (m/s),
                      azmth, taufit, ntriad (1-based), midf (1-based freq band #)
            stalats (np.ndarray | None): Station latitudes, or None.
            stalons (np.ndarray | None): Station longitudes, or None.
            indtri (np.ndarray | None): (Ntri, 3) matrix of 1-based station
                                        indices per triad, or None.
            ntri (int): Number of triads.
    """
    # Set a few defaults (match MATLAB script)
    veldefault = -1.0
    azdefault = 380.0
    xcdefault = 0.0
    taudefault = 1.0
    ttbeamdef = -60.0 # Used to mark invalid/filtered detections
    abeamdef = 0.0
    # SPHEROID = referenceEllipsoid('wgs84', 'km'); # Not used in this function

    try:
        # *************************************************************************
        #	Section 1a: read in part of detection file dealing with network
        #              configuration
        # *************************************************************************
        # Read the entire file as single-precision floats
        alldata = np.fromfile(fid, dtype=np.float32)
        # Note: File is NOT closed here; assumed caller handles it.

        # if alldata.size == 0:
        #      print("[WARN] read_rawTriads: Input file appears empty.")
        #      return None, None, None, None, 0

        nfin = 0 # Index tracking position in alldata

        # Ensure there's enough data for the first header item
        # if alldata.size < nfin + 1:
        #     print("[ERROR] read_rawTriads: File too short for nsta.")
        #     return None, None, None, None, 0
        nsta = int(alldata[nfin])
        nfin += 1

        # Check bounds before slicing
        # if alldata.size < nfin + nsta:
        #     print(f"[ERROR] read_rawTriads: File too short for stalats ({nfin + nsta} > {alldata.size}).")
        #     return None, None, None, None, 0
        print(nfin)
        stalats = alldata[nfin: nfin + nsta]
        nfin += nsta

        # if alldata.size < nfin + nsta:
        #     print(f"[ERROR] read_rawTriads: File too short for stalons ({nfin + nsta} > {alldata.size}).")
        #     return None, None, None, None, 0
        stalons = alldata[nfin: nfin + nsta]
        nfin += nsta

        # if alldata.size < nfin + 1:
        #     print(f"[ERROR] read_rawTriads: File too short for ntri ({nfin + 1} > {alldata.size}).")
        #     return None, stalats, stalons, None, 0
        ntri = int(alldata[nfin])
        nfin += 1

        # Station indices for each triad
        #num_indtri_elements = 3 * ntri
        # if alldata.size < nfin + num_indtri_elements:
        #      print(f"[ERROR] read_rawTriads: File too short for indtri ({nfin + num_indtri_elements} > {alldata.size}).")
        #      return None, stalats, stalons, None, ntri
        # dum = alldata[nfin : nfin + num_indtri_elements] # Not needed directly
        # Reshape station indices using Fortran order to match MATLAB's default
        # Convert to integer type, contains 1-based station indices
        # indtri = np.reshape(alldata[nfin : nfin + num_indtri_elements],
        #                     (ntri, 3), order='F').astype(int)
        # dum = alldata[nfin:nfin + 3 * ntri]
        # nfin += 3 * ntri
        # indtri = dum.reshape(ntri, 3)
        
        
        
        #fbands = alldata[nfin:nfin + 2]
        
        
        dum = alldata[nfin:nfin+3*ntri]; nfin += 3*ntri
        indtri = dum.reshape((ntri, 3)).astype(int)
        
        #nfin += num_indtri_elements

        # Read triad geometry constraints (min/max radius, min/max angle)
        triadR = alldata[nfin : nfin + 2]; nfin += 2
        triadA = alldata[nfin : nfin + 2]; nfin += 2

        # Read number of frequency bands
        numf = int(alldata[nfin]); nfin += 1


        print(f'\t {ntri} triads, {nsta} stations for this day')

        # ----------------------------------------------------------
        #   Section 1b: compute triad centers
        # ----------------------------------------------------------
        clat = np.zeros(ntri)
        clon = np.zeros(ntri)
        for jj in range(ntri):
            # indtri contains 1-based indices, convert to 0-based for python
            station_indices_0based = indtri[jj, :] - 1
            # Basic check for valid indices
            if np.any(station_indices_0based < 0) or np.any(station_indices_0based >= nsta):
                 print(f"[WARN] Invalid station index found for triad {jj+1}. Indices: {indtri[jj, :]}. Max station index: {nsta-1}. Skipping triad center calc.")
                 clat[jj] = np.nan # Mark as invalid
                 clon[jj] = np.nan
                 continue
            trilats_jj = stalats[station_indices_0based]
            trilons_jj = stalons[station_indices_0based]
            clon[jj] = np.mean(trilons_jj)
            clat[jj] = np.mean(trilats_jj)

        # Define region bounds (optional, not used later in function)
        # lat1 = np.floor(np.min(stalats))
        # lat2 = np.ceil(np.max(stalats))
        # lon1 = np.floor(np.min(stalons))
        # lon2 = np.ceil(np.max(stalons))

        # *************************************************************************
        #    Section 2: read in part of detection file dealing with frequency
        #              dependent detections
        # *************************************************************************
        # Initialize lists to store results across frequencies
        ttsigf_list = []
        trilatf_list = []
        trilonf_list = []
        ampsigf_list = []
        xcorrf_list = []
        phasevelf_list = []
        azmthf_list = []
        taufcloudf_list = []
        ntriadf_list = []
        midf_list = []
        npick = np.zeros(numf, dtype=int) # Count picks per frequency

        # --- Loop over frequency bands ---
        for kf in range(numf): # 0 to numf-1
            freq_band_num = kf + 1 # 1-based frequency band number

            # Read frequency band header info
            #if alldata.size < nfin + 2: print(f"[WARN] File truncated before fbands (freq {freq_band_num})"); break
            fbands = alldata[nfin : nfin + 2]; nfin += 2
            #if alldata.size < nfin + 2: print(f"[WARN] File truncated before tsmooth (freq {freq_band_num})"); break
            tsmooth = alldata[nfin : nfin + 2]; nfin += 2
            #if alldata.size < nfin + 2: print(f"[WARN] File truncated before twinjump (freq {freq_band_num})"); break
            twinjump = alldata[nfin : nfin + 2]; nfin += 2
            #if alldata.size < nfin + 1: print(f"[WARN] File truncated before tlen (freq {freq_band_num})"); break
            tlen = int(alldata[nfin]); nfin += 1

            print(f'\t Freq {freq_band_num}: {tlen} windows of length {twinjump[0]:.2f} s')

            # Check if remaining data is sufficient for this frequency band's data blocks
            expected_elements_per_block = tlen * ntri
            # blocks_to_read = 6 # velsave, azsave, xcsave, taufit, ttbeam, ampbeam
            # if alldata.size < nfin + blocks_to_read * expected_elements_per_block:
            #      print(f"[WARN] Insufficient data remaining in file for frequency band {freq_band_num}. Expected {blocks_to_read * expected_elements_per_block}, have {alldata.size - nfin}.")
            #      break # Stop processing frequency bands

            # Read detection data blocks for this frequency
            velsave = np.reshape(alldata[nfin : nfin + expected_elements_per_block],
                                 (ntri, tlen), order='F'); nfin += expected_elements_per_block
            azsave = np.reshape(alldata[nfin : nfin + expected_elements_per_block],
                                (ntri, tlen), order='F'); nfin += expected_elements_per_block
            xcsave = np.reshape(alldata[nfin : nfin + expected_elements_per_block],
                                (ntri, tlen), order='F'); nfin += expected_elements_per_block
            taufit = np.reshape(alldata[nfin : nfin + expected_elements_per_block],
                                (ntri, tlen), order='F'); nfin += expected_elements_per_block
            ttbeam = np.reshape(alldata[nfin : nfin + expected_elements_per_block],
                                (ntri, tlen), order='F'); nfin += expected_elements_per_block
            ampbeam = np.reshape(alldata[nfin : nfin + expected_elements_per_block],
                                 (ntri, tlen), order='F'); nfin += expected_elements_per_block

            # -------------------------------------------------------------------------
            #   Section 2b: Apply cutoffs (filtering) using boolean masks
            # -------------------------------------------------------------------------
            # Note: phase velocity in file (velsave) is in m/s, limits (vphmin/max) are km/s
            # mask_invalid = (
            #     (ttbeam <= hr1 * 3600) |
            #     (ttbeam >= hr2 * 3600) |
            #     (ampbeam < fcut) |
            #     (xcsave < xccut) |
            #     (taufit > Tconscut) |
            #     (velsave > vphmax * 1000) |
            #     (velsave < vphmin * 1000)
            # )
            mask_invalid = (
                (ttbeam <= hr1 * 3600) |
                (ttbeam >= hr2 * 3600) |
                (ampbeam < fcut) |
                (xcsave < xccut) |
                (taufit > Tconscut) |
                (velsave > vphmax) |   ############ check this
                (velsave < vphmin)
            )


            ndetect_freq = expected_elements_per_block - np.sum(mask_invalid)
            print(f'\t {ndetect_freq} detections at frequency band {freq_band_num} after initial filtering')
            npick[kf] = ndetect_freq

            # if ndetect_freq == 0:
            #     continue # Skip to the next frequency band

            # Create a mask for valid detections (inverse of mask_invalid)
            mask_valid = ~mask_invalid

            # -------------------------------------------------------------------------
            #   Section 2c: convert valid detections at this frequency to vectors
            # -------------------------------------------------------------------------
            # Get row (triad) and column (time window) indices of valid detections
            row_idx, col_idx = np.where(mask_valid) # 0-based indices

            # Extract data using the valid indices
            ttsig = ttbeam[mask_valid]
            ampsig = ampbeam[mask_valid]
            xcorr = xcsave[mask_valid]
            taufcloud = taufit[mask_valid]
            phasevel = velsave[mask_valid] # Keep in m/s
            azmth = azsave[mask_valid]

            # Get the 1-based triad number for each valid detection
            # row_idx corresponds to 0-based triad index
            ntriad = row_idx + 1

            # Get the triad center coordinates for valid detections
            trilat = clat[row_idx] # Use 0-based triad index
            trilon = clon[row_idx] # Use 0-based triad index

            # Create frequency band number vector
            fmid = np.full(ndetect_freq, freq_band_num, dtype=int)

            # Append results to lists
            ttsigf_list.append(ttsig)
            trilatf_list.append(trilat)
            trilonf_list.append(trilon)
            ampsigf_list.append(ampsig)
            xcorrf_list.append(xcorr)
            phasevelf_list.append(phasevel)
            azmthf_list.append(azmth)
            taufcloudf_list.append(taufcloud)
            ntriadf_list.append(ntriad)
            midf_list.append(fmid)
        # -------------------------------------------------------------------------
        # End loop over frequencies (kf)
        # -------------------------------------------------------------------------

        # Concatenate results from all frequencies
        # if not ttsigf_list: # Check if any detections were found at all
        #     print('\n 0 total detections over %d frequencies' % numf)
        #     return None, stalats, stalons, indtri, ntri

        ttsigf = np.concatenate(ttsigf_list)
        trilatf = np.concatenate(trilatf_list)
        trilonf = np.concatenate(trilonf_list)
        ampsigf = np.concatenate(ampsigf_list)
        xcorrf = np.concatenate(xcorrf_list)
        phasevelf = np.concatenate(phasevelf_list)
        azmthf = np.concatenate(azmthf_list)
        taufcloudf = np.concatenate(taufcloudf_list)
        ntriadf = np.concatenate(ntriadf_list) # Contains 1-based triad numbers
        midf = np.concatenate(midf_list)       # Contains 1-based freq numbers

        ndetect_total = len(ttsigf)
        print(f'\n {ndetect_total} total detections over {numf} frequencies before family filtering')

        #if ndetect_total == 0:
        #     return None, stalats, stalons, indtri, ntri

        # *************************************************************************
        #    Section 3: Filter based on detection "families" at each triad
        # *************************************************************************
        nfam = 3 # Min number of detections to define a family
        # Use smoothing time or half jump time as time cut-off
        tcut = tsmooth[0] if tsmooth[0] > 0 else twinjump[1] / 2.0

        # --- First pass: Identify detections belonging to a family ---
        print(f"[INFO] Filtering non-family detections (min members={nfam}, tcut={tcut:.2f}s, Afit={Afit/2:.1f}deg)...")
        is_family_member = np.zeros(ndetect_total, dtype=bool)
        #numdet_per_triad = np.zeros(ntri) # For debug/info

        for jj in range(ntri): # Loop through each triad (0 to ntri-1)
            triad_num = jj + 1 # 1-based triad number
            # Find indices of detections belonging to this triad
            ii_triad_mask = (ntriadf == triad_num)
            ii_triad_indices = np.where(ii_triad_mask)[0]
            lii = len(ii_triad_indices)
            #numdet_per_triad[jj] = lii

            if lii < nfam: # Cannot form a family if fewer than nfam detections exist
                continue

            # Get times and azimuths for detections at this triad
            ttsigtri = ttsigf[ii_triad_indices]
            aztri = azmthf[ii_triad_indices]

            # Check each detection at this triad to see if it's part of a family
            for jj2_idx, original_idx in enumerate(ii_triad_indices):
                if is_family_member[original_idx]: # Already marked by another family member check
                    continue

                # Calculate time and azimuth differences w.r.t current detection jj2
                time_diff = np.abs(ttsigtri[jj2_idx] - ttsigtri)
                # Use placeholder angle wrap function
                az_diff = np.abs(Csetminmax(aztri[jj2_idx] - aztri))

                # Find indices (relative to this triad's subset) that match criteria
                family_relative_indices = np.where(
                    (time_diff < tcut) & (az_diff < Afit / 2.0)
                )[0]

                # If enough members found, mark them all as family members (using original indices)
                if len(family_relative_indices) >= nfam:
                    original_indices_to_mark = ii_triad_indices[family_relative_indices]
                    is_family_member[original_indices_to_mark] = True

        # Filter out detections that are not part of any family
        ttsigf = ttsigf[is_family_member]
        trilatf = trilatf[is_family_member]
        trilonf = trilonf[is_family_member]
        ampsigf = ampsigf[is_family_member]
        xcorrf = xcorrf[is_family_member]
        phasevelf = phasevelf[is_family_member]
        azmthf = azmthf[is_family_member]
        taufcloudf = taufcloudf[is_family_member]
        ntriadf = ntriadf[is_family_member] # Still 1-based triad numbers
        midf = midf[is_family_member]       # Still 1-based freq numbers

        ndetect_after_family = len(ttsigf)
        print(f'\n {ndetect_after_family} detections remain after removal of non-family members')

        if ndetect_after_family == 0:
             return None, stalats, stalons, indtri, ntri

        # --- Second pass: Combine family detections (keep best per frequency) ---
        print("[INFO] Combining family detections (keeping best Xcorr per freq)...")
        keep_detection_mask = np.zeros(ndetect_after_family, dtype=bool)
        #numdet3_per_triad = np.zeros(ntri) # For debug/info

        for jj in range(ntri): # Loop through each triad (0 to ntri-1)
            triad_num = jj + 1 # 1-based triad number
            ii_triad_mask = (ntriadf == triad_num)
            ii_triad_indices = np.where(ii_triad_mask)[0]
            lii = len(ii_triad_indices)

            if lii == 0:
                continue

            ttsigtri = ttsigf[ii_triad_indices]
            aztri = azmthf[ii_triad_indices]
            midftri = midf[ii_triad_indices] # Freq band number for these detections
            xcorrtri = xcorrf[ii_triad_indices]

            processed_indices = np.zeros(lii, dtype=bool) # Track processed detections within triad

            for jj2_idx in range(lii):
                 if processed_indices[jj2_idx]: # Already handled by a previous family group
                     continue

                 # Find family members related to jj2_idx (time and azimuth criteria)
                 time_diff = np.abs(ttsigtri[jj2_idx] - ttsigtri)
                 az_diff = np.abs(Csetminmax(aztri[jj2_idx] - aztri, -180, 180))
                 family_relative_indices = np.where(
                     (time_diff < tcut) & (az_diff < Afit / 2.0)
                 )[0]

                 # Mark these family members as processed for this triad
                 processed_indices[family_relative_indices] = True

                 # Within this family group, find the best per frequency band
                 family_midf = midftri[family_relative_indices]
                 family_xcorr = xcorrtri[family_relative_indices]
                 family_original_indices = ii_triad_indices[family_relative_indices]

                 unique_freqs_in_family = np.unique(family_midf)

                 for freq_num in unique_freqs_in_family:
                     # Find members of this family belonging to this frequency
                     freq_mask_in_family = (family_midf == freq_num)
                     indices_this_freq = family_relative_indices[freq_mask_in_family] # Relative indices
                     xcorr_this_freq = family_xcorr[freq_mask_in_family]

                     if len(xcorr_this_freq) > 0:
                         # Find index of the best Xcorr within this freq/family subgroup
                         best_relative_idx_in_freq_subset = np.argmax(xcorr_this_freq)
                         # Get the index relative to the triad's full list
                         best_relative_idx_in_triad = indices_this_freq[best_relative_idx_in_freq_subset]
                         # Get the original index in the full ttsigf array
                         best_original_idx = ii_triad_indices[best_relative_idx_in_triad]
                         # Mark this detection to be kept
                         keep_detection_mask[best_original_idx] = True

            #numdet3_per_triad[jj] = np.sum(keep_detection_mask[ii_triad_indices])

        # Apply the final mask
        ttsigf = ttsigf[keep_detection_mask]
        trilatf = trilatf[keep_detection_mask]
        trilonf = trilonf[keep_detection_mask]
        ampsigf = ampsigf[keep_detection_mask]
        xcorrf = xcorrf[keep_detection_mask]
        phasevelf = phasevelf[keep_detection_mask]
        azmthf = azmthf[keep_detection_mask]
        taufcloudf = taufcloudf[keep_detection_mask]
        ntriadf = ntriadf[keep_detection_mask] # Still 1-based triad numbers
        midf = midf[keep_detection_mask]       # Still 1-based freq numbers

        ndetect_final = len(ttsigf)
        print(f'\t {ndetect_final} detections remain after combining family detections')

        if ndetect_final == 0:
             return None, stalats, stalons, indtri, ntri

        # *************************************************************************
        #    Section 4: Sort final detections by time
        # *************************************************************************
        print("[INFO] Sorting final detections by time...")
        sort_indices = np.argsort(ttsigf)

        ttsigf = ttsigf[sort_indices]
        trilatf = trilatf[sort_indices]
        trilonf = trilonf[sort_indices]
        ampsigf = ampsigf[sort_indices]
        xcorrf = xcorrf[sort_indices]
        phasevelf = phasevelf[sort_indices] # in m/s
        azmthf = azmthf[sort_indices]
        taufcloudf = taufcloudf[sort_indices]
        ntriadf = ntriadf[sort_indices] # 1-based
        midf = midf[sort_indices]       # 1-based

        # *************************************************************************
        #	Section 5: return detection info as matrix (10 x Ndetect)
        # *************************************************************************
        detectv = np.vstack((
            trilatf,    # 0
            trilonf,    # 1
            ttsigf,     # 2
            ampsigf,    # 3
            xcorrf,     # 4
            phasevelf,  # 5 (in m/s as read from file)
            azmthf,     # 6
            taufcloudf, # 7
            ntriadf,    # 8 (1-based triad number)
            midf        # 9 (1-based frequency band number)
        ))

        return detectv, stalats, stalons, indtri, ntri

    except Exception as e:
        print(f"[ERROR] An error occurred in read_rawTriads: {e}")
        import traceback
        traceback.print_exc()
        # Return None or empty arrays to indicate failure
        return None, None, None, None, 0




# def read_rawTriads(fid, xccut, conscut, velmin, velmax, abeamcut, tdiffcut, hr1, hr2):
#     veldefault = -9
#     azdefault = 380
#     xcdefault = 0
#     rmsdefault = -40
#     adefault = 0
#     tritdefault = -20
#     ttbeamdef = 0
#     ampbeamdef = 0

#     alldata = np.fromfile(fid, dtype=np.float32)
#     #fid.close()
#     nsta = int(alldata[0])
#     nfin = 1

#     stalats = alldata[nfin:nfin + nsta]
#     nfin += nsta
#     stalons = alldata[nfin:nfin + nsta]
#     nfin += nsta
#     ntri = int(alldata[nfin])
#     nfin += 1
#     dum = alldata[nfin:nfin + 3 * ntri]
#     nfin += 3 * ntri
#     indtri = dum.reshape(ntri, 3)
#     fbands = alldata[nfin:nfin + 2]
#     nfin += 2
#     tlen = int(alldata[nfin])
#     nfin += 1
#     tt = alldata[nfin:nfin + tlen]
#     nfin += tlen

#     velsave = alldata[nfin:nfin + tlen * ntri].reshape(ntri, tlen)
#     nfin += tlen * ntri
#     azsave = alldata[nfin:nfin + tlen * ntri].reshape(ntri, tlen)
#     nfin += tlen * ntri
#     xcsave = alldata[nfin:nfin + tlen * ntri].reshape(ntri, tlen)
#     nfin += tlen * ntri
#     rmssave = alldata[nfin:nfin + tlen * ntri].reshape(ntri, tlen)
#     nfin += tlen * ntri
#     asave = alldata[nfin:nfin + tlen * ntri].reshape(ntri, tlen)
#     nfin += tlen * ntri
#     tritsum = alldata[nfin:nfin + tlen * ntri].reshape(ntri, tlen)
#     nfin += tlen * ntri

#     ttbeam = alldata[nfin:nfin + tlen * ntri].reshape(ntri, tlen)
#     nfin += tlen * ntri
#     ampbeam = alldata[nfin:nfin + tlen * ntri].reshape(ntri, tlen)
#     nfin += tlen * ntri

#     lat1 = np.floor(np.min(stalats))
#     lat2 = np.ceil(np.max(stalats))
#     lon1 = np.floor(np.min(stalons))
#     lon2 = np.ceil(np.max(stalons))

#     ind = np.where((ttbeam <= hr1 * 3600) | (ttbeam >= hr2 * 3600) | (xcsave < xccut) | (tritsum > conscut) | (velsave > velmax) | (velsave < velmin) | (ampbeam < abeamcut))
#     ndetect = tlen * ntri - len(ind[0])
#     velsave[ind] = veldefault
#     azsave[ind] = azdefault
#     xcsave[ind] = xcdefault
#     rmssave[ind] = rmsdefault
#     asave[ind] = adefault
#     tritsum[ind] = tritdefault
#     ttbeam[ind] = 0
#     ampbeam[ind] = 0

#     # if ndetect == 0:
#     #     return [], [], [], 0

#     ndump = 0
#     for jj in range(ntri):
#         ind = np.where(ttbeam[jj, :] > 0)[0]
#         nhit = len(ind)
#         if nhit < 2:
#             continue
#         for jt in range(nhit):
#             if xcsave[jj, ind[jt]] == 0:
#                 continue
#             tdiff = np.abs(ttbeam[jj, ind[jt]] - ttbeam[jj, ind])
#             idups = np.where(tdiff < tdiffcut)[0]
#             if len(idups) < 2:
#                 continue
#             kk = ind[idups]
#             ikeep = np.argmax(xcsave[jj, kk])
#             kdump = np.setdiff1d(kk, kk[ikeep])
#             ndump += len(kdump)
#             azsave[jj, kdump] = 0
#             velsave[jj, kdump] = 0
#             asave[jj, kdump] = 0
#             xcsave[jj, kdump] = 0
#             tritsum[jj, kdump] = 0
#             rmssave[jj, kdump] = 0
#             ampbeam[jj, kdump] = 0
#             ttbeam[jj, kdump] = 0

#     ndetect -= ndump

#     clat = np.mean(stalats[indtri.astype(int)], axis=1)
#     clon = np.mean(stalons[indtri.astype(int)], axis=1)

#     ind = np.where(ttbeam > 0)
#     ndetect = len(ind[0])

#     trilat = clat[ind[0] // tlen]
#     trilon = clon[ind[0] // tlen]
#     ntriad = ind[0] // tlen + 1

#     ttsig = ttbeam[ind]
#     ampsig = ampbeam[ind]
#     xcorr = xcsave[ind]
#     phasevel = velsave[ind]
#     azmth = azsave[ind]
#     tsumcloud = tritsum[ind]
#     rmscloud = rmssave[ind]
#     acloud = asave[ind]

#     itsort = np.argsort(ttsig)
#     ttsig = ttsig[itsort]
#     trilat = trilat[itsort]
#     trilon = trilon[itsort]
#     ampsig = ampsig[itsort]
#     xcorr = xcorr[itsort]
#     phasevel = phasevel[itsort]
#     azmth = azmth[itsort]
#     tsumcloud = tsumcloud[itsort]
#     rmscloud = rmscloud[itsort]
#     acloud = acloud[itsort]
#     ntriad = ntriad[itsort]

#     detectv = np.zeros((11, ndetect))
#     detectv[0, :] = trilat
#     detectv[1, :] = trilon
#     detectv[2, :] = ttsig
#     detectv[3, :] = ampsig
#     detectv[4, :] = xcorr
#     detectv[5, :] = phasevel
#     detectv[6, :] = azmth
#     detectv[7, :] = tsumcloud
#     detectv[8, :] = rmscloud
#     detectv[9, :] = acloud
#     detectv[10, :] = ntriad

#     return detectv, stalats, stalons, indtri, ntri




# (fid,xccut,conscut,velmin,velmax,abeamcut,tdiffcut,hr1,hr2)
# (fid, xccut, fcut, Tconscut, vphmin, vphmax, Afit, hr1, hr2)

#     veldefault = -1
#     azdefault = 380
#     xcdefault = 0
#     taudefault = 1
#     ttbeamdef = -60
#     abeamdef = 0

#     alldata = np.fromfile(fid, dtype=np.float32)
#     nfin = 0
#     nsta = int(alldata[nfin]); nfin += 1
#     stalats = alldata[nfin:nfin+nsta]; nfin += nsta
#     stalons = alldata[nfin:nfin+nsta]; nfin += nsta
#     ntri = int(alldata[nfin]); nfin += 1
#     dum = alldata[nfin:nfin+3*ntri]; nfin += 3*ntri
#     indtri = dum.reshape((ntri, 3)).astype(int)
#     triadR = alldata[nfin:nfin+2]; nfin += 2
#     triadA = alldata[nfin:nfin+2]; nfin += 2
#     numf = int(alldata[nfin]); nfin += 1

#     # ...existing code for printing...

#     # Compute triad centers
#     clat = np.zeros(ntri)
#     clon = np.zeros(ntri)
#     for jj in range(ntri):
#         trilats = stalats[indtri[jj, :] - 1]
#         trilons = stalons[indtri[jj, :] - 1]
#         clon[jj] = np.mean(trilons)
#         clat[jj] = np.mean(trilats)

#     # ...existing code for region limits...

#     ttsigf = []
#     trilatf = []
#     trilonf = []
#     ampsigf = []
#     xcorrf = []
#     phasevelf = []
#     azmthf = []
#     taufcloudf = []
#     ntriadf = []
#     midf = []
#     npick = np.zeros(numf, dtype=int)

#     for kf in range(numf):
#         fbands = alldata[nfin:nfin+2]; nfin += 2
#         tsmooth = alldata[nfin:nfin+2]; nfin += 2
#         twinjump = alldata[nfin:nfin+2]; nfin += 2
#         tlen = int(alldata[nfin]); nfin += 1
#         itriad = np.tile(np.arange(1, ntri+1).reshape(-1, 1), (1, tlen))

#         velsave = alldata[nfin:nfin+tlen*ntri].reshape((ntri, tlen)); nfin += tlen*ntri
#         azsave = alldata[nfin:nfin+tlen*ntri].reshape((ntri, tlen)); nfin += tlen*ntri
#         xcsave = alldata[nfin:nfin+tlen*ntri].reshape((ntri, tlen)); nfin += tlen*ntri
#         taufit = alldata[nfin:nfin+tlen*ntri].reshape((ntri, tlen)); nfin += tlen*ntri
#         ttbeam = alldata[nfin:nfin+tlen*ntri].reshape((ntri, tlen)); nfin += tlen*ntri
#         ampbeam = alldata[nfin:nfin+tlen*ntri].reshape((ntri, tlen)); nfin += tlen*ntri

#         ind = np.where(
#             (ttbeam.flatten() <= hr1*3600) |
#             (ttbeam.flatten() >= hr2*3600) |
#             (ampbeam.flatten() < fcut) |
#             (xcsave.flatten() < xccut) |
#             (taufit.flatten() > Tconscut) |
#             (velsave.flatten() > vphmax*1000) |
#             (velsave.flatten() < vphmin*1000)
#         )[0]
#         ndetect = tlen*ntri - len(ind)
#         velsave.flat[ind] = veldefault
#         azsave.flat[ind] = azdefault
#         xcsave.flat[ind] = xcdefault
#         taufit.flat[ind] = taudefault
#         ttbeam.flat[ind] = ttbeamdef
#         ampbeam.flat[ind] = abeamdef

#         # ...existing code for printing...

#         if ndetect == 0:
#             npick[kf] = 0
#             continue

#         icl = np.where(ttbeam.flatten() > 0)[0]
#         npick[kf] = len(icl)
#         if len(icl) == 0:
#             continue

#         ntriad = itriad.flatten()[icl]
#         trilat = clat[ntriad - 1]
#         trilon = clon[ntriad - 1]
#         ttsig = ttbeam.flatten()[icl]
#         ampsig = ampbeam.flatten()[icl]
#         xcorr = xcsave.flatten()[icl]
#         taufcloud = taufit.flatten()[icl]
#         phasevel = velsave.flatten()[icl]
#         azmth = azsave.flatten()[icl]
#         fmid = (kf + 1) * np.ones(npick[kf], dtype=int)

#         ttsigf.extend(ttsig)
#         trilatf.extend(trilat)
#         trilonf.extend(trilon)
#         ampsigf.extend(ampsig)
#         xcorrf.extend(xcorr)
#         phasevelf.extend(phasevel)
#         azmthf.extend(azmth)
#         taufcloudf.extend(taufcloud)
#         ntriadf.extend(ntriad)
#         midf.extend(fmid)

#     ttsigf = np.array(ttsigf)
#     trilatf = np.array(trilatf)
#     trilonf = np.array(trilonf)
#     ampsigf = np.array(ampsigf)
#     xcorrf = np.array(xcorrf)
#     phasevelf = np.array(phasevelf)
#     azmthf = np.array(azmthf)
#     taufcloudf = np.array(taufcloudf)
#     ntriadf = np.array(ntriadf)
#     midf = np.array(midf)

#     ndetect = np.sum(npick)
#     if ndetect == 0:
#         return [], stalats, stalons, indtri, ntri

#     # ...existing code for family culling and sorting...

#     icl = np.where(ttsigf > 0)[0]
#     ttsigf = ttsigf[icl]
#     trilatf = trilatf[icl]
#     trilonf = trilonf[icl]
#     ampsigf = ampsigf[icl]
#     xcorrf = xcorrf[icl]
#     phasevelf = phasevelf[icl]
#     azmthf = azmthf[icl]
#     taufcloudf = taufcloudf[icl]
#     ntriadf = ntriadf[icl]
#     midf = midf[icl]

#     # Sort by time
#     itsort = np.argsort(ttsigf)
#     ttsigf = ttsigf[itsort]
#     trilatf = trilatf[itsort]
#     trilonf = trilonf[itsort]
#     ampsigf = ampsigf[itsort]
#     xcorrf = xcorrf[itsort]
#     phasevelf = phasevelf[itsort]
#     azmthf = azmthf[itsort]
#     taufcloudf = taufcloudf[itsort]
#     ntriadf = ntriadf[itsort]
#     midf = midf[itsort]

#     detectv = np.zeros((10, len(ttsigf)))
#     detectv[0, :] = trilatf
#     detectv[1, :] = trilonf
#     detectv[2, :] = ttsigf
#     detectv[3, :] = ampsigf
#     detectv[4, :] = xcorrf
#     detectv[5, :] = phasevelf
#     detectv[6, :] = azmthf
#     detectv[7, :] = taufcloudf
#     detectv[8, :] = ntriadf
#     detectv[9, :] = midf
