## Summary: Added seismicflag = 4 Option

### Issue Resolved
Successfully added `seismicflag = 4` option to both `AELUMA_multiprocessing_driver1.py` and `AELUMA_multiprocessing_driver2.py` using the parameters from `AELUMA_driver1.py`.

### Parameters Added for seismicflag = 4

#### Driver1 Parameters (from AELUMA_driver1.py):
- **Frequency band**: flo = 0.02 Hz, fhi = 0.08 Hz
- **Sample rates**: fsmin = 1 Hz, fsmax = 2 Hz
- **Envelope sampling**: fsenv = 1 Hz (1 sample per second, no decimation)
- **Time window**: twin = 480 seconds (8 minutes)
- **SNR cutoff**: snrcut = 0 (no minimum size for waveforms)
- **Consistency limit**: Tcons = 30 seconds

#### Driver2 Parameters (same as seismicflag = 3):
- **Cross-correlation cutoff**: xccut = 0.3
- **Consistency cutoff**: conscut = 30
- **Velocity range**: velmin = 0.5 km/s, velmax = 20 km/s
- **Beam cutoff**: abeamcut = 1
- **Celerity range**: celermin = 1.5 km/s, celermax = 5.0 km/s
- **Time difference cutoff**: tdiffcut = 50 seconds
- **Minimum cluster size**: mincluster = 3
- **Distance limits**: XA = 500 km, XB = 20000 km
- **Fit parameter**: Afit = 45
- **Coarse time window**: tincoarse = 7200 seconds
- **Coarse grid**: coarsegrid = 1
- **Hour range**: hr1 = 0.0, hr2 = 24.0
- **Frequency cutoff**: fcut = 1

### Changes Made

#### AELUMA_multiprocessing_driver1.py:
1. Added `elif seismicflag == 4:` section in parameter setting
2. Set surface wave detection parameters matching AELUMA_driver1.py

#### AELUMA_multiprocessing_driver2.py:
1. Added `elif seismicflag == 4:` section in parameter setting
2. Updated straggler removal logic to skip for both seismicflag = 3 and 4
3. Updated main function output message to recognize seismicflag = 4

### Testing Results
- **File generation**: Successfully creates `triadsraw_YYYYMMDD_flag4.out` files
- **File structure**: Valid binary format with proper headers and empty detection matrices
- **Parameter verification**: Frequency band [0.02, 0.08] Hz correctly written and read
- **Driver2 compatibility**: Successfully reads and processes flag4 files
- **Error handling**: No errors during file creation or reading

### Usage
```python
# Generate detection file with surface wave parameters from AELUMA_driver1.py
seismicflag = 4
process_single_date(date_folder_path, project_folder, seismicflag)

# Process the detection file 
process_single_day_full((data_folder, seismicflag, analysis_params))
```

### Files Modified
1. `/Users/jwalter/aeluma_python/AELUMA_multiprocessing_driver1.py`
2. `/Users/jwalter/aeluma_python/AELUMA_multiprocessing_driver2.py`

### Verification
- Created and validated `triadsraw_20200101_flag4.out` (936 bytes)
- Confirmed frequency band parameters: [0.02, 0.08] Hz
- Successfully processed through both driver1 and driver2 workflows
