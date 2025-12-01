# Non-Interactive Server Configuration Summary

## Problem
The AELUMA multiprocessing drivers were freezing on the server when creating the first plot. The issue was caused by:
1. Matplotlib trying to initialize display connections
2. Cartopy attempting to download map data from the internet
3. GUI backend initialization in multiprocessing workers

## Comprehensive Solution Applied

### 1. Environment Variables (Both Drivers)
Added at the top of both files, before any imports:
```python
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
```

### 2. Global Matplotlib Configuration (Both Drivers)
```python
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for multiprocessing
import matplotlib.pyplot as plt
# Ensure completely non-interactive mode
plt.ioff()  # Turn off interactive mode

# Configure cartopy for offline operation before importing
import cartopy
cartopy.config['pre_existing_data_dir'] = '/tmp'
cartopy.config['data_dir'] = '/tmp'
import cartopy.crs as ccrs
import cartopy.feature as cfeature
```

### 3. Local Plotting Function Safeguards (Both Drivers)
Added within each plotting function to ensure worker processes are properly configured:
```python
# Ensure matplotlib is in non-interactive mode for this process
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.ioff()  # Ensure interactive mode is off

# Configure cartopy for completely offline operation
import cartopy
cartopy.config['pre_existing_data_dir'] = '/tmp'
cartopy.config['data_dir'] = '/tmp'
import cartopy.crs as ccrs
import cartopy.feature as cfeature
```

### 4. Fallback Plotting Mode (Driver 1)
Added robust fallback to basic matplotlib if cartopy fails:
```python
# Try to use cartopy but fall back to basic matplotlib if it fails
use_cartopy = True
try:
    # Configure cartopy...
except Exception as ce:
    print(f"[WARN] Cartopy failed, using basic matplotlib: {ce}")
    use_cartopy = False

if use_cartopy:
    # Use cartopy projections with minimal features
else:
    # Fallback to basic matplotlib lat/lon plotting
```

### 5. Minimal Geographic Features
Removed features that trigger internet downloads:
```python
# Only add basic gridlines which don't require data downloads
try:
    ax.gridlines(draw_labels=False, alpha=0.3, linestyle='--', color='gray')
    print("[DEBUG] Added basic gridlines")
except Exception as ge:
    print(f"[WARN] Could not add gridlines: {ge}")
    # Continue without gridlines if they fail
```

### 6. Existing Safeguards Confirmed
- ✅ `plt.savefig()` for saving plots to files
- ✅ `plt.close()` to free memory after each plot
- ✅ No `plt.show()` calls anywhere in the code
- ✅ `--skip_confirmation` flag in driver1 to bypass interactive prompts

## Files Modified

### AELUMA_multiprocessing_driver1.py
- Added comprehensive environment variable setup
- Added cartopy offline configuration
- Added fallback to basic matplotlib plotting
- Removed geographic features that require downloads
- Added error handling for all plotting operations

### AELUMA_multiprocessing_driver2.py  
- Added comprehensive environment variable setup
- Added cartopy offline configuration
- Removed geographic features that require downloads
- Added error handling for plotting operations

## Server Usage

Both drivers can now be run completely non-interactively on servers:

**Driver 1 (Detection Generation):**
```bash
python AELUMA_multiprocessing_driver1.py --seismicflag 4 --makeplots --max_workers 4 --skip_confirmation
```

**Driver 2 (Detection Analysis):**
```bash
python AELUMA_multiprocessing_driver2.py --seismicflag 4 --makeplots --max_workers 4
```

## Key Changes Summary

1. **Disabled X11/Display**: Set `DISPLAY=''` and `QT_QPA_PLATFORM=offscreen`
2. **Disabled Cartopy Downloads**: Set cartopy config to use `/tmp` and disable backgrounds
3. **Forced Non-Interactive Backend**: Multiple layers of `matplotlib.use('Agg')`
4. **Disabled Interactive Mode**: `plt.ioff()` at global and local levels
5. **Added Fallback Mode**: Basic matplotlib plotting if cartopy fails
6. **Minimal Geographic Features**: Only gridlines, no downloadable map data
7. **Comprehensive Error Handling**: Continue execution even if plotting features fail

## Test Files Created

- `test_headless_plotting.py` - Tests basic headless matplotlib/cartopy
- `test_minimal_plotting.py` - Tests minimal plotting without downloads
- `test_headless_driver.py` - Tests full driver in headless mode

The drivers should now run without any blocking behavior on headless servers while still generating network maps and detection plots.
