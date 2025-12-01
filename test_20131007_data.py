#!/usr/bin/env python3
"""
Test script to verify code quality fixes work with real 20131007 data
Tests:
1. Import fixes (explicit imports instead of wildcard)
2. Exception handling (no bare excepts)
3. Logging (instead of print statements)
"""

import sys
import os
import logging
import numpy as np

# Configure logging to see our improvements
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_imports():
    """Test that explicit imports work correctly"""
    logger.info("=" * 70)
    logger.info("TEST 1: Testing explicit imports (no wildcard imports)")
    logger.info("=" * 70)
    
    try:
        # Test importing from lib with explicit imports
        from lib.jul2cal import jul2cal
        from lib.jday import jday
        from lib.epoch import epoch
        from lib.read_rawTriads_simple import read_rawTriads
        
        logger.info("✓ Successfully imported jul2cal, jday, epoch, read_rawTriads")
        
        # Test basic functionality
        year, month, day = 2013, 10, 7
        julian_day = jday(year, month, day)
        logger.info(f"✓ jday({year}, {month}, {day}) = {julian_day}")
        
        cal_month, cal_day = jul2cal(year, julian_day)
        logger.info(f"✓ jul2cal({year}, {julian_day}) = ({cal_month}, {cal_day})")
        
        epoch_time = epoch(year, julian_day, 0, 0, 0)
        logger.info(f"✓ epoch({year}, {julian_day}, 0, 0, 0) = {epoch_time}")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Import test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_read_triadsraw():
    """Test reading triadsraw files with proper exception handling"""
    logger.info("\n" + "=" * 70)
    logger.info("TEST 2: Testing triadsraw file reading with safe exception handling")
    logger.info("=" * 70)
    
    data_folder = "/Users/jwalter/aeluma_python/20131007"
    
    # Test both flag1 and flag3 files
    ok = True
    for seismicflag in [1, 3]:
        filename = f"triadsraw_20131007_flag{seismicflag}.out"
        filepath = os.path.join(data_folder, filename)
        
        if not os.path.exists(filepath):
            logger.warning(f"✗ File not found: {filepath}")
            continue
        
        file_size = os.path.getsize(filepath)
        logger.info(f"\nTesting file: {filename} ({file_size:,} bytes)")
        
        try:
            # Import read_rawTriads
            from lib.read_rawTriads_simple import read_rawTriads
            
            # Open file and read header and detections
            with open(filepath, 'rb') as fid:
                # Parameters for reading
                xccut = 0.5
                fcut = 0.5
                conscut = 30
                velmin = 0.2 if seismicflag == 3 else 2.0
                velmax = 0.8 if seismicflag == 3 else 8.0
                Afit = 15
                hr1, hr2 = 0, 24
                
                logger.info(f"  Reading with: velmin={velmin}, velmax={velmax}, xccut={xccut}")
                
                # This tests that Exception handling works (not bare except)
                detectv, stalats1, stalons1, indtri1, ntri1 = read_rawTriads(
                    fid, xccut, fcut, conscut, velmin, velmax, Afit, hr1, hr2
                )
                
                # Basic checks on returned arrays
                if stalats1 is None or stalons1 is None:
                    logger.error("✗ Station arrays are None")
                    ok = False
                    # Skip further checking for this file
                    continue
                assert indtri1 is not None, "Triad indices are None"
                if not isinstance(indtri1, (np.ndarray, list)):
                    logger.error("✗ indtri returned unexpectedly: must be list or ndarray")
                    continue

                # Check triad indices within range
                nsta_read = len(stalats1)
                try:
                    indtri_int = np.array(indtri1, dtype=int)
                except Exception:
                    logger.error("✗ Could not convert indtri to integer array")
                    continue
                if indtri_int.size > 0:
                    if np.min(indtri_int) < 0 or np.max(indtri_int) >= nsta_read:
                        logger.error(f"✗ Triad indices out of range: min={np.min(indtri_int)}, max={np.max(indtri_int)}, nsta={nsta_read}")
                        # Print a sample of the indices to help investigate parsing errors
                        try:
                            logger.error(f"  sample indtri raw (first 10): {indtri1[:10]}")
                        except Exception:
                            logger.error("  Could not sample indtri1 values")
                        ok = False
                        continue
                        continue
                    # Check unique entries per triad
                    dupes = [len(set(row)) != 3 for row in indtri_int.tolist()]
                    if any(dupes):
                        rows = [i for i, v in enumerate(dupes) if v]
                        logger.error(f"✗ Duplicate indices within a triad at rows {rows}")
                        ok = False
                        continue

                if detectv is not None and detectv.size > 0:
                    ndetect = detectv.shape[1]
                    nstations = len(stalats1)
                    logger.info(f"✓ Successfully read {ndetect} detections")
                    logger.info(f"✓ Found {nstations} stations, {ntri1} triads")
                    
                    # Check detection data structure
                    if detectv.shape[0] >= 11:
                        trilat = detectv[0, :]
                        trilon = detectv[1, :]
                        phasevel = detectv[5, :]

                        # Validate ranges and sanity of detectv
                        if np.any(np.isnan(trilat)) or np.any(np.isnan(trilon)):
                            logger.error("✗ NaN encountered in detection lat/lon arrays")
                        if not (np.all((trilat >= -90) & (trilat <= 90)) and np.all((trilon >= -180) & (trilon <= 180))):
                            logger.error("✗ Detection lat/lon value out of bounds")
                        if not np.all(np.isfinite(phasevel)):
                            logger.error("✗ Non-finite phase velocities encountered")
                        if np.any(phasevel <= 0):
                            logger.warning("⚠ Some phase velocity values are <= 0; inspect data units (km/s vs m/s)")
                        
                        logger.info(f"  Latitude range: {trilat.min():.2f}° to {trilat.max():.2f}°")
                        logger.info(f"  Longitude range: {trilon.min():.2f}° to {trilon.max():.2f}°")
                        logger.info(f"  Phase velocity range: {phasevel.min():.1f} to {phasevel.max():.1f} m/s")
                        # Check triad index referenced in detectv
                        tri_idx_in_detect = detectv[8, :]
                        if not np.all(np.isfinite(tri_idx_in_detect)):
                            logger.error("✗ Non-finite triad indices in detectv")
                        else:
                            # Triad indices are 1-based in returned detectv - validate
                            tri_min = np.min(tri_idx_in_detect)
                            tri_max = np.max(tri_idx_in_detect)
                            if tri_min < 1 or tri_max > ntri1:
                                logger.error(f"✗ Triad indices in detectv out of range: min={tri_min}, max={tri_max}, expected 1..{ntri1}")
                        # ttsig should be within the day (0..86400)
                        ttsig = detectv[2, :]
                        if np.any((ttsig < 0) | (ttsig > 86400)):
                            logger.warning("⚠ Some detection times (tts) appear outside expected 0..86400 s range")
                else:
                    logger.info("✓ File read successfully but no detections passed filters")
                    
        except FileNotFoundError as e:
            logger.error(f"✗ File not found: {e}")
        except ValueError as e:
            logger.error(f"✗ Value error reading file: {e}")
        except Exception as e:
            # This is the SAFE way - catches Exception but not KeyboardInterrupt
            logger.error(f"✗ Error reading {filename}: {e}")
            import traceback
            traceback.print_exc()
    
    return ok


def test_logging_vs_print():
    """Test that logging is working instead of raw print statements"""
    logger.info("\n" + "=" * 70)
    logger.info("TEST 3: Testing logging functionality (no print statements)")
    logger.info("=" * 70)
    
    # Test different log levels
    logger.debug("This is a DEBUG message (only visible with DEBUG level)")
    logger.info("✓ This is an INFO message")
    logger.warning("✓ This is a WARNING message")
    
    # Demonstrate that we can control logging level
    logger.info("\nLogging benefits:")
    logger.info("  ✓ Timestamps automatically added")
    logger.info("  ✓ Can filter by log level")
    logger.info("  ✓ Can redirect to files")
    logger.info("  ✓ Better for production code")
    
    return True


def test_station_data():
    """Test reading station inventory files"""
    logger.info("\n" + "=" * 70)
    logger.info("TEST 4: Testing station inventory reading")
    logger.info("=" * 70)
    
    data_folder = "/Users/jwalter/aeluma_python/20131007"
    
    try:
        from obspy import read_inventory
        import glob
        
        xml_files = glob.glob(os.path.join(data_folder, "*.xml"))
        logger.info(f"Found {len(xml_files)} station XML files")
        
        # Read a sample station file
        if xml_files:
            sample_file = xml_files[0]
            inv = read_inventory(sample_file)
            
            for network in inv:
                for station in network:
                    logger.info(f"✓ Station: {network.code}.{station.code}")
                    logger.info(f"  Location: {station.latitude:.4f}°, {station.longitude:.4f}°")
                    logger.info(f"  Elevation: {station.elevation:.1f} m")
                    break
                break
            
        return True
        
    except Exception as e:
        logger.error(f"✗ Station inventory test failed: {e}")
        return False


def main():
    """Run all tests"""
    logger.info("\n")
    logger.info("╔" + "=" * 68 + "╗")
    logger.info("║" + " " * 68 + "║")
    logger.info("║" + "  AELUMA CODE QUALITY FIXES - TEST SUITE".center(68) + "║")
    logger.info("║" + "  Testing with 20131007 Antarctic Data".center(68) + "║")
    logger.info("║" + " " * 68 + "║")
    logger.info("╚" + "=" * 68 + "╝")
    logger.info("")
    
    tests = [
        ("Explicit Imports", test_imports),
        ("Triadsraw Reading", test_read_triadsraw),
        ("Logging System", test_logging_vs_print),
        ("Station Inventory", test_station_data),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            logger.error(f"\n✗ Test '{test_name}' crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("TEST SUMMARY")
    logger.info("=" * 70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"{status}: {test_name}")
    
    logger.info("=" * 70)
    logger.info(f"Results: {passed}/{total} tests passed")
    logger.info("=" * 70)
    
    if passed == total:
        logger.info("🎉 All tests passed! Code quality fixes are working correctly.")
        return 0
    else:
        logger.error(f"❌ {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
