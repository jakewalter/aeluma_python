#!/usr/bin/env python3
"""
Test the updated AELUMA multiprocessing driver in headless mode
"""

import os
import sys
import tempfile
import shutil
from datetime import datetime

def create_test_data_folder():
    """Create a minimal test data folder"""
    test_dir = tempfile.mkdtemp(prefix='aeluma_test_')
    
    # Create a YYYYMMDD subfolder
    date_folder = os.path.join(test_dir, '20200218')
    os.makedirs(date_folder)
    
    # Create minimal XML file (placeholder)
    xml_content = '''<?xml version='1.0' encoding='UTF-8'?>
    <FDSNStationXML>
        <Network code="XX">
            <Station code="TEST1" latitude="-75.1" longitude="123.4">
                <Channel code="HHZ" />
            </Station>
            <Station code="TEST2" latitude="-74.8" longitude="125.1">
                <Channel code="HHZ" />
            </Station>
            <Station code="TEST3" latitude="-76.2" longitude="122.8">
                <Channel code="HHZ" />
            </Station>
        </Network>
    </FDSNStationXML>'''
    
    with open(os.path.join(date_folder, 'stations.xml'), 'w') as f:
        f.write(xml_content)
    
    # Create minimal MSEED files (just touch them for the test)
    for station in ['TEST1', 'TEST2', 'TEST3']:
        mseed_file = os.path.join(date_folder, f'{station}.HHZ.mseed')
        with open(mseed_file, 'wb') as f:
            f.write(b'MINIMAL_MSEED_PLACEHOLDER')
    
    print(f"Created test data in: {test_dir}")
    return test_dir

def test_headless_driver():
    """Test the driver in headless mode"""
    print("Testing AELUMA multiprocessing driver in headless mode...")
    
    # Set up environment for headless operation
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['DISPLAY'] = ''
    if 'DISPLAY' in os.environ:
        del os.environ['DISPLAY']
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    
    # Create test data
    test_dir = create_test_data_folder()
    
    try:
        # Import the driver function directly
        from AELUMA_multiprocessing_driver1 import process_single_date
        
        # Test the processing function with plotting enabled
        date_folder = os.path.join(test_dir, '20200218')
        result = process_single_date(
            date_folder_path=date_folder,
            project_folder=test_dir,
            seismicflag=4,
            makeplots=True
        )
        
        print(f"Driver result: {result['status']}")
        if result['status'] == 'SUCCESS':
            print("✅ Driver completed successfully without blocking")
            return True
        else:
            print(f"❌ Driver failed: {result.get('reason', 'Unknown error')}")
            return False
            
    except Exception as e:
        print(f"❌ Driver test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # Cleanup
        shutil.rmtree(test_dir)
        print(f"Cleaned up test directory: {test_dir}")

if __name__ == "__main__":
    success = test_headless_driver()
    if success:
        print("🎉 Headless driver test PASSED")
    else:
        print("💥 Headless driver test FAILED")
        sys.exit(1)
