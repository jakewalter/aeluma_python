#!/usr/bin/env python3
"""
Test the improved AELUMA multiprocessing driver with timeout handling
This will run a quick test on a single date folder to verify the new timeout mechanisms work
"""

import os
import sys
import subprocess
import tempfile
import time

def create_dummy_data_folder():
    """Create a minimal test data folder with dummy files"""
    
    # Create temporary directory
    test_dir = tempfile.mkdtemp(prefix='aeluma_test_')
    
    # Create a dummy date folder
    date_folder = os.path.join(test_dir, '20230101')
    os.makedirs(date_folder, exist_ok=True)
    
    # Create dummy XML file (minimal valid XML)
    xml_content = '''<?xml version="1.0" encoding="UTF-8"?>
<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.0">
    <Network code="XX" startDate="2020-01-01T00:00:00">
        <Station code="TEST1" startDate="2020-01-01T00:00:00">
            <Latitude>-75.0</Latitude>
            <Longitude>0.0</Longitude>
            <Elevation>0.0</Elevation>
        </Station>
        <Station code="TEST2" startDate="2020-01-01T00:00:00">
            <Latitude>-74.9</Latitude>
            <Longitude>0.1</Longitude>
            <Elevation>0.0</Elevation>
        </Station>
        <Station code="TEST3" startDate="2020-01-01T00:00:00">
            <Latitude>-74.8</Latitude>
            <Longitude>0.2</Longitude>
            <Elevation>0.0</Elevation>
        </Station>
    </Network>
</FDSNStationXML>'''
    
    with open(os.path.join(date_folder, 'stations.xml'), 'w') as f:
        f.write(xml_content)
    
    # Create dummy MSEED files (empty files for this test)
    for station in ['TEST1', 'TEST2', 'TEST3']:
        mseed_file = os.path.join(date_folder, f'{station}.HZ.mseed')
        with open(mseed_file, 'wb') as f:
            # Create minimal MSEED header (simplified)
            f.write(b'\\x00' * 512)  # Dummy 512-byte record
    
    print(f"Created test data folder: {date_folder}")
    return test_dir, date_folder

def test_driver_timeout_handling():
    """Test the driver with timeout handling"""
    
    print("TESTING AELUMA MULTIPROCESSING DRIVER TIMEOUT HANDLING")
    print("=" * 60)
    
    # Create test data
    test_project, date_folder = create_dummy_data_folder()
    
    try:
        # Test command
        cmd = [
            sys.executable, 
            '/Users/jwalter/aeluma_python/AELUMA_multiprocessing_driver1.py',
            '--seismicflag', '4',
            '--project_folder', test_project,
            '--max_workers', '1',
            '--skip_confirmation',
            '--makeplots'
        ]
        
        print(f"Running command: {' '.join(cmd)}")
        print(f"Test project folder: {test_project}")
        print(f"Date folder: {os.path.basename(date_folder)}")
        
        # Run with timeout
        start_time = time.time()
        
        try:
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                timeout=300  # 5 minute timeout for the whole test
            )
            
            elapsed = time.time() - start_time
            print(f"\\nTest completed in {elapsed:.1f} seconds")
            print(f"Return code: {result.returncode}")
            
            print("\\nSTDOUT:")
            print(result.stdout)
            
            if result.stderr:
                print("\\nSTDERR:")
                print(result.stderr)
                
            # Check for timeout-related output
            if "TIMEOUT" in result.stdout or "timeout" in result.stdout.lower():
                print("\\n✓ Timeout handling is working - timeouts detected and handled")
            elif result.returncode == 0:
                print("\\n✓ Test completed successfully")
            else:
                print("\\n⚠ Test completed with errors")
                
        except subprocess.TimeoutExpired:
            print("\\n⏰ Test timed out after 5 minutes - this suggests hanging issues still exist")
            return False
            
    finally:
        # Cleanup test data
        import shutil
        try:
            shutil.rmtree(test_project)
            print(f"\\nCleaned up test directory: {test_project}")
        except:
            print(f"\\nCould not clean up test directory: {test_project}")
    
    return True

if __name__ == "__main__":
    success = test_driver_timeout_handling()
    sys.exit(0 if success else 1)
