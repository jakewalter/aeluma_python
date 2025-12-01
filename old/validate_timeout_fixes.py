#!/usr/bin/env python3
"""
Validation script to check the timeout fixes in AELUMA multiprocessing driver
"""

import os
import re
import sys

def check_timeout_implementations():
    """Check that all timeout mechanisms are properly implemented"""
    
    driver_path = '/Users/jwalter/aeluma_python/AELUMA_multiprocessing_driver1.py'
    
    if not os.path.exists(driver_path):
        print(f"❌ Driver file not found: {driver_path}")
        return False
    
    with open(driver_path, 'r') as f:
        content = f.read()
    
    checks = [
        # Worker-level timeout
        ("Worker timeout signal setup", r"signal\.signal\(signal\.SIGALRM.*timeout_handler\)"),
        ("Worker timeout alarm", r"signal\.alarm\(7200\)"),
        ("Worker timeout exception", r"except WorkerTimeoutError:"),
        
        # Job-level timeout  
        ("Job timeout in get()", r"job\.get\(timeout=timeout_seconds\)"),
        ("Job timeout exception", r"except mp\.TimeoutError:"),
        
        # Validation timeout
        ("Validation timeout setup", r"ValidationTimeoutError"),
        ("Validation timeout alarm", r"signal\.alarm\(600\)"),
        
        # Chunked reading
        ("Chunked file reading", r"chunk_size = min\(matrix_size"),
        ("Progress reporting", r"Beamforming progress:"),
        
        # Process management
        ("Pool cleanup", r"pool\.close\(\)"),
        ("Pool join", r"pool\.join\(\)"),
        
        # Output flushing
        ("Flushed output", r"flush=True"),
    ]
    
    print("TIMEOUT MECHANISM VALIDATION")
    print("=" * 50)
    
    all_passed = True
    for check_name, pattern in checks:
        if re.search(pattern, content):
            print(f"✅ {check_name}")
        else:
            print(f"❌ {check_name} - MISSING")
            all_passed = False
    
    # Additional checks
    print(f"\nFile size: {len(content)} characters")
    
    # Count key timeout-related lines
    timeout_lines = len(re.findall(r"timeout|TIMEOUT|alarm|signal", content, re.IGNORECASE))
    print(f"Timeout-related lines: {timeout_lines}")
    
    flush_lines = len(re.findall(r"flush=True", content))
    print(f"Explicit flush calls: {flush_lines}")
    
    return all_passed

def check_dependencies():
    """Check that required modules can be imported"""
    
    print(f"\nDEPENDENCY CHECK")
    print("=" * 50)
    
    modules = [
        "signal",
        "multiprocessing", 
        "time",
        "struct",
        "numpy",
        # Skip obspy as it might not be available in test environment
    ]
    
    all_available = True
    for module in modules:
        try:
            __import__(module)
            print(f"✅ {module}")
        except ImportError:
            print(f"❌ {module} - NOT AVAILABLE")
            all_available = False
    
    return all_available

if __name__ == "__main__":
    print("AELUMA MULTIPROCESSING DRIVER VALIDATION")
    print("=" * 60)
    
    timeout_ok = check_timeout_implementations()
    deps_ok = check_dependencies()
    
    print(f"\nVALIDATION SUMMARY")
    print("=" * 50)
    print(f"Timeout mechanisms: {'✅ PASS' if timeout_ok else '❌ FAIL'}")
    print(f"Dependencies: {'✅ PASS' if deps_ok else '❌ FAIL'}")
    
    if timeout_ok and deps_ok:
        print(f"\n🎉 All validation checks PASSED!")
        print(f"The driver should now be resistant to hanging on Linux servers.")
        sys.exit(0)
    else:
        print(f"\n⚠️  Some validation checks FAILED!")
        print(f"Please review the implementation.")
        sys.exit(1)
