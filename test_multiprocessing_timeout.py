#!/usr/bin/env python3
"""
Test script to check for multiprocessing hangs and implement timeout solutions
"""

import os
import sys
import signal
import multiprocessing as mp
import time
from contextlib import contextmanager

# Add timeout functionality using signals (Unix-only)
class TimeoutError(Exception):
    pass

@contextmanager
def timeout(seconds):
    """Context manager to add timeout to operations"""
    def signal_handler(signum, frame):
        raise TimeoutError(f"Operation timed out after {seconds} seconds")
    
    # Set the signal handler and alarm
    old_handler = signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    
    try:
        yield
    finally:
        # Restore the old signal handler and cancel the alarm
        signal.signal(signal.SIGALRM, old_handler)
        signal.alarm(0)

def test_worker_with_timeout(data):
    """Test worker function that might hang"""
    import numpy as np
    import time
    
    print(f"[WORKER] Starting work on {data}")
    
    try:
        with timeout(30):  # 30 second timeout for worker operations
            # Simulate some work that might hang
            if data == "hang_test":
                print("[WORKER] Simulating hang...")
                time.sleep(60)  # This will trigger timeout
            
            # Normal work
            arr = np.random.random((1000, 1000))
            result = np.sum(arr)
            print(f"[WORKER] Completed work on {data}: {result:.2f}")
            
            return {"status": "SUCCESS", "data": data, "result": result}
            
    except TimeoutError as e:
        print(f"[WORKER] Timeout in worker: {e}")
        return {"status": "TIMEOUT", "data": data, "error": str(e)}
    except Exception as e:
        print(f"[WORKER] Error in worker: {e}")
        return {"status": "ERROR", "data": data, "error": str(e)}

def test_multiprocessing_with_timeouts():
    """Test multiprocessing with proper timeout handling"""
    
    print("Testing multiprocessing with timeout handling...")
    
    # Test data - include one that will hang
    test_data = ["normal1", "normal2", "hang_test", "normal3"]
    
    # Create process pool
    with mp.Pool(processes=2) as pool:
        print(f"Created pool with 2 processes")
        
        # Submit jobs
        jobs = []
        for data in test_data:
            job = pool.apply_async(test_worker_with_timeout, (data,))
            jobs.append((data, job))
            print(f"Submitted job for {data}")
        
        # Collect results with timeout
        results = []
        for data, job in jobs:
            try:
                print(f"Waiting for {data}...")
                result = job.get(timeout=45)  # 45 second timeout for job.get()
                results.append(result)
                print(f"✓ {data}: {result['status']}")
            except mp.TimeoutError:
                print(f"⏰ {data}: Job timeout (45s)")
                results.append({"status": "JOB_TIMEOUT", "data": data})
                # Don't try to terminate here, let it finish or timeout naturally
            except Exception as e:
                print(f"✗ {data}: Unexpected error - {e}")
                results.append({"status": "ERROR", "data": data, "error": str(e)})
    
    print("\nResults:")
    for result in results:
        print(f"  {result['data']}: {result['status']}")

if __name__ == "__main__":
    test_multiprocessing_with_timeouts()
