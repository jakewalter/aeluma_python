# AELUMA Multiprocessing Driver: Linux Server Hang Fixes

## Issue Summary
The AELUMA multiprocessing drivers were freezing/hanging on Linux servers, particularly after plotting or during/after binary file validation. The hanging appeared to be related to multiprocessing job management rather than plotting issues.

## Root Causes Identified
1. **Infinite blocking in job.get()** - No timeout on async job retrieval
2. **Binary file validation hangs** - Large file I/O operations without timeout protection  
3. **Worker process hangs** - No process-level timeouts for long-running operations
4. **Beamforming loop stalls** - Long-running computations without progress indicators
5. **Memory issues with large matrices** - Reading large binary matrices in single operations
6. **Insufficient error handling** - Exceptions in workers could cause silent hangs

## Fixes Implemented

### 1. Worker-Level Timeouts (Signal-Based)
```python
# Added to process_single_date()
signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(7200)  # 2 hour timeout per worker
```
- **Purpose**: Prevent individual worker processes from hanging indefinitely
- **Mechanism**: Unix SIGALRM signal with custom timeout handler
- **Timeout**: 2 hours per worker process (configurable)
- **Cleanup**: Always clears alarm in finally blocks

### 2. Job-Level Timeouts in Main Process
```python
# Enhanced job.get() with timeout
result = job.get(timeout=7200)  # 2 hour timeout
```
- **Purpose**: Prevent main process from waiting indefinitely for hung workers
- **Mechanism**: multiprocessing.TimeoutError exception handling
- **Timeout**: 2 hours (matching worker timeout)
- **Recovery**: Jobs that timeout are marked as failed and processing continues

### 3. Binary File Validation Timeouts
```python
# Added to validate_binary_file()
signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(600)  # 10 minute timeout
```
- **Purpose**: Prevent hanging during binary file reading/validation
- **Mechanism**: Signal-based timeout with chunked reading
- **Timeout**: 10 minutes for validation operations
- **Chunked Reading**: Large matrices read in 1MB chunks to prevent memory issues

### 4. Chunked File I/O for Large Matrices
```python
chunk_size = min(matrix_size, 1024 * 1024)  # 1MB chunks
while bytes_read < matrix_size:
    matrix_chunk = fid.read(read_size)
    # Process chunk...
```
- **Purpose**: Prevent memory exhaustion and I/O hanging on large files
- **Mechanism**: Read large binary matrices in manageable chunks
- **Chunk Size**: 1MB maximum per read operation
- **Progress**: Reports progress for matrices > 1MB

### 5. Enhanced Progress Reporting
```python
# Beamforming progress
if ntri > 10 and jtri % max(1, ntri // 10) == 0:
    progress = (jtri / ntri) * 100
    print(f"[INFO] Beamforming progress: {progress:.1f}%", flush=True)
```
- **Purpose**: Monitor long-running operations and detect stalls
- **Locations**: Beamforming loops, file validation, matrix reading
- **Output**: Periodic progress updates with sys.stdout.flush()

### 6. Robust Process Pool Management
```python
pool = None
try:
    pool = mp.Pool(processes=max_workers)
    # ... processing ...
finally:
    if pool is not None:
        pool.close()
        pool.join()
```
- **Purpose**: Ensure proper cleanup of worker processes
- **Mechanism**: Explicit pool management with try/finally
- **Cleanup**: Always close and join pool, even on exceptions

### 7. Enhanced Error Handling and Logging
- **Flush all output**: Added `flush=True` to all print statements
- **Worker identification**: Include PID in worker log messages
- **Processing time tracking**: Report time taken for each job
- **Exception categorization**: Distinguish timeout vs other errors

## Testing and Validation

### Test Scripts Created
1. **test_multiprocessing_timeout.py** - Basic timeout mechanism validation
2. **test_timeout_handling.py** - Full driver test with dummy data

### Expected Behavior
- **Normal operation**: Jobs complete within timeout limits
- **Hung workers**: Detected and terminated after 2 hours
- **Large files**: Read successfully with progress reporting
- **Memory issues**: Prevented by chunked I/O
- **Server stability**: No zombie processes or resource leaks

## Configuration Options

### Timeout Values (configurable)
- **Worker timeout**: 7200 seconds (2 hours)
- **Job timeout**: 7200 seconds (2 hours) 
- **Validation timeout**: 600 seconds (10 minutes)
- **Chunk size**: 1MB for large matrix reading

### Debug Output Levels
- **[MAIN]**: Main process operations
- **[WORKER]**: Worker process operations  
- **[VALIDATE]**: File validation operations
- **[INFO]**: General progress information
- **[DEBUG]**: Detailed debugging information

## Deployment Notes

### Linux Server Compatibility
- Uses Unix signals (SIGALRM) - Linux/Unix only
- Requires no additional dependencies
- Compatible with headless/non-interactive environments
- Handles NFS/network file system delays

### Performance Impact
- **Minimal overhead**: Timeout mechanisms have negligible performance cost
- **Better resource usage**: Prevents resource accumulation from hung processes
- **Improved monitoring**: Progress output helps with debugging
- **Graceful degradation**: Failed jobs don't affect other jobs

## Monitoring and Diagnostics

### Log Messages to Watch For
- `⏰ TIMEOUT` - Job or worker timeouts (investigate cause)
- `[VALIDATE] Validation timed out` - File I/O issues
- `[WORKER] Starting work` - Worker process start
- `Beamforming progress: X%` - Processing progress
- `Worker pool closed` - Clean shutdown

### Troubleshooting
1. **Still hanging**: Check system resources (memory, disk I/O)
2. **Frequent timeouts**: Increase timeout values or reduce max_workers
3. **Memory errors**: Reduce chunk_size for file operations
4. **Slow I/O**: Check network file system performance

## Files Modified
- `AELUMA_multiprocessing_driver1.py` - Main driver with all improvements
- `test_multiprocessing_timeout.py` - Basic timeout testing
- `test_timeout_handling.py` - Full integration test
- `NON_INTERACTIVE_SERVER_FIXES.md` - This documentation

## Backward Compatibility
All changes are backward compatible. Existing command-line arguments and functionality remain unchanged. The improvements add robustness without changing the API.
