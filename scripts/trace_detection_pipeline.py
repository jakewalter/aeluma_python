#!/usr/bin/env python3
"""
Trace exactly how detections flow through the Driver2 pipeline to understand
why read_rawTriads shows 1388 vs 35 but SourceLocs are identical.
"""
import sys
import numpy as np

# The key question: Does Driver2 re-read the triadsraw file AGAIN with its own logic?
# Or does it use the detectv from read_rawTriads?

print("DETECTION PIPELINE TRACING")
print("=" * 80)

# Check what read_rawTriads returned for old vs new
old_npz = '20210309/detectv_compare_20210309_flag5_old.npz'
cur_npz = '20210309/detectv_compare_20210309_flag5_current.npz'

old = np.load(old_npz)
cur = np.load(cur_npz)

print(f"\n1. read_rawTriads OUTPUT (what dump_detectv_compare.py captured):")
print(f"   Old reader: {old['detectv'].shape[1]} detections from {len(old['indtri'])} triads")
print(f"   Current reader: {cur['detectv'].shape[1]} detections from {len(cur['indtri'])} triads")

# Now check what's in the actual SourceLocs
print(f"\n2. SOURCELOCS OUTPUT (final Driver2 result):")
with open('20210309/SourceLocs_20210309_flag5.txt') as f:
    lines = [l for l in f if not l.startswith(' ') and l.strip()]
    print(f"   {len(lines)} events found")
    for line in lines:
        parts = line.split()
        if len(parts) >= 14:
            ntri = int(parts[12])
            print(f"   Event ID {parts[0]}: {ntri} detections")

total_sourcelocs = 1291 + 78
print(f"   Total detections in events: {total_sourcelocs}")

print(f"\n3. THE MYSTERY:")
print(f"   - read_rawTriads (old) returned 1388 detections")
print(f"   - SourceLocs shows 1369 detections (1291 + 78)")
print(f"   - Missing: {1388 - total_sourcelocs} detections")
print(f"   - This suggests Driver2 did QC filtering: removed {1388 - total_sourcelocs} bad detections")

print(f"\n   - read_rawTriads (current) returned 35 detections")
print(f"   - SourceLocs STILL shows 1369 detections")
print(f"   - This is IMPOSSIBLE unless Driver2 re-reads the binary file!")

print(f"\n4. HYPOTHESIS:")
print(f"   Driver2 might be calling read_rawTriads AGAIN internally, NOT using")
print(f"   the detectv from the comparison script. Let's check if Driver2 was")
print(f"   actually run with OLD vs NEW code...")

print(f"\n5. CRITICAL QUESTION:")
print(f"   When was SourceLocs_20210309_flag5.txt last generated?")
print(f"   Was it generated with OLD code or NEW code?")

import os
import time
stat_current = os.stat('20210309/SourceLocs_20210309_flag5.txt')
stat_backup = os.stat('20210309/backup_flag5_20251119_1345/SourceLocs_20210309_flag5.txt')

print(f"\n   Current SourceLocs: {time.ctime(stat_current.st_mtime)}")
print(f"   Backup SourceLocs: {time.ctime(stat_backup.st_mtime)}")

# Check if they're actually different
with open('20210309/SourceLocs_20210309_flag5.txt') as f:
    current_content = f.read()
with open('20210309/backup_flag5_20251119_1345/SourceLocs_20210309_flag5.txt') as f:
    backup_content = f.read()

print(f"\n   Files are identical: {current_content == backup_content}")

if current_content == backup_content:
    print(f"\n   CONCLUSION: The current SourceLocs is the BACKUP (old code output)!")
    print(f"   Driver2 has NOT been re-run with the new sanitized read_rawTriads.")
    print(f"   We need to run Driver2 with the NEW code to see if events are lost.")
