#!/bin/bash
# Backup existing output files and rerun Driver2 for 20210309 with flag5

cd /Users/jwalter/aeluma_python

# Create backup with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BACKUP_DIR="20210309/backup_before_rerun_${TIMESTAMP}"
mkdir -p "${BACKUP_DIR}"

echo "Backing up existing outputs to ${BACKUP_DIR}..."
for file in SourceLocs_20210309_flag5.txt StationLocs_20210309_flag5.txt CoarseLocations_20210309_flag5.txt; do
    if [ -f "20210309/${file}" ]; then
        cp "20210309/${file}" "${BACKUP_DIR}/"
        echo "  Backed up: ${file}"
    fi
done

echo ""
echo "Running Driver2 with current (sanitized) code..."
echo "Command: python AELUMA_multiprocessing_driver2.py --seismicflag 5 --project_folder /Users/jwalter/aeluma_python --makeplots"
echo ""

python AELUMA_multiprocessing_driver2.py \
    --seismicflag 5 \
    --project_folder /Users/jwalter/aeluma_python \
    --makeplots \
    --overwrite

echo ""
echo "Driver2 completed. Check output files:"
echo "  20210309/SourceLocs_20210309_flag5.txt"
echo "  20210309/StationLocs_20210309_flag5.txt"
echo "  20210309/CoarseLocations_20210309_flag5.txt"
