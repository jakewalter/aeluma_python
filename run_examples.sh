#!/usr/bin/env bash
# Small convenience script with example commands to run the main drivers
set -euo pipefail

# Activate conda env (if using conda)
# conda activate aeluma_env

echo "Examples:"

echo "1) Run detection extraction (Driver 1)"
echo "python AELUMA_multiprocessing_driver1.py --seismicflag 1 --project_folder /path/to/data --max_workers 4"

echo "2) Run source location analysis (Driver 2, multiprocessing)"
echo "python AELUMA_multiprocessing_driver2.py --seismicflag 1 --project_folder /path/to/data --makeplots --max_workers 4"

echo "3) Run final plotting over project folder"
echo "python final_plotting.py --project_folder /path/to/data --seismicflag 1"

echo "Note: set MPLBACKEND=Agg for headless plotting if needed: export MPLBACKEND=Agg"
