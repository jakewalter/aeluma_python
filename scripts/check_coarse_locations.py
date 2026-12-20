#!/usr/bin/env python3
"""Diagnostic: check for CoarseLocs files and try parsing them via final_plotting helpers.

Usage: python scripts/check_coarse_locations.py --project_folder /path/to/project --seismicflag 6
"""
import argparse
import os
import glob


def find_coarselocs_files(project_folder, seismicflag):
    # find all CoarseLocs_*_flag{seismicflag}.txt under day folders (8-digit names)
    day_folders = [os.path.join(project_folder, d) for d in os.listdir(project_folder) if os.path.isdir(os.path.join(project_folder, d)) and d.isdigit() and len(d) == 8]
    matches = []
    patterns = [f"CoarseLocs_*_flag{seismicflag}.txt", f"CoarseLocations_*_flag{seismicflag}.txt", f"Coarse_*_flag{seismicflag}.txt"]
    for d in day_folders:
        files = []
        for p in patterns:
            files.extend(glob.glob(os.path.join(d, p)))
        for f in files:
            matches.append(f)
    return sorted(matches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_folder', '-p', required=True)
    parser.add_argument('--seismicflag', '-s', type=int, default=6)
    args = parser.parse_args()

    matches = find_coarselocs_files(args.project_folder, args.seismicflag)
    if not matches:
        print(f"No CoarseLocs_*_flag{args.seismicflag}.txt files found under day folders in {args.project_folder}.")
        print("Possible causes:\n - The stage that generates coarse locations did not run\n - Filenames use a different flag naming scheme\n - Files are present but in a different folder layout\n - Coarse file contents failed to parse (units/format change)")
        return

    print(f"Found {len(matches)} CoarseLocs files (showing up to 10):")
    for f in matches[:10]:
        print('  ', f)
        try:
            with open(f, 'r') as fh:
                lines = [next(fh).rstrip('\n') for _ in range(5)]
            for ln in lines:
                print('     ', ln)
        except Exception as e:
            print('     [Could not read file]', e)

    # Try to import final_plotting and run read_coarse_locations
    try:
        import final_plotting as fp
        day_folders = [os.path.join(args.project_folder, d) for d in os.listdir(args.project_folder) if os.path.isdir(os.path.join(args.project_folder, d)) and d.isdigit() and len(d) == 8]
        print(f"Parsing coarse locations from {len(day_folders)} day folders using final_plotting.read_coarse_locations...")
        coarse = fp.read_coarse_locations(day_folders, args.seismicflag)
        print('Parsed coarse array shape:', getattr(coarse, 'shape', coarse))
        if hasattr(coarse, 'shape') and coarse.size > 0:
            print('Sample parsed coarse rows (up to 5):')
            print(coarse[:5])
    except Exception as e:
        print('Could not import or run final_plotting.read_coarse_locations:', e)

if __name__ == '__main__':
    main()
