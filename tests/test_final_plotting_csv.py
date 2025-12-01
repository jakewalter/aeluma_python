import os
import sys
import subprocess
import textwrap


def make_sourcelocs_file(path, fname, rows):
    with open(os.path.join(path, fname), 'w') as fh:
        # Minimal header (we'll skip first line in the reader)
        fh.write('header\n')
        for r in rows:
            # create 13 columns (0..12) where col 6=lat,7=lon,8=emin,9=emaj,10=ang,12=vslow
            tokens = ['0'] * 13
            tokens[6] = f"{r[0]:.6f}"  # lat
            tokens[7] = f"{r[1]:.6f}"  # lon
            tokens[8] = f"{r[2]:.6f}"  # emin
            tokens[9] = f"{r[3]:.6f}"  # emax
            tokens[10] = f"{r[4]:.6f}" # ang
            tokens[12] = f"{r[5]:.6f}" # vslow
            fh.write(' '.join(tokens) + '\n')


def test_final_plotting_writes_aggregated_csv(tmp_path):
    proj = tmp_path
    day = proj / '20220101'
    day.mkdir()

    # two rows; second one almost identical to first (to test dedupe)
    # These need to match the SourceLocs writer layout: lat at token index 5, lon at index 6,
    # EMinAx -> 7, EMajAx -> 8, ElAngl -> 9, Vslow -> 11
    rows = [
        ( -70.123456,  20.654321,  5.0, 10.0, 45.0, 0.2 ),
        ( -70.1234561, 20.6543211, 5.0, 10.0, 45.0, 0.2 ),
    ]
    make_sourcelocs_file(str(day), f"SourceLocs_20220101_flag1.txt", rows)

    # Call the script as a subprocess; allow it to create outputs
    script = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'final_plotting.py'))
    cmd = [sys.executable, script, '--project_folder', str(proj), '--seismicflag', '1', '--no_stations']
    proc = subprocess.run(cmd, capture_output=True, text=True)
    # assert it didn't crash
    assert proc.returncode == 0, f"Script failed: stdout={proc.stdout}\nstderr={proc.stderr}"

    # Check aggregated CSV written
    out_all = proj / 'aggregated_sources_flag1.csv'
    out_unique = proj / 'aggregated_sources_unique_flag1.csv'
    assert out_all.exists(), 'aggregated_sources CSV missing'
    assert out_unique.exists(), 'unique aggregated_sources CSV missing'

    # Read CSV and verify rows
    with open(out_all, 'r') as fh:
        lines = [l.strip() for l in fh.readlines() if l.strip()]
    # 1 header + 2 data rows
    assert len(lines) == 3

    with open(out_unique, 'r') as fh:
        lines_u = [l.strip() for l in fh.readlines() if l.strip()]
    # header + deduped rows (should collapse near-identical rows to 1)
    assert len(lines_u) == 2
