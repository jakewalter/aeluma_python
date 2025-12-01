import subprocess
import os


def test_plot_best_event_skips_degenerate_triads():
    # Known problematic date in dataset with many degenerate triads
    date = '20200204'
    flag = '5'
    data_dir = '/scratch2/time/day_volumes'
    out_png = '/tmp/test_plot_best_event_degenerate.png'
    out_csv = '/tmp/test_plot_best_event_degenerate.csv'

    # Remove previous artifacts if present
    for p in (out_png, out_csv):
        try:
            os.remove(p)
        except Exception:
            pass

    cmd = [
        'python3', 'scripts/plot_best_event.py',
        '--date', date, '--flag', flag, '--data-dir', data_dir,
        '--out', out_png, '--out-tri-csv', out_csv
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"plot_best_event failed: {proc.stderr}\n{proc.stdout}"

    # The script should produce the expected output files
    assert os.path.exists(out_png), 'Output PNG not created'
    assert os.path.exists(out_csv), 'Output CSV not created'

    # The stdout should contain a message about skipping degenerate triads
    out = proc.stdout + proc.stderr
    assert 'Skipping degenerate or invalid triad' in out
