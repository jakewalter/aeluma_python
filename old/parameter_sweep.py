import os
import json
import itertools
import subprocess

# Define the parameter grid to test (edit as needed)
param_grid = {
    'celermin': [0.0, 0.05, 0.1, 0.25],
    'celermax': [5.0, 10.0, 100.0],
    'XA': [0, 1, 10],
    'XB': [1000, 20000],
    'Afit': [30, 45, 90],
    'tincoarse': [60, 7200],
    'mincluster': [1, 3],
    'velmin': [0.0, 0.1],
    'velmax': [100, 1000],
    'conscut': [0, 1, 5],
    'xccut': [0.0, 0.1],
    'fcut': [0, 1],
}

# Path to the driver script and data folder (edit as needed)
driver_script = 'AELUMA_multiprocessing_driver2.py'
data_folder = '20200701'  # Example folder, change as needed
seismicflag = 5

# Output file to save results
results_file = 'parameter_sweep_results.json'

# Generate all combinations of parameters (limit to reasonable number for demo)
param_names = list(param_grid.keys())
param_values = [param_grid[k] for k in param_names]
combinations = list(itertools.product(*param_values))

# Limit number of tests for demo (remove or increase for full sweep)
max_tests = 50
combinations = combinations[:max_tests]

results = []

for i, combo in enumerate(combinations):
    params = dict(zip(param_names, combo))
    # Save params to a temporary JSON file
    param_json = f'params_{i}.json'
    with open(param_json, 'w') as f:
        json.dump(params, f)
    # Build command to run the driver script with these params
    cmd = [
        'python3', driver_script,
        '--seismicflag', str(seismicflag),
        '--project_folder', '.',
        '--overwrite',
        '--makeplots',
    ]
    # Add analysis_params override via environment variable or file (if supported)
    # For now, assume the script can read params from a file or env var
    os.environ['AELUMA_ANALYSIS_PARAMS'] = param_json
    print(f'Running test {i+1}/{len(combinations)}: {params}')
    try:
        output = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=600).decode()
        # Parse output for detection count
        det_count = None
        for line in output.splitlines():
            if 'Initial detections:' in line:
                try:
                    det_count = int(line.split('Initial detections:')[1].strip())
                except:
                    det_count = None
        results.append({'params': params, 'detections': det_count, 'output': output})
    except Exception as e:
        results.append({'params': params, 'detections': None, 'error': str(e)})
    finally:
        os.remove(param_json)

# Save all results
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f'Parameter sweep complete. Results saved to {results_file}')
