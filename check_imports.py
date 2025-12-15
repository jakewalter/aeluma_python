"""Lightweight import checker for core AELUMA dependencies.
Usage: python check_imports.py
"""

modules = [
    'numpy', 'scipy', 'pandas', 'matplotlib', 'obspy', 'cartopy', 'pyproj', 'geopy', 'PIL'
]

missing = []
for m in modules:
    try:
        __import__(m)
    except Exception as e:
        missing.append((m, str(e)))

if not missing:
    print('All core modules import successfully.')
else:
    print('Missing or failing imports:')
    for m, err in missing:
        print(f' - {m}: {err}')
    print('\nInstall required dependencies (conda recommended):')
    print('  conda env create -f environment.yml')
    print('or: pip install -r requirements.txt')
