#!/usr/bin/env python3
"""
Dump detectv produced by old and current read_rawTriads implementations for comparison.

Usage:
  python scripts/dump_detectv_compare.py /path/to/triadsraw_20210309_flag5.out /path/to/output_prefix

Outputs:
  <prefix>_current.npz  -- saved arrays from current read
  <prefix>_old.npz      -- saved arrays from old read (taken from old/lib)

Prints comparison summary.
"""
import sys
import os
import numpy as np
import importlib.util
from importlib.machinery import SourceFileLoader

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python scripts/dump_detectv_compare.py path/to/triadsraw.out output_prefix")
        sys.exit(1)

    triads_file = sys.argv[1]
    prefix = sys.argv[2]

    if not os.path.exists(triads_file):
        print(f"File not found: {triads_file}")
        sys.exit(1)

    # Ensure project root is importable and set up a package module for lib so relative imports inside
    # the modules work correctly
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    import types
    lib_pkg_name = 'lib'
    lib_pkg = types.ModuleType(lib_pkg_name)
    lib_pkg.__path__ = [os.path.join(repo_root, 'lib')]
    sys.modules[lib_pkg_name] = lib_pkg

    try:
        import importlib
        curr_reader = importlib.import_module('lib.read_rawTriads_simple')
    except Exception as e:
        # Fallback: load from path directly
        curr_path = os.path.join(repo_root, 'lib', 'read_rawTriads_simple.py')
        if not os.path.exists(curr_path):
            print(f"Current reader not found at {curr_path}: {e}")
            raise
        spec = importlib.util.spec_from_file_location('lib.read_rawTriads_simple', curr_path)
        curr_reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(curr_reader)

    # Load old read_rawTriads from old/lib/read_rawTriads_simple.py
    old_mod_path = os.path.join(repo_root, 'old', 'lib', 'read_rawTriads_simple.py')
    if not os.path.exists(old_mod_path):
        # Try relative to workspace root
        old_mod_path = os.path.abspath(os.path.join(os.getcwd(), 'old', 'lib', 'read_rawTriads_simple.py'))

    if not os.path.exists(old_mod_path):
        print(f"Old reader not found at {old_mod_path}")
        sys.exit(1)

    # Create 'old' package and 'old.lib' subpackage in sys.modules to allow relative imports
    old_pkg_name = 'old'
    old_pkg = types.ModuleType(old_pkg_name)
    old_pkg.__path__ = [os.path.join(repo_root, 'old')]
    sys.modules[old_pkg_name] = old_pkg
    old_lib_pkg_name = 'old.lib'
    old_lib_pkg = types.ModuleType(old_lib_pkg_name)
    old_lib_pkg.__path__ = [os.path.join(repo_root, 'old', 'lib')]
    sys.modules[old_lib_pkg_name] = old_lib_pkg

    # Import the old module via the package name so relative imports work
    try:
        old_mod = importlib.import_module('old.lib.read_rawTriads_simple')
    except Exception as e:
        old_spec = importlib.util.spec_from_file_location('old.lib.read_rawTriads_simple', old_mod_path)
        old_mod = importlib.util.module_from_spec(old_spec)
        old_spec.loader.exec_module(old_mod)

    # Call functions and save outputs
    # Provide minimal parameters: xccut, fcut, Tconscut, vphmin, vphmax, Afit, hr1, hr2
    params = dict(xccut=0.0, fcut=0, Tconscut=0, vphmin=0.0, vphmax=100.0, Afit=30.0, hr1=0.0, hr2=24.0)

    print(f"Reading using current read_rawTriads_simple...")
    with open(triads_file, 'rb') as fid:
        detectv_c, stalats_c, stalons_c, indtri_c, ntri_c = curr_reader.read_rawTriads(fid, **params)

    np.savez_compressed(f"{prefix}_current.npz", detectv=detectv_c, stalats=stalats_c, stalons=stalons_c, indtri=indtri_c, ntri=ntri_c)
    print(f"Saved: {prefix}_current.npz  (ntri={ntri_c}, detectv shape={None if detectv_c is None else (getattr(detectv_c, 'shape', None))})")

    print(f"Reading using old read_rawTriads_simple...")
    # The signature of old function may be the same; try call accordingly
    with open(triads_file, 'rb') as fid:
        try:
            detectv_o, stalats_o, stalons_o, indtri_o, ntri_o = old_mod.read_rawTriads(fid, **params)
        except TypeError:
            # Older function may have a different parameter order; assume (fid, xccut, fcut, Tconscut, vphmin, vphmax, Afit, hr1, hr2)
            detectv_o, stalats_o, stalons_o, indtri_o, ntri_o = old_mod.read_rawTriads(fid, params['xccut'], params['fcut'], params['Tconscut'], params['vphmin'], params['vphmax'], params['Afit'], params['hr1'], params['hr2'])

    np.savez_compressed(f"{prefix}_old.npz", detectv=detectv_o, stalats=stalats_o, stalons=stalons_o, indtri=indtri_o, ntri=ntri_o)
    print(f"Saved: {prefix}_old.npz  (ntri={ntri_o}, detectv shape={None if detectv_o is None else (getattr(detectv_o, 'shape', None))})")

    # Summary comparison
    def arr_summary(name, arr):
        if arr is None:
            return f"{name}: None"
        arr = np.asarray(arr)
        return f"{name}: shape={arr.shape}, dtype={arr.dtype}, min={np.min(arr) if arr.size>0 else None}, max={np.max(arr) if arr.size>0 else None}"

    print("\n--- SUMMARY ---")
    print(f"Current triad count: {ntri_c}")
    print(f"Old triad count: {ntri_o}")
    print(arr_summary('current detectv', detectv_c))
    print(arr_summary('old detectv', detectv_o))

    # Basic diff counts
    if detectv_c is not None and detectv_o is not None:
        arr_c = np.asarray(detectv_c)
        arr_o = np.asarray(detectv_o)
        try:
            equal = np.array_equal(arr_c, arr_o)
            print(f"Array equal: {equal}")
            # Compute numerical diff stats if shapes match
            if arr_c.shape == arr_o.shape:
                diff = arr_c - arr_o
                print(f"diff: min={np.min(diff):.6g}, max={np.max(diff):.6g}, mean={np.mean(diff):.6g}")
            else:
                print(f"Different shapes: current {arr_c.shape} vs old {arr_o.shape}")
        except Exception as e:
            print(f"Comparison failed: {e}")

    print("Done.")
