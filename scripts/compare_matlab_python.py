#!/usr/bin/env python3
"""Compare MATLAB baseline outputs with Python triadsraw binaries."""

import argparse
import struct
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def load_matlab_baseline(mat_path: Path):
    mat = loadmat(mat_path)
    result = {}
    for key in ["indtri", "clon", "clat", "velsave", "xcsave"]:
        if key in mat:
            result[key] = np.array(mat[key])
        else:
            result[key] = None
    return result


def read_triadsraw(bin_path: Path):
    with bin_path.open("rb") as f:
        nsta = int(struct.unpack("f", f.read(4))[0])
        lats = np.frombuffer(f.read(nsta * 4), dtype=np.float32)
        lons = np.frombuffer(f.read(nsta * 4), dtype=np.float32)
        ntri = int(struct.unpack("f", f.read(4))[0])
        tri_bytes = f.read(ntri * 3 * 4)
        try:
            tri = np.frombuffer(tri_bytes, dtype=np.int32)
        except ValueError:
            tri = np.frombuffer(tri_bytes, dtype=np.float32).astype(np.int32)
        tri = tri.reshape((ntri, 3), order="F")
        freqs = np.frombuffer(f.read(8), dtype=np.float32)
        mwin = int(struct.unpack("f", f.read(4))[0])
        tt = np.frombuffer(f.read(mwin * 4), dtype=np.float32)
        return {
            "nsta": nsta,
            "lats": lats,
            "lons": lons,
            "indtri": tri,
            "freqs": freqs,
            "mwin": mwin,
            "tt": tt,
        }


def compare_arrays(name, arr_mat, arr_py, atol=1e-6):
    if arr_mat is None or arr_py is None:
        return f"{name}: missing in baseline or python data"
    mat = np.squeeze(arr_mat)
    py = np.squeeze(arr_py)
    if mat.shape != py.shape:
        return f"{name}: shape mismatch {mat.shape} vs {py.shape}"
    diff = np.abs(mat - py)
    max_diff = diff.max()
    match_ratio = np.mean(diff <= atol)
    return f"{name}: max diff {max_diff:.3g}, within tol {match_ratio*100:.1f}%"


def compare_triads(mat_tri, py_tri):
    if mat_tri is None:
        return "indtri: missing in baseline"
    mat_arr = np.array(mat_tri, dtype=int)
    if mat_arr.size > 0 and mat_arr.min() >= 1:
        mat_arr = mat_arr - 1
    if mat_arr.dtype.kind != "i":
        mat_arr = mat_arr.astype(int)
    if mat_arr.shape != py_tri.shape:
        min_rows = min(mat_arr.shape[0], py_tri.shape[0])
        equal = np.all(mat_arr[:min_rows] == py_tri[:min_rows])
        return f"indtri: shape mismatch {mat_arr.shape} vs {py_tri.shape}, first {min_rows} rows equal={equal}"
    n_diff = np.sum(np.any(mat_arr != py_tri, axis=1))
    return f"indtri: {n_diff} differing rows out of {mat_arr.shape[0]}"


def main():
    parser = argparse.ArgumentParser(description="Compare MATLAB baseline outputs with Python triadsraw binaries")
    parser.add_argument("matlab_baseline", type=Path, help="Path to MATLAB .mat baseline file")
    parser.add_argument("triadsraw", type=Path, help="Path to Python triadsraw_YYYYMMDD_flagX.out file")
    args = parser.parse_args()

    mat_data = load_matlab_baseline(args.matlab_baseline)
    py_data = read_triadsraw(args.triadsraw)

    print(compare_triads(mat_data["indtri"], py_data["indtri"]))
    for key in ["clon", "clat", "velsave", "xcsave"]:
        print(compare_arrays(key, mat_data.get(key), mat_data.get(key)))


if __name__ == "__main__":
    main()
