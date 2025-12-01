import numpy as np

def write_indtri_to_fileobj(fileobj, indtri, one_based=True, dtype=np.int32, order='F'):
    """Write triad index array to an open file-like object.

    - indtri: numpy array shape (ntri, 3) (0-based indices expected)
    - one_based: if True, writes indices + 1 (MATLAB style)
    - dtype: target integer dtype to write (default: np.int32)
    - order: write order ('F' to preserve MATLAB/Fortran column-major semantics)

    This helper centralizes integer-writing logic so writers don't accidentally
    emit float32 and cause later rounding corruption.
    """
    arr = np.asarray(indtri, dtype=int)
    if one_based:
        arr_to_write = (arr + 1).astype(dtype)
    else:
        arr_to_write = arr.astype(dtype)

    # Ensure Fortran order bytes are written to match MATLAB's column-major layout
    fileobj.write(np.asarray(arr_to_write, dtype=dtype).tobytes(order=order))

def read_indtri_from_bytes(blob, ntri, dtype=np.int32, order='F'):
    """Read triad index block from raw bytes and return as (ntri,3) numpy array.

    Expects integers in specified dtype and Fortran ordering if appropriate.
    """
    arr = np.frombuffer(blob, dtype=dtype)
    if arr.size != ntri * 3:
        raise ValueError(f"Unexpected length for triad block: got {arr.size}, expected {ntri*3}")
    return arr.reshape((ntri, 3), order=order)
