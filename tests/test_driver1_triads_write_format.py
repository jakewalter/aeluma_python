import os, sys, io
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np

from lib.triad_io import write_indtri_to_fileobj, read_indtri_from_bytes


def test_write_indtri_int32_fortran_order():
    # Create simple triad index array (0-based)
    indtri = np.array([[0, 1, 2], [3, 4, 5]], dtype=int)
    ntri = indtri.shape[0]

    buf = io.BytesIO()
    # Write as one-based int32 in Fortran order
    write_indtri_to_fileobj(buf, indtri, one_based=True, dtype=np.int32, order='F')

    # Read bytes back
    blob = buf.getvalue()

    # Interpret the raw bytes as int32 and verify content length
    arr_int32 = np.frombuffer(blob, dtype=np.int32)
    assert arr_int32.size == ntri * 3

    # Cursor-free reading using helper
    indtri_read = read_indtri_from_bytes(blob, ntri, dtype=np.int32, order='F')

    # Since we wrote one_based=True, values should be original + 1
    np.testing.assert_array_equal(indtri_read, indtri + 1)
