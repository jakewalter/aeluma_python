import os, sys, tempfile
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np

from lib.triad_io import write_indtri_to_fileobj
from lib.read_rawTriads_simple import read_rawTriads


def test_write_read_roundtrip_with_int32_indices():
    # Create a minimal triadsraw binary with int32 triad block and simple matrices
    nsta = 6
    indtri = np.array([[0, 1, 2], [3, 4, 5]], dtype=int)
    ntri = indtri.shape[0]
    mwin = 2

    stalats = np.linspace(-70.0, -70.5, nsta).astype(np.float32)
    stalons = np.linspace(100.0, 100.5, nsta).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix='.out', delete=False) as tmpf:
        fname = tmpf.name
        # Write header
        tmpf.write(np.array([nsta], dtype=np.float32).tobytes())
        tmpf.write(stalats.tobytes())
        tmpf.write(stalons.tobytes())
        tmpf.write(np.array([ntri], dtype=np.float32).tobytes())

        # Write triad indices as one-based int32 in Fortran order
        write_indtri_to_fileobj(tmpf, indtri, one_based=True, dtype=np.int32, order='F')

        # Frequency band
        tmpf.write(np.array([0.1, 1.0], dtype=np.float32).tobytes())

        # mwin and tt
        tmpf.write(np.array([mwin], dtype=np.float32).tobytes())
        tt = np.array([0.0, 1.0], dtype=np.float32)
        tmpf.write(tt.tobytes())

        # Write 8 matrices (ntri x mwin) as float32 in Fortran order
        zero_mat = np.zeros((ntri, mwin), dtype=np.float32)
        for _ in range(8):
            tmpf.write(zero_mat.tobytes(order='F'))

    # Read back using the simple reader which supports integer triad blocks
    with open(fname, 'rb') as fid:
        detectv, r_stalats, r_stalons, r_indtri, r_ntri = read_rawTriads(fid, xccut=0.0, fcut=0.0,
                                                                            Tconscut=1.0, vphmin=0.0, vphmax=100.0,
                                                                            Afit=360.0, hr1=0, hr2=24)

    # Ensure the reader parsed the triad indices and converted to 0-based
    assert r_ntri == ntri
    assert r_indtri is not None
    np.testing.assert_array_equal(r_indtri, indtri)

    # Tear down
    os.remove(fname)
