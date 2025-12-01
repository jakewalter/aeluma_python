"""lib package initializer

Keep this module lightweight to avoid importing heavy submodules at package
import time. Many submodules depend on packages like SciPy which may not be
available in minimal diagnostic environments; importing the submodule
explicitly (e.g. ``from lib.jday import jday``) will load only that module.

This module intentionally avoids eager imports.
"""

__all__ = [
	'read_rawTriads', 'distmatrix', 'maketriads', 'Csetminmax', 'jul2cal',
	'grid_AzRange', 'mfactor', 'beamformer', 'clusterLookm2', 'Count_group2',
	'ep2dat', 'mybandpassw', 'checkLocCode', 'epoch', 'jday', 'grid_Search',
	'smooth', 'flagStragglers', 'myfit2', 'flagLoners', 'clumpiness', 'jdate',
	'triad_taup', 'mccorr', 'Nxcorr'
]

