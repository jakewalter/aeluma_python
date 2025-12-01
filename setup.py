import setuptools
from pathlib import Path

README = Path(__file__).parent.joinpath('README.md').read_text(encoding='utf-8') if Path(__file__).parent.joinpath('README.md').exists() else ''

setuptools.setup(
    name='aeluma_python',
    version='0.1.0',
    description='AELUMA seismic detection and beamforming tools',
    long_description=README,
    long_description_content_type='text/markdown',
    url='https://github.com/yourorg/aeluma_python',
    author='AELUMA Contributors',
    packages=setuptools.find_packages(exclude=('tests', 'old')),
    include_package_data=True,
    python_requires='>=3.8',
    install_requires=[
        'numpy',
        'scipy',
        'obspy',
        'pandas',
        'matplotlib',
        'cartopy',
        'pyproj'
    ],
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
)
