# AELUMA: Array Element Location Using Multistation Analysis

A Python-based multiprocessing system for seismic, infrasound, and surface wave detection and source location analysis using station array data.

**Based on the original MATLAB AELUMA package developed by Catherine D. de Groot-Hedlin and Michael A.H. Hedlin at Scripps Institution of Oceanography, University of California San Diego.**

## Overview

AELUMA is a comprehensive signal processing and source location system that analyzes waveform data from seismic/infrasound station arrays to detect and locate various types of signals. This Python implementation provides enhanced multiprocessing capabilities and modern computational optimizations while maintaining the core algorithms and methodology of the original MATLAB version.

The system processes data through two main stages:

1. **Detection Phase** (`AELUMA_multiprocessing_driver1.py`) - Cross-correlation analysis and detection extraction
2. **Analysis Phase** (`AELUMA_multiprocessing_driver2.py`) - Clustering, source location, and event characterization

## Features

- **Multiprocessing Support**: Parallel processing across multiple CPU cores for enhanced performance
- **Multiple Signal Types**: Supports seismic, infrasound, and surface wave detection
- **Robust Error Handling**: Comprehensive timeout and error recovery mechanisms
- **Advanced Visualization**: Geographic projection mapping with error ellipses
- **Python 3.12 Compatible**: Optimized for modern Python environments
- **Headless Operation**: Designed for server deployment without GUI requirements
- **MATLAB Algorithm Preservation**: Maintains the core detection and location algorithms from the original AELUMA package
- **Enhanced Scalability**: Optimized for processing large datasets with improved memory management

## Installation

### Prerequisites

```bash
# Required Python packages
pip install numpy matplotlib cartopy pyproj
```

### Repository Setup

```bash
git clone [repository-url]
cd aeluma_python
```

### Directory Structure

```
aeluma_python/
├── AELUMA_multiprocessing_driver1.py    # Detection extraction
├── AELUMA_multiprocessing_driver2.py    # Source location analysis  
├── lib/                                 # Core processing libraries
│   ├── read_rawTriads_simple.py
│   ├── beamformer.py
│   ├── grid_Search.py
│   └── [other library files]
├── [YYYYMMDD]/                         # Data folders (format: 20200101)
│   ├── [waveform data files]
│   └── [output files]
├── AELUMA_license.txt                   # Original MATLAB package license
├── Jiang_license.txt                    # Additional component license
├── NotesOnCodeAndUsage.pdf             # Original documentation and usage guide
├── README.md                           # This file
└── PARAMETER_REFERENCE.md              # Detailed parameter guide
```

## Signal Types and Parameters

The system supports different signal types through the `seismicflag` parameter:

### AELUMA Driver 1: Detection Extraction

| seismicflag | Signal Type | Frequency Band | Velocity Range | Cross-Correlation | Description |
|-------------|-------------|----------------|----------------|-------------------|-------------|
| **0** | Infrasound | 0.01-8 Hz | 250-8000 m/s | xccut=0.5 | Atmospheric acoustic waves |
| **1** | Seismic | 1-8 Hz | 2000-10000 m/s | xccut=0.4 | Body wave detection (P,S waves) |
| **3** | Surface Wave | 0.02-0.1 Hz | 0.5-20 km/s | xccut=0.3 | Rayleigh/Love waves |
| **4** | Surface Wave (Alt) | 0.02-0.1 Hz | 0.5-20 km/s | xccut=0.3 | Alternative surface wave parameters |
| **5** | Short-Distance High-Freq | 0.08-0.5 Hz | 500-5000 m/s | xccut=0.4 | Short-distance seismic signals (rmin=1 km) |

```mermaid
flowchart TD
    A[Raw Waveform Data] --> B{seismicflag}
    B -->|0| C[Infrasound Processing]
    B -->|1| D[Seismic Processing] 
    B -->|3| E[Surface Wave Processing]
    B -->|4| F[Surface Wave Alt Processing]
    
    C --> C1[0.01-8 Hz Filter<br/>250-8000 m/s<br/>xccut=0.5]
    D --> D1[1-8 Hz Filter<br/>2000-10000 m/s<br/>xccut=0.4]
    E --> E1[0.02-0.1 Hz Filter<br/>0.5-20 km/s<br/>xccut=0.3]
    F --> F1[0.02-0.1 Hz Filter<br/>0.5-20 km/s<br/>xccut=0.3]
    
    C1 --> G[Cross-Correlation Analysis]
    D1 --> G
    E1 --> G  
    F1 --> G
    
    G --> H[Detection Extraction]
    H --> I[triadsraw_YYYYMMDD_flagX.out]
```

### AELUMA Driver 2: Source Location Analysis

| seismicflag | Signal Type | Clustering | Grid Search | Straggler Removal | Min Cluster Size |
|-------------|-------------|------------|-------------|-------------------|------------------|
| **0** | Infrasound | ✓ | Fine (coarsegrid=1) | ✓ | 3 detections |
| **1** | Seismic | ✓ | Coarse (coarsegrid=4) | ✓ | 6 detections |
| **3** | Surface Wave | ✓ | Fine (coarsegrid=1) | ✗ | 3 detections |
| **4** | Surface Wave (Alt) | ✓ | Fine (coarsegrid=1) | ✗ | 3 detections |
| **5** | Short-Distance High-Freq | ✓ | Coarse (coarsegrid=4) | ✓ | 6 detections |

```mermaid
flowchart TD
    A[Detection Files<br/>triadsraw_YYYYMMDD_flagX.out] --> B{seismicflag Analysis}
    
    B -->|0| C[Infrasound Analysis]
    B -->|1| D[Seismic Analysis]
    B -->|3| E[Surface Wave Analysis] 
    B -->|4| F[Surface Wave Alt Analysis]
    
    C --> C1[Remove Stragglers<br/>mincluster=3<br/>celermin=0.25-0.36<br/>Fine Grid Search]
    D --> D1[Remove Stragglers<br/>mincluster=6<br/>celermin=2.5-7.5<br/>Coarse Grid Search]
    E --> E1[No Straggler Removal<br/>mincluster=3<br/>celermin=1.5-5.0<br/>Fine Grid Search]
    F --> F1[No Straggler Removal<br/>mincluster=3<br/>celermin=1.5-5.0<br/>Fine Grid Search]
    
    C1 --> G[Clustering & Refinement]
    D1 --> G
    E1 --> G
    F1 --> G
    
    G --> H[Source Location Files]
    H --> H1[SourceLocs_YYYYMMDD_flagX.txt<br/>StationLocs_YYYYMMDD_flagX.txt<br/>CoarseLocations_YYYYMMDD_flagX.txt]
    
    G --> I[Enhanced Visualization]
    I --> I1[Detection Maps<br/>Error Ellipses<br/>Geographic Projections]
```

## Parameter Details

### Cross-Correlation Thresholds (`xccut`)
- **Higher values** (0.5): More stringent correlation requirement, fewer but higher quality detections
- **Lower values** (0.3): More permissive, captures weaker signals but may include noise

### Velocity Ranges
- **Infrasound**: 250-8000 m/s (atmospheric sound speed variations)
- **Seismic**: 2000-10000 m/s (P-wave and S-wave velocities)  
- **Surface Wave**: 0.5-20 km/s (Rayleigh/Love wave group velocities)

### Grid Search Resolution
- **Coarse Grid** (coarsegrid=4): 0.25° resolution, faster processing for regional sources
- **Fine Grid** (coarsegrid=1): 1° resolution, higher precision for distant sources

### Clustering Parameters
- **Minimum Cluster Size**: Prevents spurious detections from forming events
- **Straggler Removal**: Eliminates isolated detections that don't cluster coherently
- **Celerity Limits**: Physical constraints on propagation velocities

## Usage

### Basic Execution

```bash
# Detection extraction (Driver 1)
python AELUMA_multiprocessing_driver1.py --seismicflag 1 --project_folder /path/to/data

# Source location analysis (Driver 2)  
python AELUMA_multiprocessing_driver2.py --seismicflag 1 --project_folder /path/to/data --makeplots
```

### Command Line Options

#### Driver 1 (Detection Extraction)
```bash
python AELUMA_multiprocessing_driver1.py [OPTIONS]

Options:
  --seismicflag {0,1,3,4,5}     Signal type (default: 4)
  --project_folder PATH       Data directory path
  --max_workers INT           Number of parallel processes
  --timeout_minutes INT       Processing timeout per day
```

#### Driver 2 (Source Location Analysis)
```bash
python AELUMA_multiprocessing_driver2.py [OPTIONS]

Options:
  --seismicflag {0,1,3,4,5}     Signal type (default: 1) 
  --project_folder PATH       Data directory path
  --makeplots                 Generate visualization maps
  --max_workers INT           Number of parallel processes

Note: The non-multiprocessing `AELUMA_driver2.py` also accepts command line flags (preferred) and will fall back to environment variables for backward compatibility. Example usage for `AELUMA_driver2.py`:

```bash
python AELUMA_driver2.py --project-folder /path/to/data --dirname 20131007 --year 2013 --day 280 --seismic-flag 3 --makeplots 1
```
```

### Example Workflow

```bash
# 1. Extract surface wave detections
python AELUMA_multiprocessing_driver1.py \
    --seismicflag 4 \
    --project_folder /data/antarctica_2020 \
    --max_workers 8 \
    --timeout_minutes 30

# 2. Analyze detections and create maps
python AELUMA_multiprocessing_driver2.py \
    --seismicflag 4 \
    --project_folder /data/antarctica_2020 \
    --makeplots \
    --max_workers 4
```

## Output Files

### Detection Files (Driver 1)
- `triadsraw_YYYYMMDD_flagX.out` - Binary detection data

### Analysis Files (Driver 2)
- `SourceLocs_YYYYMMDD_flagX.txt` - Refined source locations with error ellipses
- `StationLocs_YYYYMMDD_flagX.txt` - Station coordinates for each event
- `CoarseLocations_YYYYMMDD_flagX.txt` - Initial clustering results
- `aeluma_detection_map_YYYYMMDD_*.png` - Visualization maps (if --makeplots)

### File Format Examples

#### SourceLocs File Format
```
        ID  Date     HH   MM   SS      Lat       Lon   EMinAx  EMajAx  ElAngl   Azfit   Vslow(s/km)  nTri  nSta minR(km)  Azmths gridFit
      1577836800  20200101    0    0    0   -70.25    15.30    2.150   4.280   45.60   0.0035  12    25    125.50   15.2       0
```

#### Detection Map Features
- **Station locations** (black circles)
- **Triad connections** (blue lines)
- **Triad centroids** (red X markers)
- **Detection points** (colored stars by velocity)
- **Source locations** (red diamonds)
- **Error ellipses** (orange ellipses)
- **Appropriate projections** (Polar Stereographic for polar regions, PlateCarree for mid-latitudes)

## Performance Optimization

### Multiprocessing Configuration
- **CPU cores**: System automatically detects available cores
- **Memory usage**: ~2-4 GB RAM per worker process
- **I/O optimization**: Chunked file reading for large datasets

### Timeout Management
- **Signal-based timeouts**: Prevents hung processes
- **Job-level timeouts**: Configurable per-day processing limits
- **Graceful recovery**: Continues processing if individual days fail

## Troubleshooting

### Common Issues

1. **"No detection files found"**
   ```bash
   # Check if Driver 1 has been run first
   ls /path/to/data/YYYYMMDD/triadsraw_*
   ```

2. **"Cannot access local variable 'ccrs'"**
   - Fixed in current version - ensure cartopy is installed

3. **Timeout errors**
   ```bash
   # Increase timeout for large datasets
   --timeout_minutes 60
   ```

4. **Memory issues**
   ```bash
   # Reduce worker count
   --max_workers 2
   ```

### Environment Variables
```bash
# For headless operation
export MPLBACKEND=Agg
export DISPLAY=""
export CARTOPY_USER_BACKGROUNDS=false
```

## Development Notes

### Python 3.12 Compatibility
- Optimized multiprocessing with default context
- Improved memory management
- Enhanced error handling and recovery

### Recent Improvements
- Fixed variable scoping issues (`ccrs`, `olat_raw`) 
- Added robust timeout handling
- Enhanced geographic projection support
- Improved error ellipse visualization
- **Python Translation**: Complete translation from MATLAB to Python with algorithm preservation
- **Performance Optimization**: Enhanced multiprocessing and memory management
- **Cross-Platform Compatibility**: Works on Linux, macOS, and Windows environments

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create Pull Request

## Preparing to commit and push (quick guide) ✅

When you're ready to create the initial GitHub repository and push this code, here's a minimal sequence of commands to run from the repository root:

```bash
# initialize repo (if not already a git repo)
git init
git add .
git commit -m "Initial import: AELUMA Python translation, drivers, libs, and helper scripts"
# Create a repo on GitHub (or your git host), then add remote and push
git remote add origin git@github.com:<your_org>/aeluma_python.git
git branch -M main
git push -u origin main
```

Notes:
- The `.gitignore` included in this repo excludes generated plotting outputs and many large CSVs so your initial commit stays lightweight. Inspect `git status --ignored` to review excluded files before committing.
- If you'd like to commit specific plot folders, either remove them from `.gitignore` temporarily or add them explicitly: `git add -f path/to/plot_folder`.

## License

This Python implementation of AELUMA is derived from the original MATLAB package and is subject to multiple licenses:

### Original AELUMA License
The core algorithms and methodology are based on the original MATLAB AELUMA package:
- **License**: BSD 2-Clause License
- **Copyright**: (c) 2017, Catherine D. de Groot-Hedlin and Michael A.H. Hedlin
- **Full License**: See `AELUMA_license.txt`

### Additional Components
Some components may be subject to additional licensing terms:
- **Jiang License**: See `Jiang_license.txt` for specific component licensing
- **Python Implementation**: Enhancements and Python-specific optimizations

### Usage and Documentation
For detailed information about the original algorithms, methodology, and usage guidelines, please refer to:
- **`NotesOnCodeAndUsage.pdf`** - Comprehensive documentation of the AELUMA system

## Citation

If you use AELUMA in your research, please cite the original work:

```
de Groot-Hedlin, C. D., & Hedlin, M. A. H. (2014). 
Infrasound detection of the Chelyabinsk meteor at the USArray. 
Earth and Planetary Science Letters, 402, 337-345.

[Additional citations as specified in NotesOnCodeAndUsage.pdf]
```

## Acknowledgments

This Python implementation builds upon the foundational work of:
- **Catherine D. de Groot-Hedlin** (Scripps Institution of Oceanography, UCSD)
- **Michael A.H. Hedlin** (Scripps Institution of Oceanography, UCSD)

The original MATLAB AELUMA package represents years of research and development in array seismology and infrasound processing. This Python version aims to make these powerful analysis tools more accessible and scalable for modern computational environments.

## Support

For questions or issues:
- Open GitHub issues for bugs/feature requests
- Consult `NotesOnCodeAndUsage.pdf` for algorithm details and methodology
- Review license files (`AELUMA_license.txt`, `Jiang_license.txt`) for usage terms

## GitHub packaging (what's ignored)

To keep the repository small and focused on code, large generated artifacts and most plotting helper scripts are ignored by default. The repository contains a `.gitignore` that excludes:

- generated plot directories (e.g., `triad_plots_*`, `event_plots_*`, `*/plots/`)
- heavy `outputs/` and `results/` directories
- most per-event PNG contact sheets and bulk CSV outputs (patterns like `*_filtered.csv` and `*_unique.csv`)
- optional plotting helper scripts: `scripts/plot_*.py` (uncomment the pattern in `.gitignore` to include them if you want to commit them)

If you want to preserve specific plots or contact sheets, remove them from `.gitignore` or add them back to the repository explicitly before committing.

---

**System Requirements:**
- Python 3.8+
- 4+ GB RAM
- Multi-core CPU recommended
- ~1 GB storage per month of data

**Tested Environments:**
- Linux servers (Ubuntu 20.04+)
- macOS (Intel/Apple Silicon)
- Python 3.8, 3.9, 3.10, 3.12
