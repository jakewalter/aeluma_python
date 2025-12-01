# AELUMA Parameter Reference Guide

## Detailed Parameter Comparison by seismicflag

### Driver 1: Detection Extraction Parameters

| Parameter | seismicflag=0<br/>(Infrasound) | seismicflag=1<br/>(Seismic) | seismicflag=3<br/>(Surface Wave) | seismicflag=4<br/>(Surface Wave Alt) | seismicflag=5<br/>(Short-Distance High-Freq) |
|-----------|--------------------------------|----------------------------|----------------------------------|-------------------------------------|---------------------------------------------|
| **Signal Type** | Atmospheric acoustic waves | Body waves (P, S) | Rayleigh/Love waves | Rayleigh/Love waves | Short-distance seismic signals |
| **Frequency Band** | 0.01 - 8 Hz | 1 - 8 Hz | 0.02 - 0.1 Hz | 0.02 - 0.1 Hz | 0.08 - 0.5 Hz |
| **flo (Low freq)** | 0.01 Hz | 1.0 Hz | 0.02 Hz | 0.02 Hz | 0.08 Hz |
| **fhi (High freq)** | 8.0 Hz | 8.0 Hz | 0.1 Hz | 0.1 Hz | 0.5 Hz |
| **xccut** | 0.5 | 0.4 | 0.3 | 0.3 | 0.4 |
| **velmin** | 250 m/s | 2000 m/s | 500 m/s | 500 m/s | 500 m/s |
| **velmax** | 8000 m/s | 10000 m/s | 20000 m/s | 20000 m/s | 5000 m/s |
| **conscut** | 50 | 5 | 30 | 30 | 15 |
| **Window Length** | 60 s | 60 s | 1800 s | 1800 s | 240 s |
| **Window Overlap** | 30 s | 30 s | 900 s | 900 s | 120 s |
| **rmin** | 20 km | 20 km | 20 km | 20 km | 1 km |
| **Output File** | `triadsraw_YYYYMMDD_flag0.out` | `triadsraw_YYYYMMDD_flag1.out` | `triadsraw_YYYYMMDD_flag3.out` | `triadsraw_YYYYMMDD_flag4.out` | `triadsraw_YYYYMMDD_flag5.out` |

### Driver 2: Source Location Parameters

| Parameter | seismicflag=0<br/>(Infrasound) | seismicflag=1<br/>(Seismic) | seismicflag=3<br/>(Surface Wave) | seismicflag=4<br/>(Surface Wave Alt) | seismicflag=5<br/>(Short-Distance High-Freq) |
|-----------|--------------------------------|----------------------------|----------------------------------|-------------------------------------|---------------------------------------------|
| **xccut** | 0.5 | 0.4 | 0.3 | 0.3 | 0.4 |
| **conscut** | 50 | 5 | 30 | 30 | 15 |
| **velmin** | 250 m/s | 2000 m/s | 0.5 km/s | 0.5 km/s | 500 m/s |
| **velmax** | 8000 m/s | 10000 m/s | 20 km/s | 20 km/s | 5000 m/s |
| **abeamcut** | 3° | 2° | 1° | 1° | 2° |
| **celermin** | 0.25 km/s | 2.5 km/s | 1.5 km/s | 1.5 km/s | 2.0 km/s |
| **celermax** | 0.36 km/s | 7.5 km/s | 5.0 km/s | 5.0 km/s | 6.0 km/s |
| **tdiffcut** | 60 s | 30 s | 50 s | 50 s | 30 s |
| **mincluster** | 3 | 6 | 3 | 3 | 6 |
| **XA** | 500 km | 800 km | 500 km | 500 km | 200 km |
| **XB** | 20000 km | 2500 km | 20000 km | 20000 km | 1000 km |
| **Afit** | 45° | 50° | 45° | 45° | 50° |
| **tincoarse** | 7200 s | 60 s | 7200 s | 7200 s | 60 s |
| **coarsegrid** | 1 | 4 | 1 | 1 | 4 |

## Parameter Explanations

### Cross-Correlation Parameters
- **xccut**: Minimum cross-correlation coefficient threshold
  - Higher values = more stringent quality control
  - Lower values = capture weaker signals

### Velocity Parameters
- **velmin/velmax**: Expected signal velocity range for initial detection
- **celermin/celermax**: Physical propagation velocity limits for clustering

### Clustering Parameters
- **mincluster**: Minimum detections required to form a cluster/event
- **abeamcut**: Angular beam resolution limit (degrees)
- **tdiffcut**: Maximum time difference for clustering (seconds)

### Grid Search Parameters
- **coarsegrid**: Initial grid resolution factor
  - Higher values = coarser grid, faster processing
  - Lower values = finer grid, higher precision
- **XA/XB**: Distance range for array processing (km)
- **Afit**: Angular aperture for source fitting (degrees)
- **tincoarse**: Time window for coarse clustering (seconds)

### Processing Differences

#### Infrasound (flag=0)
- **Optimized for**: Atmospheric acoustic waves from explosions, volcanic eruptions
- **Characteristics**: Lower velocities, broader frequency band, strict correlation
- **Strategy**: Fine grid search with straggler removal

#### Seismic (flag=1)  
- **Optimized for**: Earthquake body waves (P, S phases)
- **Characteristics**: Higher velocities, focused frequency band, regional sources
- **Strategy**: Coarse grid search optimized for teleseismic distances

#### Surface Wave (flag=3,4)
- **Optimized for**: Long-period Rayleigh/Love waves from large earthquakes
- **Characteristics**: Very low frequencies, continental-scale propagation
- **Strategy**: Fine grid search without straggler removal (preserves coherent wave trains)

## Processing Flow Comparison

### Driver 1 Flow
```mermaid
graph TD
    A[Raw Waveform Data] --> B[Apply Frequency Filter]
    B --> C[Cross-Correlation Analysis]
    C --> D[Velocity Filtering]
    D --> E[Consecutive Detection Check]
    E --> F[Write Detection File]
    
    B1[flo-fhi Hz] --> B
    C1[xccut threshold] --> C
    D1[velmin-velmax] --> D
    E1[conscut] --> E
```

### Driver 2 Flow
```mermaid
graph TD
    A[Detection File] --> B[Read & Filter]
    B --> C{Straggler Removal?}
    C -->|Yes| D[Remove Isolated Detections]
    C -->|No| E[Skip Straggler Removal]
    D --> F[Clustering Analysis]
    E --> F
    F --> G[Grid Search Refinement]
    G --> H[Generate Output Files]
    H --> I[Create Visualizations]
    
    C1[seismicflag 0,1,5] --> C
    C2[seismicflag 3,4] --> C
    F1[mincluster, celermin/max] --> F
    G1[coarsegrid, XA/XB] --> G
```

## Typical Use Cases

### Research Applications

| Signal Type | Typical Sources | Analysis Goals | Recommended Flag |
|-------------|----------------|----------------|------------------|
| **Infrasound** | Volcanic eruptions, explosions, meteors | Event detection, yield estimation | flag=0 |
| **Seismic Body Waves** | Earthquakes, nuclear tests | Location, magnitude | flag=1 |
| **Surface Waves** | Large earthquakes (M>6) | Source mechanism, propagation | flag=3 or flag=4 |

### Regional Considerations

| Geographic Region | Recommended Approach | Considerations |
|------------------|---------------------|----------------|
| **Antarctic** | Surface waves (flag=4) | Long propagation paths, clean signals |
| **Volcanic Regions** | Infrasound (flag=0) | Local/regional sources, complex terrain |
| **Seismically Active** | Seismic (flag=1) | Earthquake monitoring, rapid response |
| **Continental** | Mixed approach | Multiple signal types, varying sources |

## Output File Relationships

```
Data Processing Pipeline:

Raw Data → Driver 1 → triadsraw_YYYYMMDD_flagX.out → Driver 2 → Analysis Files + Maps

where X = seismicflag value (0, 1, 3, 4, or 5)
```

### File Naming Convention
- **Detection files**: `triadsraw_YYYYMMDD_flagX.out`
- **Source files**: `SourceLocs_YYYYMMDD_flagX.txt`
- **Station files**: `StationLocs_YYYYMMDD_flagX.txt`
- **Coarse files**: `CoarseLocations_YYYYMMDD_flagX.txt`
- **Map files**: `aeluma_detection_map_YYYYMMDD_[projection]_X_detections.png`

This ensures that different signal types can be processed independently and results can be easily compared or combined for comprehensive analysis.
