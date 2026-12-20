# Multi-Band Regional Array Workflow (`aeluma_python` + `beam`)

This guide documents the portable **four-stage detection-to-enhancement pipeline** developed for dual-aperture regional seismic arrays (initially validated on the 14-station West Antarctic TIME deployment, `7U`, with two sub-arrays separated by 113.5 km). Every stage diagnoses a concrete failure mode of the preceding stage and invokes generalizable tools from `aeluma_python` and [`beam`](https://github.com/jakewalter/beam).

---

## Architecture Overview

```text
Stage 1: aeluma_python (1.0–4.0 Hz blind triad detection)
   │  Diagnoses: baseline range overshoots; missing-P events; low LP capsize recall
   ▼
Stage 2: 3C P+S Relocation + beam.core.backprojection (pick-free P+S BP)
   │  Result: collapses range overshoots; lifts high-conf relocation completeness ~46% → 99%
   ▼
Stage 3: beam Multi-Band FK / Semblance + beam.core.curved_wavefront + tremor_classifier
   │  Result: avoids spatial aliasing (>f_alias), separates harmonic tremor from transients,
   │          cures near-field wavefront-curvature velocity inflation
   ▼
Stage 4: beam.core.template_matching (Gibbons–Ringdal) + External-Station Purification
      Result: ~8× lower-period catalog expansion, lower completeness, and dual-band precursors
```

---

## Prerequisites & Directory Setup

1. Clone both repositories side-by-side (or install `beam` editable into your Python environment):
   ```bash
   git clone https://github.com/jakewalter/aeluma_python.git
   git clone https://github.com/jakewalter/beam.git
   export PYTHONPATH="/path/to/beam:$PYTHONPATH"
   ```
2. Organize continuous daily MiniSEED volumes and StationXML metadata:
   ```text
   <DATA_DIR>/
     YYYYMMDD/
       <NET>.<STA>..HHZ.mseed   # or BHZ / LHZ (plus HHE/HHN or HH1/HH2 for 3C)
       <NET>.<STA>.xml          # or one combined StationXML
   ```
3. Prepare a regional + global USGS/ISC catalog CSV (`M >= 4.0` regional, `M >= 4.5` global) for teleseism coda vetoing.

---

## Stage-by-Stage Recipe (Adapting to Any New Array)

### Stage 1 — Blind High-Frequency Triad Detection (`aeluma_python`)
Run the two-stage AELUMA triad detector (`AELUMA_multiprocessing_driver1.py` → `AELUMA_multiprocessing_driver2.py`) in the regional `1.0–4.0 Hz` band (`--seismicflag 6` for regional surface/crustal waves):
```bash
python3 AELUMA_multiprocessing_driver1.py --project_folder <DATA_DIR> --seismicflag 6 --workers 8
python3 AELUMA_multiprocessing_driver2.py --project_folder <DATA_DIR> --seismicflag 6 --workers 8
```
* **Diagnostic checks to run immediately:**
  1. Cross-match against USGS/regional catalogs (`scripts/postprocess_usgs_matches.py`) using travel-time + coda windows (allow `5 hr` after `M >= 6.8`, `2.5 hr` after `M >= 5.8` for long-period scans).
  2. Plot initial AELUMA epicenters relative to your array axis. Two sub-arrays aligned along a single baseline will systematically overshoot ranges along the baseline azimuth.

### Stage 2 — 3C Joint `P+S` Relocation & Pick-Free Back-Projection (`beam`)
1. **Pick-based 3C `P+S+azimuth` relocation** (`scripts/relocate_pig_thwaites_ps.py` as reference): calibrate regional crustal $V_P$ and $V_S$ on known earthquakes or benchmark events and relocate all detections with pickable $P$ onsets ($\mathrm{SNR}_P \ge 2.2$).
2. **Pick-free multi-phase `P+S` envelope back-projection** for missing-$P$ detections using `beam.core.backprojection`:
   ```python
   from beam.core.backprojection import (
       grid_around_stations, travel_time_table,
       characteristic_functions, subarray_weights, backproject,
   )

   grid = grid_around_stations(sta_lats, sta_lons, margin_km=400.0, spacing_km=10.0)
   tt_p = travel_time_table(grid, sta_lats, sta_lons, velocity_km_s=5.75)
   tt_s = travel_time_table(grid, sta_lats, sta_lons, velocity_km_s=3.28)
   # Always stack BOTH P and S envelopes (P-only stacks can mis-align S onto P!)
   # Multiply brightness by an unbiased nearest-subarray backazimuth Gaussian prior
   # to break mirror symmetry across a two-subarray baseline.
   ```
   *Reference implementation:* `scripts/backproject_beam_flag6.py`.

### Stage 3 — Multi-Band Unaliased Beamforming, Tremor Classification, and Curved Wavefronts (`beam`)
Step downward in frequency to capture emergent long-period signals missed by `1–4 Hz` detectors:

1. **Choose unaliased sub-array frequency bands:**
   * Estimate the spatial aliasing ceiling $f_{\mathrm{alias}} \approx v_{\min} / (2 d_{\mathrm{sta}})$, where $d_{\mathrm{sta}}$ is the typical inter-station spacing inside a sub-array. For 10–15 km sub-arrays and $v \approx 3.2\text{ km/s}$, keep sub-array FK/semblance **below `0.70–0.75 Hz`** (e.g., Band 3 = `0.25–0.70 Hz`).
   * Separate sustained harmonic tremor / coastal microseisms from discrete impulsive transients using `beam.core.tremor_classifier`:
     ```python
     from beam.core.tremor_classifier import classify_signal

     m = classify_signal(trace_z, sampling_rate=10.0, freqmin=0.25, freqmax=0.70,
                         trace_n=trace_n, trace_e=trace_e)
     # m.label in {'impulsive_transient', 'harmonic_tremor', 'hybrid'}
     ```
2. **Drop below the ocean microseism band (`0.06–0.20 Hz`):**
   * Use the full multi-subarray aperture in `0.02–0.05 Hz` (`20–50 s`) where ocean microseisms drop sharply.
3. **Correct near-field wavefront curvature (`beam.core.curved_wavefront`):**
   * Whenever target sources lie within $\lesssim 3\times$ the full array aperture (e.g., 150–300 km from a 100 km baseline), plane-wave slowness grids artificially inflate apparent velocities. Run the 2-D circular-wavefront `(r, baz, v)` search:
     ```python
     from beam.core.curved_wavefront import curved_wavefront_search

     res = curved_wavefront_search(traces_lp, sta_lats, sta_lons, sampling_rate=1.0)
     print(res.range_km, res.baz_deg, res.velocity_km_s, res.semblance)
     ```
   *Reference implementation:* `scripts/band1_curved_and_fdsn_locate.py`.

### Stage 4 — Array Waveform Template Matching & External-Station Purification (`beam`)
1. **Build master templates** from verified Stage 3 detections (e.g., 180 s windows at 1 Hz in `0.02–0.05 Hz`).
2. **Run FFT Gibbons–Ringdal array correlation** (`beam.core.template_matching`):
   ```python
   from beam.core.template_matching import array_template_correlate

   matches, arr_cc, gr_cc = array_template_correlate(
       day_traces, template_traces, sampling_rate=1.0,
       subarray_ids=sub_ids,          # e.g., [0]*7 + [1]*7 for T2 + T1
       max_subarray_lag_sec=2.0,      # tolerates ±7 km source migration
       a_sec=150.0, b_sec=750.0,      # a_sec >= 3 * dominant period avoids sidelobe suppression!
       min_corr=0.65, min_gr=4.0, min_z_mad=6.0,
   )
   ```
   * **Critical tuning rules:**
     * Keep `a_sec >= 3 × T_dominant` (e.g., `150 s` for `20–50 s` narrowband templates; shrink to `5–10 s` for `1–4 Hz`). Setting `a_sec` too small puts template sidelobes inside the flanking RMS window and suppresses real detections.
     * Use `m.amp_ratio` (near-subarray / far-subarray amplitude ratio) to separate local geometric spreading (`> 1.2–1.5`) from distant teleseisms (`~1.0`).
3. **External-station arrival-sign purification:**
   * Single-array narrowband template matching can still leak azimuth-aligned far-field earthquakes along the backazimuth of a distant target. Always check arrival-time sign (`t_external - t_array`) on at least 1–2 regional permanent/temporary stations outside the array (e.g., POLENET `YT.*` in Antarctica) to separate outward-propagating local events (`dt > 0`) from incoming distant ridge/plate-boundary earthquakes (`dt < 0`).
   *Reference implementations:* `scripts/band1_beam_template_match.py`, `scripts/manuscript_step2_polenet_and_ms.py`.

---

## Optional Stage 5 — Multi-Network Far-Field Slow-Source Forensics
For uncataloged far-field `20–50 s` events detected across the array:
1. Pull 3-component `LH?` and broadband `BHZ` data across permanent surrounding networks (IRIS + GeoNet/regional FDSN).
2. Run two-path (`v_continental`, `v_oceanic`) $L_1$ relocation and joint Rayleigh ($Z$) + Love ($T$) radiation inversion (four-lobed strike-slip double couple vs. two-lobed horizontal single force).
3. Quantify high-frequency $P$-wave depletion via $\log_{10}(A_{\mathrm{LP}} / A_P)$ and surface-wave spectral roll-off $A(25\text{--}50\text{ s})/A(10\text{--}20\text{ s})$, calibrated against cataloged earthquakes on the same path.
*Reference implementations:* `scripts/ms2_phase1_balleny_csf_vs_cmt.py`, `scripts/ms2_phase2_task1_balleny_10yr_scan.py`.
