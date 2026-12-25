# all_ant: multi-FDSN Antarctic seismic catalog workflow

A month-by-month workflow that builds a regional Antarctic seismic catalog from EarthScope and the
international FDSN archives. It uses AELUMA triad detection and location (this repository) and
back-projection, curved-wavefront and template tools from [`beam`](https://github.com/jakewalter/beam).

## Pipeline

1. **Download.** Vertical-component waveforms (20 Hz BHZ and 1 Hz LHZ) for stations south of 60°S, from
   EarthScope (token-authenticated) and the GEOFON, ORFEUS, RESIF, UIB-NORSAR and IPGP archives.
2. **Stage 1, AELUMA.** flag 6 (1–4 Hz) triad detections, clustered and located by
   `AELUMA_multiprocessing_driver1.py` / `driver2.py`. With `--alt-origins`, a second location pass fixes
   the origin time at a reference velocity, and the extra candidates are verified alongside the originals.
3. **Stage B, high-frequency verification.** A physical pre-filter, waveform SNR, P+S back-projection, a
   spatial amplitude-decay test and a TauP teleseism veto. A relaxed path handles strong detections, and
   candidates that fail get a wider origin-search retry.
4. **Long-period stages.** 0.02–0.05 Hz STA/LTA with curved-wavefront subarray beams, a continental
   envelope stack with a moveout check and teleseism tagging, and glacial / Balleny template matching.
5. **Audit and confidence.** For each HF event, a 1–4 Hz envelope-moveout audit and per-station spectral
   features. Rule tiers (confirmed / probable / weak) are calibrated against quiet-time noise windows and,
   where available, an independent catalog. Gaussian-mixture clustering of the features follows.
6. **Export.** A per-year catalog with confidence tier, provenance and cluster for each HF event.

## Running

```bash
python all_ant/run_all_ant.py --years 2015 --months 2 --dry-run          # show the plan
python all_ant/run_all_ant.py --years 2010-2015 --workers 16 --delete-raw
```

`run_all_ant.py` can resume: completed months are skipped. Paths are set in `allant_config.py` and can be
overridden with environment variables. See [`GEOLAB.md`](GEOLAB.md) and the notebook `geolab_run.ipynb` for EarthScope GeoLab, or
`environment-geolab.yml` for a conda environment on another machine.

| Path | Role |
|---|---|
| `run_all_ant.py` | master driver (months, then year-level analysis) |
| `allant_config.py` | paths and environment-variable overrides |
| `scripts/run_year_all_ant.py` | per-month pipeline (steps 1–4) |
| `scripts/20_hf_event_features.py` | HF waveform audit and spectral features |
| `scripts/21_hf_confidence_and_clusters.py` | confidence tiers and clustering |
| `scripts/11_compare_pena_catalog.py`, `scripts/22_pena_overlap.py` | comparison with the Pena Castro et al. catalog (optional, user-supplied) |
| `scripts/09_*`, `scripts/12_*`, `scripts/17_*` | shared loaders, audit functions, yearly figure |
| `assets/master_templates_2016.npz` | long-period master templates for the template-matching stage |

Outputs (`results/`, `figures/`) and raw data are not tracked in git.
