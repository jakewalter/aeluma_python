# Running the all_ant catalog on EarthScope GeoLab (or any Linux box)

One command, `all_ant/run_all_ant.py`, runs the whole workflow for a range of years. It can resume: if it is
interrupted, rerun the same command and it carries on from the last month that finished.

## 1. Set up (once per instance)

In a GeoLab terminal:

```bash
cd ~
git clone -b all-ant-workflow https://github.com/jakewalter/aeluma_python.git
git clone https://github.com/jakewalter/beam.git          # found automatically as ../beam
mamba env create -f aeluma_python/all_ant/environment-geolab.yml
conda activate allant
es login                                                   # EarthScope token -> ~/.earthscope/
```

Optional: the Pena Castro et al. catalog (`Antarctic_cat.csv`, 2000-2020). It is not in git; upload it to
`aeluma_python/all_ant/Antarctic_cat.csv` or set `ALLANT_PENA_CSV`. Without it, the Pena comparison and
overlap steps are skipped, and the true-positive rates in the confidence table are blank. The noise-window
false-positive rates are still computed.

## 2. Choose where data goes

Raw waveforms take about 4.7 GB per month. Put them on the largest volume:

```bash
export ALLANT_DATA_ROOT=/path/with/space/all_ant_data      # default: all_ant/data/raw
```

With `--delete-raw`, each month's miniSEED files are removed once its pipeline and feature steps are done.
About 60 MB of Stage-1 text output stays for each month. A year then needs about 5 GB on top of the one
month in progress. Without `--delete-raw` a year needs about 60 GB.

Other overrides (all optional): `ALLANT_RESULTS`, `ALLANT_FIGURES`, `BEAM_DIR`, `EARTHSCOPE_TOKEN`
(see `all_ant/allant_config.py`).

## 3. Run

```bash
cd ~/aeluma_python
python all_ant/run_all_ant.py --years 2015 --months 2 --dry-run          # print the plan
nohup python all_ant/run_all_ant.py --years 2010-2015 --workers 16 --delete-raw --quiet \
      > run_2010_2015.log 2>&1 &
tail -f run_2010_2015.log
```

Each month goes through these steps:

| Step | What it does | Output |
|---|---|---|
| pipeline | download, AELUMA Stage 1, fixed-velocity re-refinement, Stage B back-projection, LP, stack, templates | `results/monthly/YYYYMM/verified_catalog_YYYYMM.csv` |
| features | waveform audit and spectral features for every HF event and about 25 noise windows | `results/hf_features/YYYY/parts/` |
| cleanup | only with `--delete-raw`: remove that month's miniSEED files | |

After the months of a year:

| Step | What it does | Output |
|---|---|---|
| pena | match against Pena Castro et al. (if present, 2000-2020) | `results/pena_compare/YYYY_prod/` |
| confidence | confirmed/probable/weak tiers, TPR/FPR, feature clusters | `results/hf_features/YYYY/`, fig14, fig15 |
| overlap | Pena overlap accounting | `results/pena_compare/overlap_YYYY/`, fig16 |
| figures | full-year HF + LP figure | `figures/fig11_YYYY_hf_lp_catalog.*` |
| export | final catalog with tier, provenance and cluster for each HF event | `results/final/all_ant_catalog_YYYY.csv` |

Use `--steps` to run a subset, for example `--steps confidence overlap figures export` to redo only the
year-level analysis. `--force` redoes month steps whose outputs already exist. Logs are in
`results/logs/YYYY/<step>_<YYYYMM>.log`.

## 4. Sizing and time

On the lab workstation, with 12 workers and data already downloaded, one month took 25-70 minutes for the
pipeline plus about 5 minutes for features. Downloads add time that depends on the data centers. Expect
roughly 8-15 hours per year on 16 cores.

## 5. Bring results home

`results/` (about 100 MB per year without raw data) and `figures/` hold everything:

```bash
tar czf allant_results_2010_2015.tgz -C ~/aeluma_python/all_ant results figures
```

Then download the archive from the JupyterLab file browser.

## Notes

- EarthScope access tokens expire. If the `es` CLI is installed, the master script runs `es user get-access-token` (which refreshes the stored token)
  before each month's download.
- GeoLab runs in AWS us-east-2, where EarthScope's S3 archive can also be read directly. The pipeline
  still uses FDSN web services. Reading miniSEED straight from S3 could speed up the download step later.
- January 2016 is handled by a separate legacy benchmark run and is skipped by the master script.
