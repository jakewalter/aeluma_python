# Running the all_ant catalog on EarthScope GeoLab

GeoLab is EarthScope's JupyterHub in AWS. Everything runs from one notebook,
[`all_ant/geolab_run.ipynb`](geolab_run.ipynb).

## What GeoLab imposes, and how the notebook handles it

| GeoLab | Consequence |
|---|---|
| Only `/home/jovyan` persists, with a 50 GB cap | Code, results and figures go in `~` (about 100 MB per year). Raw waveforms (about 4.7 GB per month) go to `/tmp` and are deleted after each month. |
| `/tmp` is wiped when the server stops | A month that was cut off restarts from its download next session. Finished months are never redone. |
| The server stops after 60 minutes of inactivity | Each run handles `MONTHS_PER_SESSION` months (about an hour each). Come back to the tab about once an hour during a run, then rerun the run cell to continue. |
| Compute is metered against a 30-day quota (server size × hours) | Stop the server when you're done (File → Hub Control Panel). |

## First time

1. Log in to GeoLab and start a server. Start with at least 16 GB of RAM if your account offers it. Larger
   servers can be requested from EarthScope.
2. Get the notebook. In a notebook cell (or a terminal), run
   `!git clone -b all-ant-workflow https://github.com/jakewalter/aeluma_python.git ~/aeluma_python`,
   then open `~/aeluma_python/all_ant/geolab_run.ipynb` in the file browser. Or download `geolab_run.ipynb`
   from GitHub and upload it with the file browser's upload button.
3. Optional: upload the Pena Castro et al. catalog (`Antarctic_cat.csv`) to `~/allant/`. Without it, the
   comparison steps are skipped.

## Each session

Run the notebook top to bottom:

1. **Settings.** Set the years, the months, and `MONTHS_PER_SESSION`.
2. **Code and packages.** Pulls the latest code and installs anything missing into `~/.local`.
3. **Server check.** Shows CPUs, RAM, free space in `/tmp`, and how much of the 50 GB in home is used.
4. **EarthScope login.** Only needed the first time. It runs `es login` (open the link it prints) or
   refreshes a saved token.
5. **Status.** A table of the months that are done.
6. **Run.** Processes the next months. After a year's last month, it also builds the confidence tiers,
   clusters, figures and `results/final/all_ant_catalog_YYYY.csv`.
7. Optional: reruns only the year-level analysis.
8. **Package results.** Writes `~/allant_results_<date>.tgz`. Right-click it in the file browser and choose
   Download.

Logs for every step are in `~/allant/results/logs/YYYY/`. Home folders that are inactive for six months
are cleared, so download the archive.

## Without the notebook

On any Linux machine, the notebook calls the same script:

```bash
python all_ant/run_all_ant.py --years 2015 --status
python all_ant/run_all_ant.py --years 2010-2012 --workers 16 --delete-raw [--max-months N]
```

The conda environment is in `environment-geolab.yml`. Paths are set by environment variables (see
`allant_config.py`).
