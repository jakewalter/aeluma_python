"""
Central paths for the all_ant workflow, so the same code runs on the lab workstation and on a cloud
instance (EarthScope GeoLab). Every path can be overridden with an environment variable; the defaults
are relative to this repository checkout.

    ALLANT_DATA_ROOT   raw waveforms + Stage-1 working folders, one YYYYMM/ folder per month
                       (default /data/all_ant_data if it exists, else <repo>/all_ant/data/raw)
    ALLANT_RESULTS     results tree (default <repo>/all_ant/results)
    ALLANT_FIGURES     figure folder (default <repo>/all_ant/figures)
    ALLANT_PENA_CSV    Pena Castro et al. catalog (default <repo>/all_ant/Antarctic_cat.csv; optional)
    ALLANT_YEAR        year used by the per-year figure/analysis scripts (default 2016)
    BEAM_DIR           checkout of github.com/jakewalter/beam if `beam` is not pip-installed
                       (default: a `beam` folder next to this repository)
    EARTHSCOPE_TOKEN   EarthScope token file (default ~/.earthscope/default/tokens.json)

Scripts import it with:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import allant_config as C
"""
import os
import sys

ALLANT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(ALLANT_DIR)
SCRIPTS_DIR = os.path.join(ALLANT_DIR, "scripts")
ASSETS_DIR = os.path.join(ALLANT_DIR, "assets")


def _env(name, default):
    v = os.environ.get(name, "").strip()
    return os.path.abspath(os.path.expanduser(v)) if v else default


_legacy_data = "/data/all_ant_data"
DATA_ROOT = _env("ALLANT_DATA_ROOT",
                 _legacy_data if os.path.isdir(_legacy_data) else os.path.join(ALLANT_DIR, "data", "raw"))
RESULTS_DIR = _env("ALLANT_RESULTS", os.path.join(ALLANT_DIR, "results"))
MONTHLY_DIR = os.path.join(RESULTS_DIR, "monthly")
FIG_DIR = _env("ALLANT_FIGURES", os.path.join(ALLANT_DIR, "figures"))
PENA_CSV = _env("ALLANT_PENA_CSV", os.path.join(ALLANT_DIR, "Antarctic_cat.csv"))
EARTHSCOPE_TOKEN_PATH = _env("EARTHSCOPE_TOKEN", os.path.expanduser("~/.earthscope/default/tokens.json"))
YEAR = int(os.environ.get("ALLANT_YEAR", "2016"))

# Canonical 2016 Gibbons-Ringdal master templates (built once from January 2016 data; shipped in assets/)
MASTER_TPL_NPZ = os.path.join(ASSETS_DIR, "master_templates_2016.npz")


def have_pena():
    return os.path.exists(PENA_CSV)


def ensure_paths():
    """Make the repo (lib.*, AELUMA drivers), all_ant (figstyle) and beam importable."""
    for p in (REPO_ROOT, ALLANT_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import beam  # noqa: F401
    except ImportError:
        beam_dir = _env("BEAM_DIR", os.path.join(os.path.dirname(REPO_ROOT), "beam"))
        if beam_dir not in sys.path:
            sys.path.insert(0, beam_dir)


ensure_paths()
