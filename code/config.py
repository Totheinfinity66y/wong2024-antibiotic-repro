"""Shared paths and constants for the Wong et al. 2024 reproduction."""

from pathlib import Path

# Large downloaded assets live outside the submission folder.
CACHE = Path(r"D:/Library/Bachelor3/_cache/wong2024")

# Submission project root (this file lives in <root>/code).
ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
SPLITS = DATA / "splits"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
FIGURES = ROOT / "figures"
LOGS = ROOT / "logs"

WORKING_EXAMPLE = CACHE / "working_example"
NOTEBOOKS = CACHE / "notebooks"
CHECKPOINTS_STAPH = CACHE / "antibiotic_staph"

TRAIN_CSV = WORKING_EXAMPLE / "train.csv"
TEST_CSV = WORKING_EXAMPLE / "test.csv"
HIT_CSV = WORKING_EXAMPLE / "hit.csv"
HYPERPARAMETERS = WORKING_EXAMPLE / "hyperparameters.json"
HITS_CSV = NOTEBOOKS / "hits.csv"
RATIONALES_CSV = NOTEBOOKS / "rationales.csv"

# Reference values from Wong et al. 2024 / the repository README.
REF_HIT_SCORE = 0.409
REF_RATIONALE_SCORE = 0.138
REF_FILTER_COUNTS = (3646, 1261, 186)
REF_TEST_AUPRC = 0.364

for _d in (DATA, SPLITS, RESULTS, RUNS, FIGURES, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

PYTHON = Path(r"C:/Users/Totheinfinity/.conda/envs/wong-repro/python.exe")
SCRIPTS_DIR = PYTHON.parent / "Scripts"
CONDA_ENV = "wong-repro"
