"""Single source of truth for paths, seeds and feature definitions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw" / "Base_de_respuestas_80_aniversario_QS.xlsx"
DATA_AUDITED = ROOT / "data" / "processed" / "Base80_Clean_PreGrad_Audited.xlsx"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

SEED = 20260923
N_FOLDS = 5
N_REPEATS = 2
N_TREES = 500
RARE_MIN_COUNT = 30  # "programs with n < 30 -> OTHER"

TARGET = "is_entrepreneur"
ID_COL = "ResponseId"

NUMERIC = ["Graduation_Year", "Age", "Scholarship_Pct"]
CATEGORICAL = [
    "Gender", "Campus", "Program", "Degree_Level", "School",
    "Nationality", "Country_Before_Studies", "State_Before_Studies",
    "Father_Education", "Mother_Education",
    "Father_Occupation_At_Enrollment", "Mother_Occupation_At_Enrollment",
    "Scholarship",
]
