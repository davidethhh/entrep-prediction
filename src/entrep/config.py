"""Single source of truth for paths, seeds and feature definitions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw" / "Base_de_respuestas_80_aniversario_QS.xlsx"
DATA_AUDITED = ROOT / "data" / "processed" / "Base80_Clean_PreGrad_Audited.xlsx"
# Alumni-office reply to the formal data request (Nov 2026): administrative GPA and
# failed credit units per respondent (sheet "Respuestas Profesional") and the registry
# distribution tables (sheet "Distrubución"). Never committed (see .gitignore).
DATA_ACADEMIC = ROOT / "data" / "raw" / "Peticion_Base80_academico.xlsx"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

SEED = 20260923
SURVEY_YEAR = 2023          # fielding year of the survey; asserted against the export in outcomes.survey_year
PRIMARY_HORIZON = 5         # manuscript v2: founded within 5 years of graduation; cohorts <= SURVEY_YEAR - 5
N_FOLDS = 5
N_REPEATS = 2
N_TREES = 500
RARE_MIN_COUNT = 30  # "programs with n < 30 -> OTHER"

TARGET = "is_entrepreneur"
ID_COL = "ResponseId"

# Manuscript v2: age at graduation (= age at survey - years since graduation, bounded; see data.add_age_at_graduation)
# replaces survey-time Age. NUMERIC_V1 keeps the first-review definition for reference.
NUMERIC = ["Graduation_Year", "Age_At_Graduation", "Scholarship_Pct"]
NUMERIC_V1 = ["Graduation_Year", "Age", "Scholarship_Pct"]
NUMERIC_V2 = NUMERIC
AGE_AT_GRADUATION_BOUNDS = (17, 60)
# Administrative academic records (extension, scripts 10-11).
ACADEMIC_NUMERIC = ["GPA", "Failed_Units"]
N_BOOT = 2000
CATEGORICAL = [
    "Gender", "Campus", "Program", "Degree_Level", "School",
    "Nationality", "Country_Before_Studies", "State_Before_Studies",
    "Father_Education", "Mother_Education",
    "Father_Occupation_At_Enrollment", "Mother_Occupation_At_Enrollment",
    "Scholarship",
]

# Tuned settings selected by nested CV (script 04) for the primary outcome.
# Reused wherever a FIXED model is needed (gradient, SHAP, robustness).
TUNED_LR = {"C": 0.03, "max_iter": 5000}
TUNED_HGB = {"learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 100,
             "max_features": 0.6, "l2_regularization": 1.0, "early_stopping": True,
             "max_iter": 1000}
TUNED_RF = {"n_estimators": 300, "min_samples_leaf": 10, "max_features": "sqrt", "n_jobs": -1}


def categorical_for(population: str):
    """Degree_Level is constant within undergraduates and is dropped there."""
    return [c for c in CATEGORICAL if not (population == "undergrad" and c == "Degree_Level")]
