"""Outcome definitions.

ever      : Q23 -- founded a company since graduating (is_entrepreneur).
horizon H : had founded a company by H years after graduating, among cohorts
            with at least H years of follow-up at the survey date (2023).
            Founders who did not report a founding year are excluded,
            because their timing relative to the window is unknown.

Founding years come from Q27#2_1..Q27#2_5 (up to five companies); the
earliest reported year is used. These columns are used ONLY to define the
outcome and never enter the predictor set.
"""
import numpy as np
import pandas as pd

from .data import align_raw_to_audited, clean_series

FOUNDING_YEAR_COLS = [f"Q27#2_{k}" for k in range(1, 6)]


def survey_year(raw: pd.DataFrame) -> int:
    start = pd.to_datetime(raw.iloc[:, 0], errors="coerce")
    return int(start.dt.year.mode()[0])


def first_founding_year(raw: pd.DataFrame) -> pd.Series:
    years = pd.DataFrame({c: pd.to_numeric(clean_series(raw[c]), errors="coerce")
                          for c in FOUNDING_YEAR_COLS})
    return years.min(axis=1)


def build_outcome(audited, raw, population="undergrad", horizon=None,
                  exclude_pregrad_founders=False, missing_year="exclude"):
    """Return (mask, y): boolean row mask over `audited` and the 0/1 target
    for the selected rows.

    horizon=None            -> 'ever founded'.
    exclude_pregrad_founders-> drop founders whose first company predates graduation.
    missing_year            -> for founders with no founding year:
                               'exclude' (default), 'positive' or 'negative'
                               (the last two give the bounds of the exclusion).
    """
    raw = align_raw_to_audited(raw, audited)
    founder = audited["is_entrepreneur"].values == 1
    mask = np.ones(len(audited), dtype=bool)
    if population == "undergrad":
        mask &= (audited["Degree_Level"] == "Profesional").values
    elif population != "all":
        raise ValueError("population must be 'undergrad' or 'all'")

    if horizon is None:
        return mask, audited["is_entrepreneur"].values[mask].astype(int)

    sy = survey_year(raw)
    gy = audited["Graduation_Year"]
    first = first_founding_year(raw)
    no_year = founder & first.isna().values
    mask &= gy.notna().values & (gy <= sy - horizon).values
    if missing_year == "exclude":
        mask &= ~no_year
    if exclude_pregrad_founders:
        mask &= ~(founder & (first < gy).values)
    y = (founder & (first <= gy + horizon).values).astype(int)
    if missing_year == "positive":
        y = np.where(no_year, 1, y)
    return mask, y[mask]
