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

from .config import SURVEY_YEAR
from .data import align_raw_to_audited, clean_series

FOUNDING_YEAR_COLS = [f"Q27#2_{k}" for k in range(1, 6)]


def survey_year(raw: pd.DataFrame) -> int:
    start = pd.to_datetime(raw.iloc[:, 0], errors="coerce")
    sy = int(start.dt.year.mode()[0])
    assert sy == SURVEY_YEAR, f"export fielded in {sy}, config.SURVEY_YEAR = {SURVEY_YEAR}"
    return sy


def _num(raw, col):
    return pd.to_numeric(clean_series(raw[col]).replace({"More than 10": 11}), errors="coerce")


def seriousness_mask(raw: pd.DataFrame, kind: str) -> np.ndarray:
    """Stricter positive classes (manuscript, robustness vi):
    'active'  -> at least one founded company still in operation (Q25 >= 1)
    'sales'   -> company 1 reports positive last-year sales (Q28#1_1_1 > 0)
    'serial'  -> two or more companies founded (Q24 >= 2)"""
    if kind == "active":
        return (_num(raw, "Q25") >= 1).values
    if kind == "sales":
        return (_num(raw, "Q28#1_1_1") > 0).values
    if kind == "serial":
        return (_num(raw, "Q24") >= 2).values
    raise ValueError(kind)


def first_founding_year(raw: pd.DataFrame) -> pd.Series:
    years = pd.DataFrame({c: pd.to_numeric(clean_series(raw[c]), errors="coerce")
                          for c in FOUNDING_YEAR_COLS})
    return years.min(axis=1)


def build_outcome(audited, raw, population="undergrad", horizon=None,
                  exclude_pregrad_founders=False, missing_year="exclude",
                  strict_after_graduation=False, seriousness=None):
    """Return (mask, y): boolean row mask over `audited` and the 0/1 target
    for the selected rows.

    horizon=None            -> 'ever founded'.
    exclude_pregrad_founders-> True: drop founders whose first company predates graduation;
                               'at_or_before': also drop those who founded in the graduation year.
    missing_year            -> for founders with no founding year:
                               'exclude' (default), 'positive' or 'negative'
                               (the last two give the bounds of the exclusion).
    strict_after_graduation -> positives only if the first company was founded
                               STRICTLY after the graduation year (and within the
                               window); founders at or before graduation become 0.
                               Same n as the primary definition.
    seriousness             -> None, 'active', 'sales' or 'serial': keep the
                               positive class only for founders meeting the
                               stricter criterion (see seriousness_mask).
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
    if exclude_pregrad_founders == "at_or_before":  # drop founders whose first company dates from the graduation year or earlier
        mask &= ~(founder & (first <= gy).values)
    elif exclude_pregrad_founders:
        mask &= ~(founder & (first < gy).values)
    y = (founder & (first <= gy + horizon).values).astype(int)
    if strict_after_graduation:
        y = (founder & (first > gy).values & (first <= gy + horizon).values).astype(int)
    if seriousness is not None:
        y = (y.astype(bool) & seriousness_mask(raw, seriousness)).astype(int)
    if missing_year == "positive":
        y = np.where(no_year, 1, y)
    return mask, y[mask]
