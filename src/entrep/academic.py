"""Administrative academic records (alumni-office reply, Nov 2026) and the
manuscript-v2 age-at-graduation variable.

The office file keys every undergraduate respondent by the Qualtrics
`Response ID`. GPA (`Promedio`, 70-100 scale) carries two missing codes:
the literal 'SD' (sin dato) and the value 0, which cannot be a graduate's
average (passing grade 70); 1,254 of the 1,258 zeros also carry 0 failed
units and 93% belong to pre-2000 cohorts, where the office says records are
incomplete. Both codes -> NaN, and Failed_Units -> NaN on the same rows.
Both variables are fixed at graduation (audit class PRE).
"""
import numpy as np
import pandas as pd

from .config import DATA_ACADEMIC, ID_COL
from .data import add_age_at_graduation  # noqa: F401  (re-exported; scripts 10-11 import it from here)

SHEET_RECORDS = "Respuestas Profesional"
SHEET_REGISTRY = "Distrubución"  # sic, as delivered


def load_academic(path=DATA_ACADEMIC) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=SHEET_RECORDS, usecols=["Response ID", "Promedio", "Total Unidades Reprobadas"])
    df = df[df["Response ID"].notna()].rename(columns={"Response ID": ID_COL, "Promedio": "GPA_raw",
                                                       "Total Unidades Reprobadas": "Failed_Units_raw"})
    assert df[ID_COL].is_unique, "Response ID not unique in academic file"
    return df.reset_index(drop=True)


def merge_academic(audited: pd.DataFrame, academic: pd.DataFrame) -> pd.DataFrame:
    """Left-join on ResponseId; every undergraduate must match (assert)."""
    out = audited.merge(academic, on=ID_COL, how="left", validate="one_to_one")
    under = out["Degree_Level"] == "Profesional"
    assert out.loc[under, "GPA_raw"].notna().all(), "undergraduate rows without an academic record"
    gpa = pd.to_numeric(out["GPA_raw"], errors="coerce")
    fu = pd.to_numeric(out["Failed_Units_raw"], errors="coerce")
    code = np.where(out["GPA_raw"].astype(str).str.strip() == "SD", "SD",
                    np.where(gpa == 0, "ZERO", np.where(gpa.notna(), "OK", "NA")))
    out["GPA_missing_code"] = code
    out["GPA"] = gpa.mask(gpa == 0)
    out["Failed_Units"] = fu.mask(out["GPA"].isna())
    out["Failed_Units_raw"] = fu  # kept for the cleaning-log addendum only; never a predictor
    return out.drop(columns=["GPA_raw"])


def load_registry_tables(path=DATA_ACADEMIC) -> dict:
    """Registry (population) vs respondent counts by gender, school, campus and
    graduation year, transcribed from the office's distribution sheet."""
    sh = pd.read_excel(path, sheet_name=SHEET_REGISTRY, header=None)
    # Year blocks: columns B:C (registry) and L:M (respondents) hold year, count.
    def block(c0, c1, name):
        b = sh.iloc[:, [c0, c1]].dropna()
        b = b[pd.to_numeric(b.iloc[:, 0], errors="coerce").notna()]
        b.columns = ["year", name]
        b = b.astype({"year": int, name: int})
        return b[b.year >= 1940]
    years = block(1, 2, "registry").merge(block(11, 12, "respondents"), on="year", how="outer").fillna(0)
    gender = {"registry": {"F": 102326, "M": 140947}, "respondents": {"F": 9120, "M": 12591}}
    school = {"registry": {"Arquitectura, Arte y Diseño": 18281, "Ciencias Sociales y Gobierno": 18412,
                           "Humanidades y Educación": 10947, "Ingeniería y Ciencias": 108679,
                           "Medicina y Ciencias de la Salud": 5423, "Negocios": 88557},
              "respondents": {"Arquitectura, Arte y Diseño": 1566, "Ciencias Sociales y Gobierno": 1433,
                              "Humanidades y Educación": 1082, "Ingeniería y Ciencias": 10564,
                              "Medicina y Ciencias de la Salud": 349, "Negocios": 6715}}
    campus_reg = {"AGS": 1592, "CCM": 20197, "CCV": 951, "CDJ": 1821, "CEM": 23161, "CHI": 5628, "CHS": 412, "COB": 558,
                  "COL": 115, "CSF": 4639, "CVA": 3236, "GDL": 13102, "GYM": 916, "HGO": 1055, "IRA": 619, "LAG": 4247,
                  "LEO": 3411, "MAZ": 629, "MOR": 1103, "MTY": 80902, "PUE": 4625, "QRO": 12868, "SAL": 1897, "SIN": 1936,
                  "SLP": 3078, "SON": 2513, "TAM": 1948, "TOL": 6717, "ZAC": 1123}
    # Respondent codes HER and MRL are the registry's SON (Sonora Norte) and MOR (Morelia).
    campus_res = {"AGS": 181, "CCM": 2207, "CCV": 79, "CDJ": 102, "CEM": 2379, "CHI": 538, "CHS": 43, "COB": 29, "COL": 3,
                  "CSF": 708, "CVA": 355, "GDL": 1672, "GYM": 86, "SON": 268, "HGO": 162, "IRA": 59, "LAG": 389, "LEO": 339,
                  "MAZ": 34, "MOR": 133, "MTY": 7735, "PUE": 698, "QRO": 1645, "SAL": 182, "SIN": 170, "SLP": 339,
                  "TAM": 240, "TOL": 833, "ZAC": 98}
    return {"years": years, "gender": gender, "school": school,
            "campus": {"registry": campus_reg, "respondents": campus_res},
            "totals": {"registry_undergrad": 250347, "respondents_undergrad": 21711,
                       "registry_all": 292134, "respondents_all": 24115}}
