"""Outcome window and cohort composition (manuscript robustness v, Table windows).

For windows of 3, 5, 7 and 10 years and for 'ever founded', on (a) each
window's own sample (cohorts with >= H years of follow-up) and (b) the common
set of cohorts graduating <= SURVEY_YEAR - 10, report the AUC of:
  graduation year alone (linear logit), 5-year cohort dummies, decade dummies,
  a natural cubic spline of graduation year (5 knots), and the full tuned LR.
Repeated stratified 5-fold CV (N_REPEATS) with tuned settings held fixed;
fold mean +- SD and pooled out-of-fold AUC.

Output: results/robustness_windows.csv
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.impute import SimpleImputer

from entrep import config as C
from entrep.data import load_audited, load_raw
from entrep.evaluation import evaluate, oof_predictions, summarise
from entrep.outcomes import build_outcome
from entrep.preprocessing import build_preprocessor

warnings.filterwarnings("ignore")


def cohort_baselines():
    """(name, preprocessor over a DataFrame with Graduation_Year, scale flag)."""
    lr = lambda: LogisticRegression(random_state=C.SEED, **C.TUNED_LR)
    lin = build_preprocessor(["Graduation_Year"], [], True)
    five = Pipeline([("bin", FunctionTransformer(_bin, kw_args={"width": 5})), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    dec = Pipeline([("bin", FunctionTransformer(_bin, kw_args={"width": 10})), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    spl = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("spl", SplineTransformer(n_knots=5, degree=3, include_bias=False)), ("sc", StandardScaler())])
    return {"grad_year_linear": (lin, lr), "cohort_5yr_dummies": (five, lr), "decade_dummies": (dec, lr), "grad_year_spline": (spl, lr)}


def _bin(X, width=5):
    """Graduation year -> labelled bin; unseen bins are ignored by the encoder."""
    g = pd.to_numeric(pd.DataFrame(X).iloc[:, 0], errors="coerce")
    return (g // width * width).fillna(-1).astype(int).astype(str).to_frame()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repeats", type=int, default=C.N_REPEATS); a = ap.parse_args()
    aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW); cat = C.categorical_for("undergrad")
    common_max = C.SURVEY_YEAR - 10
    rows = []
    for H in (3, 5, 7, 10, None):
        for sample in ("own", "common"):
            mask, y = build_outcome(aud, raw, "undergrad", H)
            gyk = aud["Graduation_Year"].notna().values   # cohort baselines need a graduation year (ever-founded: 21,432)
            y = y[gyk[mask]]; mask = mask & gyk
            if sample == "common":
                gy = aud["Graduation_Year"].values
                keep = (gy <= common_max) & ~np.isnan(gy.astype(float))
                y = y[keep[mask]]; mask = mask & keep
            y = pd.Series(y); X = aud.loc[mask, C.NUMERIC + cat].reset_index(drop=True)
            info = {"window": "ever" if H is None else f"{H} yrs", "sample": "own sample" if sample == "own" else f"common cohorts (<= {common_max})",
                    "n": len(y), "base_rate": round(y.mean(), 4)}
            for name, (pre, mk) in cohort_baselines().items():
                Xg = X[["Graduation_Year"]]
                r = summarise(evaluate(mk(), pre, Xg, y, n_repeats=a.repeats), name)
                p = oof_predictions(mk(), pre, Xg, y)
                rows.append({**info, "model": name, "roc_auc": round(r["roc_auc_mean"], 4), "roc_auc_sd": round(r["roc_auc_sd"], 4), "roc_auc_pooled": round(roc_auc_score(y, p), 4)})
            pre = build_preprocessor(C.NUMERIC, cat, True)
            r = summarise(evaluate(LogisticRegression(random_state=C.SEED, **C.TUNED_LR), pre, X, y, n_repeats=a.repeats), "full_LR")
            p = oof_predictions(LogisticRegression(random_state=C.SEED, **C.TUNED_LR), pre, X, y)
            rows.append({**info, "model": "full_LR", "roc_auc": round(r["roc_auc_mean"], 4), "roc_auc_sd": round(r["roc_auc_sd"], 4), "roc_auc_pooled": round(roc_auc_score(y, p), 4)})
            print(f"{info['window']:6s} {info['sample']:28s} n={len(y):6,} rate={y.mean():.3f}  " +
                  "  ".join(f"{r_['model']}={r_['roc_auc']:.3f}" for r_ in rows[-5:]))
    df = pd.DataFrame(rows); df.to_csv(C.RESULTS / "robustness_windows.csv", index=False)
    print(df.pivot_table(index=["window", "sample", "n", "base_rate"], columns="model", values="roc_auc").round(3))


if __name__ == "__main__":
    main()
