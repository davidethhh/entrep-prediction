"""Robustness checks for the primary result (undergraduates, 5-year outcome (manuscript v2)).

Parts (run one or all):
  decade      AUC of the tuned LR/HGB within each graduation decade, on the
              primary outcome and on 'ever founded' -- exposure held roughly
              constant within a decade.
  (pre-graduation founders, missing-year bounds and the other outcome
   definitions moved to scripts/14_outcome_variants.py)
  noexposure  Primary outcome with Graduation_Year and Age removed.

Secondary outcomes per model are produced by script 04 with
--horizon 0 / --horizon 5 / --population all (see run_all.sh).

All parts use the tuned settings from script 04 held fixed, 5-fold CV,
2 repeats where the design allows.
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from entrep import config as C
from entrep.data import load_audited, load_raw
from entrep.evaluation import evaluate, oof_predictions, summarise
from entrep.outcomes import build_outcome
from entrep.preprocessing import build_preprocessor

warnings.filterwarnings("ignore")


def models():
    return {"LR": (LogisticRegression(random_state=C.SEED, **C.TUNED_LR), True),
            "HGB": (HistGradientBoostingClassifier(random_state=C.SEED, **C.TUNED_HGB), False)}


def cv_table(aud, mask, y, label, numeric, cat, repeats):
    X = aud.loc[mask, numeric + cat].reset_index(drop=True); y = pd.Series(y)
    rows = []
    for m, (est, sc) in models().items():
        r = summarise(evaluate(est, build_preprocessor(numeric, cat, sc), X, y, n_repeats=repeats), m)
        rows.append({"analysis": label, "model": m, "n": len(y), "base_rate": round(y.mean(), 6),
                     "roc_auc": round(r["roc_auc_mean"], 6), "roc_auc_sd": round(r["roc_auc_sd"], 6),
                     "pr_auc": round(r["pr_auc_mean"], 6), "brier": round(r["brier_mean"], 6)})
        print(f"{label:52s} {m:4s} n={len(y):6,} rate={y.mean():.3f} AUC {rows[-1]['roc_auc']:.4f} ± {rows[-1]['roc_auc_sd']:.4f}")
    return rows


def part_decade(aud, raw, cat, out):
    rows = []
    for horizon, lab in ((C.PRIMARY_HORIZON, "founded within 5 yrs"), (None, "ever founded")):
        mask, y = build_outcome(aud, raw, "undergrad", horizon)
        X = aud.loc[mask, C.NUMERIC + cat].reset_index(drop=True); y = pd.Series(y)
        dec = (aud.loc[mask, "Graduation_Year"].reset_index(drop=True) // 10 * 10)
        for m, (est, sc) in models().items():
            p = oof_predictions(est, build_preprocessor(C.NUMERIC, cat, sc), X, y)
            for d in sorted(dec.dropna().unique()):
                sel = (dec == d).values
                if sel.sum() < 300 or y[sel].nunique() < 2:
                    continue
                rows.append({"outcome": lab, "model": m, "decade": int(d), "n": int(sel.sum()),
                             "base_rate": round(y[sel].mean(), 6), "roc_auc": round(roc_auc_score(y[sel], p[sel]), 6)})
            rows.append({"outcome": lab, "model": m, "decade": "all", "n": len(y),
                         "base_rate": round(y.mean(), 6), "roc_auc": round(roc_auc_score(y, p), 6)})
    df = pd.DataFrame(rows); df.to_csv(out / "robustness_within_decade.csv", index=False)
    print(df.pivot_table(index=["outcome", "decade"], columns="model", values="roc_auc").round(3))


def part_pregrad(aud, raw, cat, out, repeats):
    rows = []
    m, y = build_outcome(aud, raw, "undergrad", C.PRIMARY_HORIZON)
    rows += cv_table(aud, m, y, "5-yr outcome, primary definition", C.NUMERIC, cat, repeats)
    m, y = build_outcome(aud, raw, "undergrad", C.PRIMARY_HORIZON, exclude_pregrad_founders=True)
    rows += cv_table(aud, m, y, "5-yr outcome, excl. founders who founded before graduating", C.NUMERIC, cat, repeats)
    pd.DataFrame(rows).to_csv(out / "robustness_pregrad_founders.csv", index=False)


def part_bounds(aud, raw, cat, out, repeats):
    rows = []
    for mode, lab in (("exclude", "no-year founders excluded (primary)"),
                      ("positive", "no-year founders counted as positive (upper bound)"),
                      ("negative", "no-year founders counted as negative (lower bound)")):
        m, y = build_outcome(aud, raw, "undergrad", C.PRIMARY_HORIZON, missing_year=mode)
        rows += cv_table(aud, m, y, lab, C.NUMERIC, cat, repeats)
    pd.DataFrame(rows).to_csv(out / "robustness_missing_year_bounds.csv", index=False)


def part_noexposure(aud, raw, cat, out, repeats):
    rows = []
    m, y = build_outcome(aud, raw, "undergrad", C.PRIMARY_HORIZON)
    rows += cv_table(aud, m, y, "5-yr outcome, all 15 predictors", C.NUMERIC, cat, repeats)
    rows += cv_table(aud, m, y, "5-yr outcome, without Graduation_Year and Age_At_Graduation", ["Scholarship_Pct"], cat, repeats)
    pd.DataFrame(rows).to_csv(out / "robustness_no_exposure.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["decade", "noexposure", "all"], default="all")
    ap.add_argument("--repeats", type=int, default=C.N_REPEATS)
    a = ap.parse_args()
    aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW)
    cat = C.categorical_for("undergrad")
    out = C.RESULTS; out.mkdir(exist_ok=True)
    if a.part in ("decade", "all"):
        part_decade(aud, raw, cat, out)
    if a.part in ("noexposure", "all"):
        part_noexposure(aud, raw, cat, out, a.repeats)


if __name__ == "__main__":
    main()
