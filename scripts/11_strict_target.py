"""Strict post-graduation target: positives only if the first company was
founded STRICTLY after the graduation year and within the window (same n as
the primary definition; founders at or before graduation count as 0).

Manuscript v2 specification (undergraduates, 5-year window, age at
graduation, tuned LR / HGB held fixed, repeated 5-fold CV for fold mean +- SD,
pooled out-of-fold predictions with a percentile bootstrap, and within-decade
AUC of the pooled predictions).

Outputs (results/):
  robustness_strict_target.csv          n, positives, base rate, fold AUC, pooled AUC [95% CI]
  robustness_strict_within_decade.csv   within-decade AUC, primary and strict targets
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from entrep import config as C
from entrep.academic import add_age_at_graduation
from entrep.data import load_audited, load_raw
from entrep.evaluation import evaluate, oof_predictions, summarise
from entrep.outcomes import build_outcome, first_founding_year, survey_year
from entrep.preprocessing import build_preprocessor
from entrep.data import align_raw_to_audited

warnings.filterwarnings("ignore")


def models():
    return {"GY": (LogisticRegression(random_state=C.SEED, **C.TUNED_LR), ["Graduation_Year"], [], True),
            "LR": (LogisticRegression(random_state=C.SEED, **C.TUNED_LR), C.NUMERIC_V2, None, True),
            "HGB": (HistGradientBoostingClassifier(random_state=C.SEED, **C.TUNED_HGB), C.NUMERIC_V2, None, False)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repeats", type=int, default=C.N_REPEATS)
    ap.add_argument("--boot", type=int, default=C.N_BOOT); a = ap.parse_args()
    aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW); sy = survey_year(raw)
    aud = add_age_at_graduation(aud, sy); cat = C.categorical_for("undergrad")
    rng = np.random.default_rng(C.SEED)
    rows, dec_rows = [], []
    for label, strict in (("founded within 5 yrs (primary)", False), ("strictly after graduation, within 5 yrs", True)):
        mask, y = build_outcome(aud, raw, "undergrad", 5, strict_after_graduation=strict); y = pd.Series(y)
        first = first_founding_year(align_raw_to_audited(raw, aud)); gy = aud["Graduation_Year"]
        lag = (first - gy)[mask].reset_index(drop=True)
        founder = aud["is_entrepreneur"].values[mask] == 1
        info = {"n": len(y), "positives": int(y.sum()), "base_rate": round(y.mean(), 4),
                "founders_before_graduation": int((founder & (lag < 0)).sum()),
                "founders_in_graduation_year": int((founder & (lag == 0)).sum())}
        print(f"\n## {label}: {info}")
        dec = (aud.loc[mask, "Graduation_Year"].reset_index(drop=True) // 10 * 10)
        idx = [rng.integers(0, len(y), len(y)) for _ in range(a.boot)]
        for m, (est, num, c, sc) in models().items():
            c = cat if c is None else c
            X = aud.loc[mask, num + c].reset_index(drop=True)
            r = summarise(evaluate(est, build_preprocessor(num, c, sc), X, y, n_repeats=a.repeats), m)
            p = oof_predictions(est, build_preprocessor(num, c, sc), X, y)
            bs = np.array([roc_auc_score(y.values[i], p[i]) for i in idx])
            rows.append({"target": label, "model": m, **info, "roc_auc": round(r["roc_auc_mean"], 4),
                         "roc_auc_sd": round(r["roc_auc_sd"], 4), "roc_auc_pooled": round(roc_auc_score(y, p), 4),
                         "ci_lo": round(np.percentile(bs, 2.5), 4), "ci_hi": round(np.percentile(bs, 97.5), 4),
                         "pr_auc": round(r["pr_auc_mean"], 4), "brier": round(r["brier_mean"], 4)})
            print(f"  {m:4s} AUC {rows[-1]['roc_auc']:.4f} ± {rows[-1]['roc_auc_sd']:.4f} pooled {rows[-1]['roc_auc_pooled']:.4f} [{rows[-1]['ci_lo']:.4f}, {rows[-1]['ci_hi']:.4f}]")
            if m == "GY":
                continue
            for d in sorted(dec.dropna().unique()):
                sel = (dec == d).values
                if sel.sum() < 300 or y[sel].nunique() < 2:
                    continue
                dec_rows.append({"target": label, "model": m, "decade": int(d), "n": int(sel.sum()),
                                 "base_rate": round(y[sel].mean(), 4), "roc_auc": round(roc_auc_score(y[sel], p[sel]), 4)})
            dec_rows.append({"target": label, "model": m, "decade": "all", "n": len(y),
                             "base_rate": round(y.mean(), 4), "roc_auc": round(roc_auc_score(y, p), 4)})
    pd.DataFrame(rows).to_csv(C.RESULTS / "robustness_strict_target.csv", index=False)
    dd = pd.DataFrame(dec_rows); dd.to_csv(C.RESULTS / "robustness_strict_within_decade.csv", index=False)
    print(dd.pivot_table(index=["target", "decade"], columns="model", values=["base_rate", "roc_auc"]).round(3))


if __name__ == "__main__":
    main()
