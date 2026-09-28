"""RQ3: add progressively more contaminated raw-export columns to the
audited predictors and measure the AUC inflation.

Uses the same outcome and population as RQ1 (script 04) by default:
undergraduates, founded within 10 years of graduating.

Model settings are held FIXED across tiers (the configurations nested CV
selected for the clean model in script 04), so differences between tiers
reflect the information added, not re-tuning.
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from entrep import config as C
from entrep.data import align_raw_to_audited, clean_series, load_audited, load_raw
from entrep.evaluation import evaluate, summarise
from entrep.outcomes import build_outcome
from entrep.preprocessing import build_preprocessor
from entrep.tiers import define_tiers

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", default="undergrad", choices=["undergrad", "all"])
    ap.add_argument("--horizon", type=int, default=10, help="0 = ever founded")
    ap.add_argument("--repeats", type=int, default=C.N_REPEATS)
    a = ap.parse_args()

    aud = load_audited(C.DATA_AUDITED)
    raw, _ = load_raw(C.DATA_RAW)
    mask, y = build_outcome(aud, raw, a.population, a.horizon or None)
    raw = align_raw_to_audited(raw, aud).loc[mask].reset_index(drop=True)
    aud = aud.loc[mask].reset_index(drop=True)
    y = pd.Series(y)
    base_cat = [c for c in C.CATEGORICAL if not (a.population == "undergrad" and c == "Degree_Level")]
    print(f"population={a.population} horizon={a.horizon or 'ever'} n={len(y):,} base rate {y.mean():.3f}")

    models = {
        "LR": (LogisticRegression(C=0.03, max_iter=5000, random_state=C.SEED), True),
        "HGB": (HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=100,
                                               max_features=0.6, l2_regularization=1.0, early_stopping=True,
                                               max_iter=1000, random_state=C.SEED), False),
    }
    out = []
    for tier, (extra, desc) in define_tiers(raw.columns).items():
        X = aud[C.NUMERIC + base_cat].copy()
        for c in extra:
            X[c] = clean_series(raw[c]).values
        num = C.NUMERIC + [c for c in extra
                           if pd.to_numeric(X[c], errors="coerce").notna().sum()
                           > 0.9 * X[c].notna().sum() and X[c].nunique() > 10]
        cat = base_cat + [c for c in extra if c not in num]
        for c in num:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        for m, (est, sc) in models.items():
            r = summarise(evaluate(est, build_preprocessor(num, cat, sc), X, y, n_repeats=a.repeats), f"{tier}|{m}")
            out.append({"tier": tier, "description": desc, "model": m, "n_extra": len(extra),
                        "roc_auc": round(r["roc_auc_mean"], 4), "roc_auc_sd": round(r["roc_auc_sd"], 4),
                        "pr_auc": round(r["pr_auc_mean"], 4), "brier": round(r["brier_mean"], 4)})
            print(f"{tier:18s} {m:4s} AUC {out[-1]['roc_auc']:.4f} ± {out[-1]['roc_auc_sd']:.4f}")

    C.RESULTS.mkdir(exist_ok=True)
    tag = f"{a.population}_h{a.horizon or 'ever'}"
    pd.DataFrame(out).to_csv(C.RESULTS / f"contamination_gradient_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
