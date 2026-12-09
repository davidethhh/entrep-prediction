"""Negative result: can any grouping, engineered feature, or interaction model
raise the clean AUC? (Undergraduates, 5-year outcome, manuscript v2.)

Design
  1. Split off a 20% stratified HOLDOUT that the search never touches.
  2. On the 80% development set, score every non-empty combination of the
     8 ESA-based variable blocks (255 combinations) by 5-fold CV AUC of the
     tuned logistic regression.
  3. Evaluate on the holdout: the full model, the search winner, the full
     model plus the 5 ESA engineered features, gradient boosting (which
     learns interactions), and boosting plus engineered features.
     Differences vs the full model get bootstrap 95% CIs on the holdout.

Outputs (results/feature_search/): block_search.csv, holdout_comparison.csv,
single_blocks.csv
"""
import argparse
import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from entrep import config as C
from entrep.data import load_audited, load_raw
from entrep.outcomes import build_outcome
from entrep.preprocessing import build_preprocessor

warnings.filterwarnings("ignore")

BLOCKS = {
    "COHORT": ["Graduation_Year", "Age_At_Graduation"],
    "PROGRAM": ["Program", "School"],
    "CAMPUS": ["Campus"],
    "GENDER": ["Gender"],
    "FAMILY_OCC": ["Father_Occupation_At_Enrollment", "Mother_Occupation_At_Enrollment"],
    "FAMILY_EDU": ["Father_Education", "Mother_Education"],
    "SCHOLARSHIP": ["Scholarship", "Scholarship_Pct"],
    "ORIGIN": ["Nationality", "Country_Before_Studies", "State_Before_Studies"],
}
NUMS = {"Graduation_Year", "Age_At_Graduation", "Scholarship_Pct"}
ENGINEERED = ["Parental_Entrepreneur", "First_Generation", "International_Origin", "STEM_School", "Business_School"]


def add_engineered(X):
    """The five features frozen in the exploratory (ESA) phase."""
    X = X.copy()
    owner = "Partner or owner of a company"
    X["Parental_Entrepreneur"] = ((X["Father_Occupation_At_Enrollment"] == owner) |
                                  (X["Mother_Occupation_At_Enrollment"] == owner)).map({True: "1", False: "0"})
    hi = {"University", "Postgraduate"}
    X["First_Generation"] = (~X["Father_Education"].isin(hi) & ~X["Mother_Education"].isin(hi)).map({True: "1", False: "0"})
    X["International_Origin"] = (~X["Country_Before_Studies"].astype(str).str.contains("xico", case=False)).map({True: "1", False: "0"})
    X["STEM_School"] = (X["School"] == "Ingeniería y Ciencias").map({True: "1", False: "0"})
    X["Business_School"] = (X["School"] == "Negocios").map({True: "1", False: "0"})
    return X


def split_cols(cols):
    return [c for c in cols if c in NUMS], [c for c in cols if c not in NUMS]


def lr_pipe(cols):
    num, cat = split_cols(cols)
    return Pipeline([("p", build_preprocessor(num, cat, True)),
                     ("m", LogisticRegression(random_state=C.SEED, **C.TUNED_LR))])


def hgb_pipe(cols):
    num, cat = split_cols(cols)
    return Pipeline([("p", build_preprocessor(num, cat, False)),
                     ("m", HistGradientBoostingClassifier(random_state=C.SEED, **C.TUNED_HGB))])


def cv_auc(X, y, cols):
    o = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(X, y):
        o[te] = lr_pipe(cols).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
    return roc_auc_score(y, o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["search", "holdout", "all"], default="all")
    ap.add_argument("--start", type=int, default=0, help="search: first combination index (for chunked runs)")
    ap.add_argument("--end", type=int, default=255, help="search: last combination index, exclusive")
    a = ap.parse_args()
    out = C.RESULTS / "feature_search"; out.mkdir(parents=True, exist_ok=True)

    aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW)
    mask, y = build_outcome(aud, raw, "undergrad", C.PRIMARY_HORIZON)
    X = add_engineered(aud.loc[mask].reset_index(drop=True)); y = pd.Series(y)
    Xd, Xh, yd, yh = train_test_split(X, y, test_size=0.2, stratify=y, random_state=C.SEED)
    print(f"n={len(y):,} dev={len(yd):,} holdout={len(yh):,} rate={y.mean():.3f}")

    names = list(BLOCKS)
    ALL = [v for b in BLOCKS.values() for v in b]

    if a.stage in ("search", "all"):
        combos = [c for k in range(1, len(names) + 1) for c in itertools.combinations(names, k)]
        rows = []
        for i in range(a.start, min(a.end, len(combos))):
            combo = combos[i]
            cols = [v for b in combo for v in BLOCKS[b]]
            rows.append({"i": i, "k": len(combo), "blocks": "+".join(combo), "dev_cv_auc": round(cv_auc(Xd, yd, cols), 5)})
            if i % 50 == 0:
                print(f"  {i}/{len(combos)} combinations")
        part = out / f"block_search_part_{a.start}_{a.end}.csv"
        pd.DataFrame(rows).to_csv(part, index=False)
        parts = pd.concat([pd.read_csv(f) for f in sorted(out.glob("block_search_part_*.csv"))]).drop_duplicates("i")
        if len(parts) < len(combos):
            print(f"\n{len(parts)}/{len(combos)} combinations done so far; run remaining chunks, then --stage holdout")
            return
        res = parts.sort_values("dev_cv_auc", ascending=False)
        res.to_csv(out / "block_search.csv", index=False)
        res[res.k == 1].to_csv(out / "single_blocks.csv", index=False)
        print("\nTop 5 combinations (dev CV):"); print(res.head(5).to_string(index=False))
        print("\nSingle blocks:"); print(res[res.k == 1].to_string(index=False))

    if a.stage in ("holdout", "all"):
        res = pd.read_csv(out / "block_search.csv")
        best_blocks = res.iloc[0]["blocks"].split("+")
        BEST = [v for b in best_blocks for v in BLOCKS[b]]
        rng = np.random.default_rng(C.SEED); B = rng.integers(0, len(yh), size=(1000, len(yh)))
        yv = yh.values

        def holdout(pipe_fn, cols):
            return pipe_fn(cols).fit(Xd[cols], yd).predict_proba(Xh[cols])[:, 1]

        def ci(pa, pb):
            d = [roc_auc_score(yv[i], pa[i]) - roc_auc_score(yv[i], pb[i]) for i in B]
            return np.mean(d), np.percentile(d, 2.5), np.percentile(d, 97.5)

        ref = holdout(lr_pipe, ALL)
        rows = [{"model": "Full model, all 8 blocks (LR)", "holdout_auc": roc_auc_score(yh, ref),
                 "diff_vs_full": 0.0, "ci_low": 0.0, "ci_high": 0.0}]
        for name, fn, cols in [
            (f"Search winner: {res.iloc[0]['blocks']} (LR)", lr_pipe, BEST),
            ("Full + 5 ESA engineered features (LR)", lr_pipe, ALL + ENGINEERED),
            ("Full, gradient boosting (interactions)", hgb_pipe, ALL),
            ("Full + engineered, gradient boosting", hgb_pipe, ALL + ENGINEERED),
        ]:
            p = holdout(fn, cols); dm, lo, hi = ci(p, ref)
            rows.append({"model": name, "holdout_auc": roc_auc_score(yh, p), "diff_vs_full": dm, "ci_low": lo, "ci_high": hi})
        t = pd.DataFrame(rows).round(4); t["n_holdout"] = len(yh); t["n_dev"] = len(yd); t.to_csv(out / "holdout_comparison.csv", index=False)
        print("\nHoldout comparison:"); print(t.to_string(index=False))


if __name__ == "__main__":
    main()
