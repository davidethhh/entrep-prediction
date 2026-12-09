"""Per-model nested cross-validation (RQ1).

Outer loop: stratified K folds; each person is scored exactly once as test data.
Inner loop: hyperparameters chosen by CV on the outer TRAINING rows only.
So the reported performance never benefits from tuning on the test data.

Out-of-fold predictions are saved to results/nested/<tag>/<model>_oof.csv
for the ROC figure (script 08).

Run one model at a time (all folds), or one fold at a time for slow models:
    python scripts/04_nested_cv.py --model lr
    python scripts/04_nested_cv.py --model svm --fold 0
    python scripts/04_nested_cv.py --summarise
Primary (manuscript v2): undergraduates, --horizon 5 (default), cohorts <= 2018.
Secondary outcomes: --strict, --horizon 10, --horizon 0 (ever founded), --population all
"""
import argparse
import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from entrep import config as C
from entrep.data import load_audited, load_raw
from entrep.outcomes import build_outcome
from entrep.preprocessing import build_preprocessor

warnings.filterwarnings("ignore")

# name -> (estimator factory, needs scaling, list of param dicts)
MODELS = {
    "exposure_only": (lambda p: LogisticRegression(max_iter=3000), True, [{}]),
    "lr": (lambda p: LogisticRegression(max_iter=5000, **p), True,
           [{"C": c} for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)]),
    "svm": (lambda p: SVC(kernel="rbf", class_weight="balanced", random_state=C.SEED, **p), True,
            [{"C": c, "gamma": g} for c in (0.3, 1.0, 3.0) for g in (0.01, 0.03, "scale")]),
    "mlp": (lambda p: MLPClassifier(early_stopping=True, validation_fraction=0.15, n_iter_no_change=25, max_iter=400, random_state=C.SEED, **p), True,
            [{"hidden_layer_sizes": h, "alpha": a}
             for h, a in itertools.product([(32,), (64, 32)], [1e-4, 1e-3, 1e-2])]),
    "rf": (lambda p: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=C.SEED, **p), False,
           [{"min_samples_leaf": l, "max_features": f} for l in (10, 30, 80) for f in ("sqrt", 0.2)]),
    "hgb": (lambda p: HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1,
                                                     max_iter=1000, random_state=C.SEED, **p), False,
            list(ParameterSampler({"learning_rate": [0.02, 0.05, 0.1], "max_leaf_nodes": [7, 15, 31],
                                   "min_samples_leaf": [20, 50, 100], "l2_regularization": [0.0, 1.0, 5.0],
                                   "max_features": [0.6, 1.0]}, n_iter=10, random_state=C.SEED))),
}
ORDER = ["exposure_only", "lr", "svm", "mlp", "rf", "hgb"]


def tag_for(a):
    return f"{a.population}_h{a.horizon or 'ever'}" + ("strict" if a.strict else "")


def scores(pipe, X):
    """Continuous score for ranking metrics during tuning (SVC without probability)."""
    est = pipe[-1]
    if hasattr(est, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def make_pipe(model, params, numeric, categorical, probability=False):
    factory, scale, _ = MODELS[model]
    est = factory(params)
    if model == "svm" and probability:
        est.set_params(probability=True)
    return Pipeline([("p", build_preprocessor(numeric, categorical, scale)), ("m", est)])


def run_fold(model, k, X, y, numeric, categorical, outer_folds, inner_folds):
    outer = list(StratifiedKFold(outer_folds, shuffle=True, random_state=C.SEED).split(X, y))
    tr, te = outer[k]
    Xtr, ytr = X.iloc[tr], y.iloc[tr]
    grid = MODELS[model][2]
    best, best_auc = grid[0], -1
    if len(grid) > 1:
        for p in grid:
            a = []
            for itr, ite in StratifiedKFold(inner_folds, shuffle=True, random_state=C.SEED + 1).split(Xtr, ytr):
                pipe = make_pipe(model, p, numeric, categorical).fit(Xtr.iloc[itr], ytr.iloc[itr])
                a.append(roc_auc_score(ytr.iloc[ite], scores(pipe, Xtr.iloc[ite])))
            if np.mean(a) > best_auc:
                best, best_auc = p, np.mean(a)
    pipe = make_pipe(model, best, numeric, categorical, probability=True).fit(Xtr, ytr)
    p = pipe.predict_proba(X.iloc[te])[:, 1]
    yt = y.iloc[te].values
    top = p >= np.quantile(p, 0.9)
    metrics = {"model": model, "fold": k, "n_test": len(te),
               "roc_auc": roc_auc_score(yt, p), "pr_auc": average_precision_score(yt, p),
               "brier": brier_score_loss(yt, p), "brier_base": brier_score_loss(yt, np.full_like(p, ytr.mean())),
               "top10_precision": yt[top].mean(), "top10_lift": yt[top].mean() / yt.mean(),
               "base_rate": yt.mean(), "best_params": json.dumps(best), "inner_auc": best_auc}
    oof = pd.DataFrame({"row": te, "fold": k, "y": yt, "p": p})
    return metrics, oof


def summarise(outdir, tag):
    files = sorted(f for f in outdir.glob("*_fold*.csv") if not f.name.endswith("_oof.csv"))
    df = pd.concat([pd.read_csv(f) for f in files])
    rows = []
    for m in [o for o in ORDER if o in df.model.unique()]:
        d = df[df.model == m]
        r = {"model": m, "folds": len(d)}
        for c in ["roc_auc", "pr_auc", "brier", "top10_precision", "top10_lift"]:
            r[c] = f"{d[c].mean():.3f} ± {d[c].std(ddof=1):.3f}"
            r[c + "_mean"] = round(d[c].mean(), 4)
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(C.RESULTS / f"nested_cv_summary_{tag}.csv", index=False)
    print(t[["model", "folds", "roc_auc", "pr_auc", "brier", "top10_precision", "top10_lift"]].to_string(index=False))
    print(f"\nbase rate {df.base_rate.mean():.3f} | Brier of predicting base rate {df.brier_base.mean():.3f}")
    # assemble OOF predictions per model
    for m in df.model.unique():
        parts = sorted(outdir.glob(f"{m}_fold*_oof.csv"))
        if len(parts) == df[df.model == m].shape[0]:
            pd.concat([pd.read_csv(p) for p in parts]).sort_values("row").to_csv(outdir / f"{m}_oof.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--population", default="undergrad", choices=["undergrad", "all"])
    ap.add_argument("--horizon", type=int, default=C.PRIMARY_HORIZON, help="0 = ever founded")
    ap.add_argument("--strict", action="store_true", help="positives only if first founding is strictly after the graduation year")
    ap.add_argument("--outer-folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    tag = tag_for(a)
    outdir = C.RESULTS / "nested" / tag
    outdir.mkdir(parents=True, exist_ok=True)
    if a.summarise:
        return summarise(outdir, tag)

    aud = load_audited(C.DATA_AUDITED)
    raw, _ = load_raw(C.DATA_RAW)
    mask, y = build_outcome(aud, raw, a.population, a.horizon or None, strict_after_graduation=a.strict)
    categorical = C.categorical_for(a.population)
    numeric = ["Graduation_Year"] if a.model == "exposure_only" else C.NUMERIC
    categorical = [] if a.model == "exposure_only" else categorical
    X = aud.loc[mask, numeric + categorical].reset_index(drop=True)
    y = pd.Series(y)
    folds = [a.fold] if a.fold is not None else range(a.outer_folds)
    for k in folds:
        t = time.time()
        r, oof = run_fold(a.model, k, X, y, numeric, categorical, a.outer_folds, a.inner_folds)
        pd.DataFrame([r]).to_csv(outdir / f"{a.model}_fold{k}.csv", index=False)
        oof.to_csv(outdir / f"{a.model}_fold{k}_oof.csv", index=False)
        print(f"[{tag}] {a.model} fold {k}: AUC {r['roc_auc']:.4f}  ({time.time()-t:.0f}s)  params {r['best_params']}")


if __name__ == "__main__":
    main()
