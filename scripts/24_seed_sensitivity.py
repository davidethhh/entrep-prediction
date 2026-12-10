"""Seed sensitivity of the nested cross-validation (reviewer request).

Reruns the nested 5x3 cross-validation of the primary logistic regression with
five different fold assignments (seeds SEED+10 ... SEED+14) and records the pooled
out-of-fold AUC of each. The primary results (seed SEED) are not touched.
Output: results/seed_sensitivity_lr.csv
"""
import sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from entrep import config as C
from entrep.data import load_audited, load_raw
from entrep.outcomes import build_outcome
spec = importlib.util.spec_from_file_location("ncv", Path(__file__).with_name("04_nested_cv.py")); ncv = importlib.util.module_from_spec(spec); spec.loader.exec_module(ncv)

def pooled_auc(model, seed, X, y, numeric, categorical, outer_folds=5, inner_folds=3):
    p_all = np.zeros(len(y)); grid = ncv.MODELS[model][2]
    for tr, te in StratifiedKFold(outer_folds, shuffle=True, random_state=seed).split(X, y):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]; best, best_auc = grid[0], -1
        if len(grid) > 1:
            for p in grid:
                a = []
                for itr, ite in StratifiedKFold(inner_folds, shuffle=True, random_state=seed + 1).split(Xtr, ytr):
                    pipe = ncv.make_pipe(model, p, numeric, categorical).fit(Xtr.iloc[itr], ytr.iloc[itr])
                    a.append(roc_auc_score(ytr.iloc[ite], ncv.scores(pipe, Xtr.iloc[ite])))
                if np.mean(a) > best_auc: best, best_auc = p, np.mean(a)
        pipe = ncv.make_pipe(model, best, numeric, categorical, probability=True).fit(Xtr, ytr)
        p_all[te] = pipe.predict_proba(X.iloc[te])[:, 1]
    return roc_auc_score(y, p_all)

if __name__ == "__main__":
    aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW)
    mask, y = build_outcome(aud, raw, "undergrad", C.PRIMARY_HORIZON)
    categorical = C.categorical_for("undergrad"); numeric = C.NUMERIC
    X = aud.loc[mask, numeric + categorical].reset_index(drop=True); y = pd.Series(y)
    rows = [{"model": "lr", "seed": C.SEED + 10 + i, "roc_auc_pooled": round(pooled_auc("lr", C.SEED + 10 + i, X, y, numeric, categorical), 6)} for i in range(5)]
    out = pd.DataFrame(rows); out.to_csv(C.RESULTS / "seed_sensitivity_lr.csv", index=False); print(out.to_string(index=False))
    print("min %.4f max %.4f mean %.4f" % (out.roc_auc_pooled.min(), out.roc_auc_pooled.max(), out.roc_auc_pooled.mean()))
