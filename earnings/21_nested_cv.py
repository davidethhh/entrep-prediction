"""Nested CV (outer 5 / inner 3) for LR, LightGBM, HGB on y_rel25 and y_rel10, tiers T0, T0+T1, T0+T1+T3 (80) and T0, T0+T3 (75).
Saves OOF predictions, pooled AUC with bootstrap CI, AUPRC, Brier, calibration slope, within-decade AUC, exposure-only baseline."""
import sys, json, time, pandas as pd, numpy as np
sys.path.insert(0, "/home/claude/paper2/scripts"); from lib import preprocessor, bootstrap_auc_ci, SEED
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.base import clone
import lightgbm as lgb
O = "/home/claude/paper2/earnings/results"; tiers = json.load(open(f"{O}/tiers.json"))
GRIDS = {
    "LR": (LogisticRegression(max_iter=5000), {"C": [0.03, 0.1, 0.3, 1.0]}, True),
    "LGBM": (lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=2),
             {"num_leaves": [7, 15, 31], "min_child_samples": [30, 100]}, False),
    "HGB": (HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, early_stopping=True, validation_fraction=0.15, random_state=SEED),
            {"max_leaf_nodes": [7, 15, 31], "l2_regularization": [0.0, 1.0]}, False),
}
def calib_slope(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); lo = np.log(p / (1 - p)); return float(LogisticRegression(C=1e6, max_iter=1000).fit(lo[:, None], y).coef_[0, 0])
rows = []
for s in ["80", "75"]:
    d = pd.read_parquet(f"{O}/earn{s}.parquet"); d = d[d.y_rel25.notna()].reset_index(drop=True)
    sets = {"T0": tiers["T0"], "T0+T1": tiers["T0"] + tiers["T1"], "T0+T1+T3": tiers["T0"] + tiers["T1"] + tiers["T3"]} if s == "80" else {"T0": tiers["T0"], "T0+T3": tiers["T0"] + tiers["T3"]}
    sets["exposure_only"] = ["Graduation_Year", "Age"]
    for tgt in ["y_rel25", "y_rel10"]:
        y = d[tgt].astype(int).values; oofs = {"ResponseId": d.ResponseId.values, "y": y, "decade": (d.Graduation_Year // 10 * 10).values, "owner_now": d.owner_now.values}
        for sname, cols in sets.items():
            X = d[cols]
            for mname, (est, grid, scale) in GRIDS.items():
                if sname == "exposure_only" and mname != "LGBM": continue
                t = time.time(); oof = np.zeros(len(y)); best = []
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
                    pre = preprocessor(X.iloc[tr], scale=scale); A = pre.fit_transform(X.iloc[tr]); B = pre.transform(X.iloc[te])
                    gs = GridSearchCV(clone(est), grid, cv=StratifiedKFold(3, shuffle=True, random_state=SEED), scoring="roc_auc", n_jobs=1).fit(A, y[tr])
                    oof[te] = gs.best_estimator_.predict_proba(B)[:, 1]; best.append(gs.best_params_)
                oofs[f"{sname}|{mname}"] = oof; lo, hi = bootstrap_auc_ci(y, oof, B=1000)
                dec = oofs["decade"]; wd = {f"dec{dd}": roc_auc_score(y[dec == dd], oof[dec == dd]) for dd in [1980, 1990, 2000, 2010] if (dec == dd).sum() > 300}
                r = dict(survey=s, target=tgt, set=sname, model=mname, auc=roc_auc_score(y, oof), ci_lo=lo, ci_hi=hi, auprc=average_precision_score(y, oof), brier=brier_score_loss(y, oof),
                         calib_slope=calib_slope(y, oof), n=len(y), pos=int(y.sum()), base=float(y.mean()), p=X.shape[1], best_params=str(best[0]), secs=round(time.time() - t), **wd)
                rows.append(r); print(f"{s} {tgt} {sname:12s} {mname:4s} AUC={r['auc']:.3f} [{lo:.3f},{hi:.3f}] AUPRC={r['auprc']:.3f} slope={r['calib_slope']:.2f} {wd} ({r['secs']}s)", flush=True)
                pd.DataFrame(rows).to_csv(f"{O}/nested_cv.csv", index=False)
        pd.DataFrame(oofs).to_csv(f"{O}/oof_{s}_{tgt}.csv", index=False)
