"""Earnings vs founding contrast: same rows (income reporters with defined y_f5), same predictors, every tier, both waves,
paired bootstrap differences; joint distribution of the two outcomes; founders' earnings."""
import sys, json, ast, pandas as pd, numpy as np
sys.path.insert(0, "/home/claude/paper2/scripts"); from lib import preprocessor, cv_eval, SEED
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
O = "/home/claude/paper2/earnings/results"; tiers = json.load(open(f"{O}/tiers.json"))
nc = pd.read_csv(f"{O}/nested_cv.csv")
def lgbm(s, sname):
    r = nc[(nc.survey.astype(str) == s) & (nc.target == "y_rel25") & (nc.set == sname) & (nc.model == "LGBM")]
    p = dict(n_estimators=600, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=2, num_leaves=15, min_child_samples=30)
    if len(r): p.update(ast.literal_eval(r.best_params.iloc[0]))
    return lgb.LGBMClassifier(**p)
rows = []; rng = np.random.RandomState(SEED)
for s in ["80", "75"]:
    d = pd.read_parquet(f"{O}/earn{s}.parquet"); d = d[d.y_rel25.notna() & d.y_f5.notna()].reset_index(drop=True)
    sets = {"T0": tiers["T0"], "T0+T1": tiers["T0"] + tiers["T1"], "T0+T1+T3": tiers["T0"] + tiers["T1"] + tiers["T3"]} if s == "80" else {"T0": tiers["T0"], "T0+T3": tiers["T0"] + tiers["T3"]}
    for sname, cols in sets.items():
        for mname in ["LGBM", "LR"]:
            oofs = {}
            for tgt in ["y_rel25", "y_rel10", "y_f5"]:
                y = d[tgt].astype(int).values
                mod = lgbm(s, sname) if mname == "LGBM" else LogisticRegression(C=0.3, max_iter=5000)
                r, oof = cv_eval(d[cols], y, mod, mname == "LR", return_oof=True); oofs[tgt] = (y, oof)
                rows.append(dict(survey=s, set=sname, model=mname, target=tgt, auc=r["auc"], n=len(y), base=float(y.mean())))
            for a in ["y_rel25", "y_rel10"]:
                ya, pa = oofs[a]; yf, pf = oofs["y_f5"]; diffs = []
                for _ in range(1000):
                    i = rng.randint(0, len(ya), len(ya)); diffs.append(roc_auc_score(ya[i], pa[i]) - roc_auc_score(yf[i], pf[i]))
                rows.append(dict(survey=s, set=sname, model=mname, target=f"diff_{a}_minus_f5", auc=roc_auc_score(ya, pa) - roc_auc_score(yf, pf), ci_lo=np.percentile(diffs, 2.5), ci_hi=np.percentile(diffs, 97.5), n=len(ya)))
            print(s, sname, mname, {r_["target"]: round(r_["auc"], 3) for r_ in rows[-5:]}, flush=True)
    pd.DataFrame(rows).to_csv(f"{O}/contrast.csv", index=False)
# joint distribution and founders' earnings (2023 and 2018)
jr = []
for s in ["80", "75"]:
    d = pd.read_parquet(f"{O}/earn{s}.parquet"); d = d[d.y_rel25.notna()].reset_index(drop=True)
    ct = pd.crosstab(d.y_f5.fillna(-1), d.y_rel25, normalize="index"); print(s, "P(top quartile | founded<=5y / not / undefined):\n", ct.round(3))
    f = pd.read_parquet(f"/home/claude/paper2/data/f{s}.parquet"); f = f[f.level == "Profesional"].set_index("ResponseId")
    d["ever"] = f.loc[d.ResponseId, "y_ever"].values
    for grp, m in [("founded_le5y", d.y_f5 == 1), ("not_founded_le5y", d.y_f5 == 0), ("ever_founded", d.ever == 1), ("never_founded", d.ever == 0), ("owner_now", d.owner_now == 1), ("employee_now", d.owner_now == 0)]:
        jr.append(dict(survey=s, group=grp, n=int(m.sum()), top25_rate=float(d.loc[m, "y_rel25"].mean()), top10_rate=float(d.loc[m, "y_rel10"].mean()), median_income=float(d.loc[m, "income"].median())))
    # founders' income dispersion
    for grp, m in [("owner_now", d.owner_now == 1), ("employee_now", d.owner_now == 0)]:
        q = d.loc[m, "income"].quantile([.1, .25, .5, .75, .9]); jr.append(dict(survey=s, group=grp + "_quantiles", n=int(m.sum()), p10=q[.1], p25=q[.25], p50=q[.5], p75=q[.75], p90=q[.9]))
pd.DataFrame(jr).to_csv(f"{O}/joint_outcomes.csv", index=False); print(pd.DataFrame(jr).round(3).to_string())
