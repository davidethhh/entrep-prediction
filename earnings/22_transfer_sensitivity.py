"""Out-of-time transfer (2023->2018, 2018->2023), sensitivities, and the founding contrast. Uses the tuned LightGBM config family (num_leaves 15, mcs 30 unless nested_cv.csv says otherwise)."""
import sys, json, ast, pandas as pd, numpy as np
sys.path.insert(0, "/home/claude/paper2/scripts"); from lib import preprocessor, cv_eval, bootstrap_auc_ci, SEED
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
import lightgbm as lgb
O = "/home/claude/paper2/earnings/results"; tiers = json.load(open(f"{O}/tiers.json"))
d80 = pd.read_parquet(f"{O}/earn80.parquet"); d80 = d80[d80.y_rel25.notna()].reset_index(drop=True)
d75 = pd.read_parquet(f"{O}/earn75.parquet"); d75 = d75[d75.y_rel25.notna()].reset_index(drop=True)
nc = pd.read_csv(f"{O}/nested_cv.csv")
def lgbm(params=None):
    p = dict(n_estimators=600, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=2, num_leaves=15, min_child_samples=30)
    if params: p.update(params)
    return lgb.LGBMClassifier(**p)
def best(s, tgt, sname):
    r = nc[(nc.survey.astype(str) == s) & (nc.target == tgt) & (nc.set == sname) & (nc.model == "LGBM")]
    return ast.literal_eval(r.best_params.iloc[0]) if len(r) else None
rows = []
SETS = {"T0": tiers["T0"], "T0+T3": tiers["T0"] + tiers["T3"]}
for tgt in ["y_rel25", "y_rel10"]:
    for sname, cols in SETS.items():
        for mname in ["LGBM", "LR"]:
            for a, b, an, bn in [(d80, d75, "80", "75"), (d75, d80, "75", "80")]:
                mod = lgbm(best(an, tgt, sname if sname == "T0" else ("T0+T1+T3" if an == "80" else "T0+T3"))) if mname == "LGBM" else LogisticRegression(C=0.3, max_iter=5000)
                pre = preprocessor(a[cols], scale=(mname == "LR")); A = pre.fit_transform(a[cols]); B = pre.transform(b[cols])
                p = clone(mod).fit(A, a[tgt].astype(int)).predict_proba(B)[:, 1]; yb = b[tgt].astype(int).values
                lo, hi = bootstrap_auc_ci(yb, p, B=1000)
                rows.append(dict(analysis=f"train{an}_test{bn}", target=tgt, set=sname, model=mname, auc=roc_auc_score(yb, p), ci_lo=lo, ci_hi=hi, n_test=len(yb)))
                print(rows[-1], flush=True)
# sensitivities on 2023 wave, T0+T1+T3, LGBM (nested-best params), 5-fold CV
full = tiers["T0"] + tiers["T1"] + tiers["T3"]; bp = best("80", "y_rel25", "T0+T1+T3"); m = lgbm(bp)
def sens(name, df, cols, tgt="y_rel25"):
    r, oof = cv_eval(df[cols], df[tgt].astype(int), m, False, return_oof=True); lo, hi = bootstrap_auc_ci(df[tgt].astype(int), oof, B=500)
    rows.append(dict(analysis="sensitivity_80", target=tgt, set=name, model="LGBM", auc=r["auc"], ci_lo=lo, ci_hi=hi, n_test=r["n"])); print(rows[-1], flush=True)
sens("employees_only", d80[d80.owner_now == 0], full); sens("owners_only", d80[d80.owner_now == 1], full)
sens("no_gender", d80, [c for c in full if c != "Gender"]); sens("no_program", d80, [c for c in full if c != "Program"])
sens("no_FJ_salary", d80, [c for c in full if c != "FJ_salary_pct"]); sens("T0_no_gender", d80, [c for c in tiers["T0"] if c != "Gender"])
for ms in [3000, 5000, 8000]: sens(f"min_income_{ms}", d80[d80.income >= ms], full)
sens("min_income_3000_rel10", d80[d80.income >= 3000], full, "y_rel10")
# founding contrast on the same rows (income reporters with a defined y_f5), T0 only, paired bootstrap
c = d80[d80.y_f5.notna()].reset_index(drop=True); y1 = c.y_f5.astype(int).values; y2 = c.y_rel25.astype(int).values
r1, o1 = cv_eval(c[tiers["T0"]], y1, lgbm(best("80", "y_rel25", "T0")), False, return_oof=True); r2, o2 = cv_eval(c[tiers["T0"]], y2, lgbm(best("80", "y_rel25", "T0")), False, return_oof=True)
rng = np.random.RandomState(SEED); diffs = []
for _ in range(1000):
    i = rng.randint(0, len(c), len(c)); diffs.append(roc_auc_score(y2[i], o2[i]) - roc_auc_score(y1[i], o1[i]))
rows.append(dict(analysis="contrast_same_rows_T0", target="y_f5", set="T0", model="LGBM", auc=r1["auc"], n_test=len(c)))
rows.append(dict(analysis="contrast_same_rows_T0", target="y_rel25", set="T0", model="LGBM", auc=r2["auc"], n_test=len(c)))
rows.append(dict(analysis="contrast_same_rows_T0", target="diff_rel25_minus_f5", set="T0", model="LGBM", auc=r2["auc"] - r1["auc"], ci_lo=np.percentile(diffs, 2.5), ci_hi=np.percentile(diffs, 97.5), n_test=len(c)))
print(rows[-3:]); pd.DataFrame(rows).to_csv(f"{O}/transfer_sensitivity.csv", index=False)
