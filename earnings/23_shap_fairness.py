"""SHAP (OOF, TreeExplainer) grouped by block/variable, partial dependence, LR coefficients with CIs, and gender fairness at the top-25% threshold."""
import sys, json, ast, pandas as pd, numpy as np
sys.path.insert(0, "/home/claude/paper2/scripts"); from lib import preprocessor, SEED
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
import lightgbm as lgb, shap
O = "/home/claude/paper2/earnings/results"; tiers = json.load(open(f"{O}/tiers.json"))
d = pd.read_parquet(f"{O}/earn80.parquet"); d = d[d.y_rel25.notna()].reset_index(drop=True); y = d.y_rel25.astype(int).values
full = tiers["T0"] + tiers["T1"] + tiers["T3"]; X = d[full]
nc = pd.read_csv(f"{O}/nested_cv.csv"); bp = ast.literal_eval(nc[(nc.survey == 80) & (nc.target == "y_rel25") & (nc.set == "T0+T1+T3") & (nc.model == "LGBM")].best_params.iloc[0])
m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=2, **bp)
shap_var = np.zeros((len(y), len(full))); oof = np.zeros(len(y))
def var_of(n):
    n = n.split("__", 1)[1].replace("missingindicator_", "")
    for v in sorted(full, key=len, reverse=True):
        if n.startswith(v): return v
    return n
for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
    pre = preprocessor(X.iloc[tr], scale=False); A = pre.fit_transform(X.iloc[tr]); B = pre.transform(X.iloc[te])
    mod = m.fit(A, y[tr]); oof[te] = mod.predict_proba(B)[:, 1]
    sv = shap.TreeExplainer(mod).shap_values(B); sv = sv[1] if isinstance(sv, list) else sv
    names = pre.get_feature_names_out(); idx = [full.index(var_of(n)) for n in names]
    for j, k in enumerate(idx): shap_var[te, k] += sv[:, j]
by_var = pd.Series(np.abs(shap_var).mean(0), index=full); by_var = (by_var / by_var.sum()).sort_values(ascending=False)
block = {v: "T0" for v in tiers["T0"]}; block.update({v: "T1" for v in tiers["T1"]}); block.update({v: "T3" for v in tiers["T3"]})
by_block = by_var.groupby([block.get(v, v) for v in by_var.index]).sum()
print("SHAP share by variable:\n", by_var.round(3)); print("by block:\n", by_block.round(3))
by_var.rename("shap_share").to_csv(f"{O}/shap_by_variable.csv"); by_block.rename("shap_share").to_csv(f"{O}/shap_by_block.csv")
# program / school / gender / GPA partial effects (mean SHAP per level, top programs by n)
Xo = X.copy(); Xo["shap_Program"] = shap_var[:, full.index("Program")]
Xo["shap_School"] = shap_var[:, full.index("School")]
Xo["shap_Gender"] = shap_var[:, full.index("Gender")]
Xo["shap_GPA"] = shap_var[:, full.index("GPA")]; Xo["shap_FJsal"] = shap_var[:, full.index("FJ_salary_pct")]
Xo["y"] = y
prog = Xo.groupby("Program").agg(n=("y", "size"), rate=("y", "mean"), mean_shap=("shap_Program", "mean")).query("n >= 100").sort_values("mean_shap"); prog.to_csv(f"{O}/pd_program.csv"); print(prog.round(3).head(8)); print(prog.round(3).tail(8))
Xo.groupby("School").agg(n=("y", "size"), rate=("y", "mean"), mean_shap=("shap_School", "mean")).to_csv(f"{O}/pd_school.csv")
print(Xo.groupby("Gender").agg(n=("y", "size"), rate=("y", "mean"), mean_shap=("shap_Gender", "mean")).round(3))
Xo["gpa_bin"] = pd.cut(Xo.GPA, [0, 80, 85, 90, 95, 101]); print(Xo.groupby("gpa_bin", observed=True).agg(n=("y", "size"), rate=("y", "mean"), mean_shap=("shap_GPA", "mean")).round(3))
Xo["fj_bin"] = pd.cut(Xo.FJ_salary_pct, [0, .2, .4, .6, .8, 1.0]); print(Xo.groupby("fj_bin", observed=True).agg(n=("y", "size"), rate=("y", "mean"), mean_shap=("shap_FJsal", "mean")).round(3))
Xo[["Program", "School", "Gender", "GPA", "FJ_salary_pct", "shap_Program", "shap_School", "shap_Gender", "shap_GPA", "shap_FJsal", "y"]].to_csv(f"{O}/shap_rows.csv", index=False)
# LR coefficients with bootstrap CIs (full data, scaled)
pre = preprocessor(X, scale=True); A = pre.fit_transform(X); nm = pre.get_feature_names_out(); lr = LogisticRegression(C=0.3, max_iter=5000).fit(A, y)
rng = np.random.RandomState(SEED); boots = []
for _ in range(200):
    i = rng.randint(0, len(y), len(y)); boots.append(LogisticRegression(C=0.3, max_iter=5000).fit(A[i], y[i]).coef_[0])
boots = np.array(boots); coef = pd.DataFrame({"feature": nm, "coef": lr.coef_[0], "lo": np.percentile(boots, 2.5, 0), "hi": np.percentile(boots, 97.5, 0)}).sort_values("coef"); coef.to_csv(f"{O}/lr_coefficients.csv", index=False)
print(coef.head(10)); print(coef.tail(10))
# fairness by gender at top-25% threshold (predict top 25.9% of scores), with and without gender
def fair(oofp, tag):
    thr = np.quantile(oofp, 1 - y.mean()); pred = (oofp >= thr).astype(int); out = {}
    for g in ["M", "F"]:
        i = (d.Gender == g).values; tn, fp, fn_, tp = confusion_matrix(y[i], pred[i]).ravel()
        out[g] = dict(n=int(i.sum()), base_rate=float(y[i].mean()), selection_rate=float(pred[i].mean()), tpr=tp / (tp + fn_), fpr=fp / (fp + tn), ppv=tp / (tp + fp), auc=roc_auc_score(y[i], oofp[i]))
    r = pd.DataFrame(out).T; r["model"] = tag; print(tag); print(r.round(3)); return r
f1 = fair(oof, "with_gender")
Xn = d[[c for c in full if c != "Gender"]]; oof2 = np.zeros(len(y))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xn, y):
    pre = preprocessor(Xn.iloc[tr], scale=False); oof2[te] = m.fit(pre.fit_transform(Xn.iloc[tr]), y[tr]).predict_proba(pre.transform(Xn.iloc[te]))[:, 1]
f2 = fair(oof2, "without_gender"); pd.concat([f1, f2]).to_csv(f"{O}/fairness_gender.csv")
