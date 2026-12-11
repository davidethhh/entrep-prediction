"""Generate LaTeX tables for the JBD manuscript from the result CSVs. Output: earnings/jbd/tables/*.tex"""
import pandas as pd, numpy as np, os
O = "/home/claude/paper2/earnings/results"; T = "/home/claude/paper2/earnings/jbd/tables"; os.makedirs(T, exist_ok=True)
def w(name, s): open(f"{T}/{name}.tex", "w").write(s)
def ci(r): return f"{r.auc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]"
SET = {"T0": "T0", "T0+T1": "T0+T1", "T0+T1+T3": "T0+T1+T2", "T0+T3": "T0+T2", "exposure_only": "Exposure"}
LEG = "T0: fixed at graduation; T1: academic records; T2: first job; Exposure: graduation year and age only."
MOD = {"LR": "Logistic regression", "LGBM": "LightGBM", "HGB": "Hist.\\ gradient boosting"}
# Table 1: sample and income cleaning
log = pd.read_csv(f"{O}/income_cleaning_log.csv")
rows = [("Undergraduate respondents", "respondents"), ("Income item blank", "income_blank"), ("Income out of range ($\\le 0$ or $> 10^7$)", "income_out_of_range"), ("Usable income and graduation year", "income_usable"),
        ("Income, 10th percentile (MXN/month)", "p10"), ("Income, median", "p50"), ("Income, 90th percentile", "p90"), ("Top-quartile-within-cohort rate", "base_rel25"), ("Top-decile-within-cohort rate", "base_rel10"), ("Current owners among reporters", "owners_among_reporters")]
s = "\\begin{table}[!htbp]\n\\caption{Sample flow and income distribution by survey wave.}\\label{tab:sample}\n\\small\\begin{tabular}{lrr}\n\\toprule\n & 2023 wave & 2018 wave \\\\\n\\midrule\n"
for lab, k in rows:
    a, b = log.loc[log.wave == 80, k].iloc[0], log.loc[log.wave == 75, k].iloc[0]
    f = (lambda v: f"{v:.1%}".replace("%", "\\%")) if k.startswith("base") or k.startswith("owners") else (lambda v: f"{int(v):,}")
    s += f"{lab} & {f(a)} & {f(b)} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\footnotetext{Respondents without a graduation year (259 in 2023, 268 in 2018) are excluded from the usable sample. Cohorts are five-year graduation periods; cohorts before 1975 are pooled.}\n\\end{table}\n"; w("tab_sample", s)
# Table 2: nested CV
nc = pd.read_csv(f"{O}/nested_cv.csv")
SET2 = {"T0": "T0", "T0+T1": "T0+T1", "T0+T1+T3": "T0+T1+T2", "T0+T3": "T0+T2", "exposure_only": "Exposure"}
MOD2 = {"LR": "LR", "LGBM": "LGBM", "HGB": "HGB"}
s = "\\begin{table}[!htbp]\n\\caption{Nested cross-validation discrimination and calibration. Pooled out-of-fold AUC with 95\\% bootstrap confidence intervals; AUPRC; Brier score.}\\label{tab:nestedcv}\n\\small\\begin{tabular}{lllrrr}\n\\toprule\nWave, target & Features & Model & AUC [95\\% CI] & AUPRC & Brier \\\\\n\\midrule\n"
for (sv, tg), g in nc.groupby(["survey", "target"], sort=False):
    first = True
    for _, r in g.iterrows():
        lab = f"{2023 if sv == 80 else 2018}, {'top quartile' if tg == 'y_rel25' else 'top decile'}" if first else ""
        first = False
        s += f"{lab} & {SET2.get(r.set, r.set)} & {MOD2.get(r.model, MOD.get(r.model, r.model))} & {ci(r)} & {r.auprc:.3f} & {r.brier:.3f} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\footnotetext{T0: fixed at graduation; T1: academic records (2023 only); T2: first job; Exposure: graduation year and age only. LR: logistic regression; LGBM: LightGBM; HGB: histogram gradient boosting. Outer 5-fold stratified cross-validation, inner 3-fold grid search; seed 20260923. Positive rates: Table~\\ref{tab:sample}.}\n\\end{table}\n"; w("tab_nestedcv", s)
# Table 3: within-decade
wd = nc[(nc.survey == 80) & (nc.model == "LGBM")]
s = "\\begin{table}[!htbp]\n\\caption{Within-decade AUC (2023 wave, LightGBM): discrimination among respondents who graduated in the same decade.}\\label{tab:decade}\n\\small\\begin{tabular}{llrrrrr}\n\\toprule\nTarget & Feature set & Pooled & 1980s & 1990s & 2000s & 2010s \\\\\n\\midrule\n"
for _, r in wd.iterrows(): s += f"{'Top quartile' if r.target == 'y_rel25' else 'Top decile'} & {SET[r.set]} & {r.auc:.3f} & {r.dec1980:.3f} & {r.dec1990:.3f} & {r.dec2000:.3f} & {r.dec2010:.3f} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\footnotetext{" + LEG + "}\n\\end{table}\n"; w("tab_decade", s)
# Table 4: transfer
ts = pd.read_csv(f"{O}/transfer_sensitivity.csv"); tr = ts[ts.analysis.str.startswith("train")]
s = "\\begin{table}[!htbp]\n\\caption{Out-of-time validation: models fitted on one wave and scored on the other, with frozen preprocessing.}\\label{tab:transfer}\n\\small\\begin{tabular}{llllr}\n\\toprule\nDirection & Target & Feature set & Model & AUC [95\\% CI] \\\\\n\\midrule\n"
for _, r in tr.iterrows(): s += f"{'2023 to 2018' if r.analysis == 'train80_test75' else '2018 to 2023'} & {'Top quartile' if r.target == 'y_rel25' else 'Top decile'} & {SET[r.set]} & {MOD[r.model]} & {ci(r)} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\footnotetext{" + LEG + "}\n\\end{table}\n"; w("tab_transfer", s)
# Table 5: sensitivities
se = ts[ts.analysis == "sensitivity_80"]
LAB = {"employees_only": "Employees only (current owners excluded)", "owners_only": "Current owners only", "no_gender": "Gender removed", "no_program": "Program removed", "no_FJ_salary": "First-job salary removed", "T0_no_gender": "Tier 0 only, gender removed", "min_income_3000": "Minimum income 3,000 MXN", "min_income_5000": "Minimum income 5,000 MXN", "min_income_8000": "Minimum income 8,000 MXN", "min_income_3000_rel10": "Top decile, minimum income 3,000 MXN"}
s = "\\begin{table}[!htbp]\n\\caption{Sensitivity analyses (2023 wave, LightGBM, Tiers 0+1+2 unless stated, top-quartile target unless stated).}\\label{tab:sens}\n\\small\\begin{tabular}{lrr}\n\\toprule\nAnalysis & $n$ & AUC [95\\% CI] \\\\\n\\midrule\n"
for _, r in se.iterrows(): s += f"{LAB[r.set]} & {int(r.n_test):,} & {ci(r)} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\end{table}\n"; w("tab_sens", s)
# Table 6: contrast
c = pd.read_csv(f"{O}/contrast.csv", dtype={"survey": str}); c = c[c.model == "LGBM"]
s = "\\begin{table}[!htbp]\n\\caption{Earnings versus founding on the same respondents and the same predictors (LightGBM, pooled out-of-fold AUC). The first-job tier is shown for founding only as a comparison: it is not time-ordered for founding within five years of graduation.}\\label{tab:contrast}\n\\footnotesize\\begin{tabular}{llrrrl}\n\\toprule\nWave & Features & Top quartile & Top decile & Founding $\\le$5 y & Quartile $-$ founding [95\\% CI] \\\\\n\\midrule\n"
for sv in ["80", "75"]:
    for st in c[c.survey == sv].set.unique():
        g = c[(c.survey == sv) & (c.set == st)].set_index("target")
        d = g.loc["diff_y_rel25_minus_f5"]
        s += f"{2023 if sv == '80' else 2018} & {SET[st]} & {g.loc['y_rel25'].auc:.3f} & {g.loc['y_rel10'].auc:.3f} & {g.loc['y_f5'].auc:.3f} & {d.auc:+.3f} [{d.ci_lo:+.3f}, {d.ci_hi:+.3f}] \\\\\n"
n80 = int(c[(c.survey == "80") & (c.target == "y_rel25")].n.iloc[0]); n75 = int(c[(c.survey == "75") & (c.target == "y_rel25")].n.iloc[0])
s += f"\\botrule\n\\end{{tabular}}\n\\footnotetext{{Respondents with usable income and a defined founding outcome: $n$ = {n80:,} (2023), {n75:,} (2018). Paired bootstrap, 1,000 draws.}}\n\\end{{table}}\n"; w("tab_contrast", s)
# Table 7: SHAP shares
v = pd.read_csv(f"{O}/shap_by_variable.csv", index_col=0).iloc[:, 0]; b = pd.read_csv(f"{O}/shap_by_block.csv", index_col=0).iloc[:, 0]
NAME = {"Gender": "Gender", "FJ_salary_pct": "First-job salary (within-wave rank)", "FJ_years_after_grad": "Years from graduation to first job", "Graduation_Year": "Graduation year", "FJ_start_year": "First-job start year", "Father_Occ": "Father's occupation at enrollment", "School": "School", "FJ_sector": "First-job sector", "Campus": "Campus", "GPA": "Grade-point average", "FJ_size": "First-job organization size", "Age": "Age", "FJ_position": "First-job position", "Program": "Program", "State_Before": "Residence before studies", "Mother_Education": "Mother's education", "Father_Education": "Father's education", "Mother_Occ": "Mother's occupation at enrollment", "Scholarship_Pct": "Scholarship percentage", "Scholarship": "Scholarship", "Mexican": "Nationality", "Failed_Units": "Failed credit units", "FJ_abroad": "First job abroad"}
s = "\\begin{table}[!htbp]\n\\caption{Share of mean absolute SHAP value by variable and by tier (2023 wave, top-quartile target, LightGBM with Tiers 0+1+2, out-of-fold).}\\label{tab:shap}\n\\small\\begin{tabular}{lr}\n\\toprule\nVariable & Share (\\%) \\\\\n\\midrule\n"
for k, val in v.items(): s += f"{NAME.get(k, k)} & {val*100:.1f} \\\\\n"
s += "\\midrule\n"
TIERNAME = {'T0': 'Tier 0 (fixed at graduation)', 'T1': 'Tier 1 (academic records)', 'T3': 'Tier 2 (first job)', 'T2': 'Tier 2 (first job)'}
for k, val in b.items(): s += f"{{\\itshape {TIERNAME.get(k, k)}}} & {val*100:.1f} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\end{table}\n"; w("tab_shap", s)
# Table 8: fairness
f = pd.read_csv(f"{O}/fairness_gender.csv", index_col=0)
s = "\\begin{table}[!htbp]\n\\caption{Gender fairness of the top-quartile model at the threshold that selects the observed positive rate (2023 wave, out-of-fold).}\\label{tab:fair}\n\\small\\begin{tabular}{llrrrrrr}\n\\toprule\nModel & Group & $n$ & Base rate & Selection rate & TPR & PPV & AUC \\\\\n\\midrule\n"
for _, r in f.reset_index().iterrows(): s += f"{'With gender' if r.model == 'with_gender' else 'Without gender'} & {'Men' if r['index'] == 'M' else 'Women'} & {int(r.n):,} & {r.base_rate:.3f} & {r.selection_rate:.3f} & {r.tpr:.3f} & {r.ppv:.3f} & {r.auc:.3f} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\end{table}\n"; w("tab_fair", s)
# Table 9: SHAP pathways
p = pd.read_csv(f"{O}/profiles_shap_pathways.csv", index_col=0).sort_values("top25_rate", ascending=False)
s = "\\begin{table}[!htbp]\n\\caption{Pathways obtained by clustering respondents in SHAP space ($k$ = 3, silhouette 0.51; 2023 wave).}\\label{tab:pathways}\n\\footnotesize\\begin{tabular}{lrrrrr}\n\\toprule\nPathway & $n$ & Women (\\%) & FJ rank & Top quartile (\\%) & Founded $\\le$5 y (\\%) \\\\\n\\midrule\n"
names = {0: "High first-job salary", 1: "Men, other", 2: "Women, other"}
for i, r in p.iterrows(): s += f"{names[i]} & {int(r.n):,} & {r.female_share*100:.0f} & {r.mean_fj_salary_pct:.2f} & {r.top25_rate*100:.1f} & {r.founded_le5y_rate*100:.1f} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\end{table}\n"; w("tab_pathways", s)
print("tables written:", sorted(os.listdir(T)))
