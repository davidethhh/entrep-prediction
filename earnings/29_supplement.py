"""Generate the supplement tables (LaTeX) from data and results: crosswalk, codebook with tiers and missingness,
reporters vs non-reporters, LR coefficients, k-selection, k-prototypes profiles."""
import pandas as pd, numpy as np, json, os, re
D = "/home/claude/paper2/data"; O = "/home/claude/paper2/earnings/results"; T = "/home/claude/paper2/earnings/jbd/supp_tables"; os.makedirs(T, exist_ok=True)
tiers = json.load(open(f"{O}/tiers.json"))
def esc(x): return str(x).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")
def w(n, s): open(f"{T}/{n}.tex", "w").write(s)
# S1 crosswalk: harmonized variable -> 2023 item (code) / 2018 column (index) / tier
cb80 = pd.read_csv(f"{D}/codebook80.csv"); cb75 = pd.read_csv(f"{D}/codebook75.csv")
def q80(code): r = cb80[cb80.code == code]; return (r.text.iloc[0] if len(r) else "")[:70]
X = [("Gender", "T0", "Gender (institutional record)", "Usted es"), ("Campus", "T0", "Campus (record)", "Campus"), ("Program", "T0", "Program (record)", "Nombre programa"),
     ("School", "T0", "School (record)", "Escuela"), ("Graduation\\_Year", "T0", "Graduation year (record)", "A\\~no en que egres\\'o"), ("Age", "T0", "Q1.1 age", "Edad"),
     ("Mexican", "T0", "Q2 nationality", "Nacionalidad"), ("State\\_Before", "T0", "Q4 / Q4.1 country and state before studies", "Lugar donde viv\\'ia antes de ingresar"),
     ("Father\\_Education", "T0", "Q5 father's education", "Escolaridad del padre"), ("Mother\\_Education", "T0", "Q5 mother's education", "Escolaridad de la madre"),
     ("Father\\_Occ", "T0", "Q5.1 father's occupation at enrollment", "Ocupaci\\'on del padre al ingresar"), ("Mother\\_Occ", "T0", "Q5.1 mother's occupation at enrollment", "Ocupaci\\'on de la madre al ingresar"),
     ("Scholarship", "T0", "Q6 scholarship during studies", "Beca durante los estudios"), ("Scholarship\\_Pct", "T0", "Q6.1 scholarship percentage", "Porcentaje de beca"),
     ("GPA", "T1", "Alumni-office record: graduation GPA (Promedio)", "not available"), ("Failed\\_Units", "T1", "Alumni-office record: failed credit units", "not available"),
     ("FJ\\_position", "T2", "Q11\\#1\\_1 first-job position", "Puesto en el primer empleo"), ("FJ\\_sector", "T2", "Q11\\#2\\_1 first-job sector", "Sector del primer empleo"),
     ("FJ\\_size", "T2", "Q11.1\\#1\\_1 first-job organization size", "Tama\\~no de la empresa (primer empleo)"), ("FJ\\_start\\_year", "T2", "Q11.1\\#2\\_1 first-job start year", "A\\~no de ingreso al primer empleo"),
     ("FJ\\_years\\_after\\_grad", "T2", "derived: start year $-$ graduation year", "derived"), ("FJ\\_salary\\_pct", "T2", "Q12\\#1\\_1\\_1 first-job salary, rank within wave", "Ingreso mensual en el primer empleo, rank within wave"),
     ("FJ\\_abroad", "T2", "Q13\\#1\\_1 first-job country $\\ne$ Mexico", "Pa\\'is del primer empleo $\\ne$ M\\'exico"),
     ("income (outcome)", "--", "Q12\\#1\\_2\\_1 current gross monthly income", "Ingreso mensual actual (inflation-adjusted by survey team)"),
     ("founding (contrast)", "--", "Q23 founded since graduation; Q27\\#2 founding years", "\\textquestiondown Ha fundado alguna empresa? / a\\~no de fundaci\\'on")]
s = "\\begin{table}[h]\n\\caption{Crosswalk between the harmonized variables, the 2023 instrument items, and the 2018 instrument items.}\\label{tab:S1}\n\\small\\begin{tabular}{llp{5cm}p{5cm}}\n\\toprule\nVariable & Tier & 2023 wave & 2018 wave \\\\\n\\midrule\n"
for v, t, a, b in X: s += f"{v} & {t} & {a} & {b} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\footnotetext{Response options were translated and mapped one to one; first-job organization size was collapsed to the five bins of the 2018 instrument (self-employment, 1--10, 11--50, 51--100, more than 100 employees). Programs with fewer than 30 respondents were grouped as ``other'' inside each training fold.}\n\\end{table}\n"
w("tab_S1_crosswalk", s)
# S2 codebook: type, levels, missingness per wave
e80 = pd.read_parquet(f"{O}/earn80.parquet"); e80 = e80[e80.y_rel25.notna()]; e75 = pd.read_parquet(f"{O}/earn75.parquet"); e75 = e75[e75.y_rel25.notna()]
s = "\\begin{table}[h]\n\\caption{Codebook of the predictors: type, number of levels, and missingness in the analysis samples.}\\label{tab:S2}\n\\small\\begin{tabular}{llrrr}\n\\toprule\nVariable & Tier & Levels & Missing 2023 (\\%) & Missing 2018 (\\%) \\\\\n\\midrule\n"
for t in ["T0", "T1", "T3"]:
    for v in tiers[t]:
        typ = "numeric" if pd.api.types.is_numeric_dtype(e80[v]) else f"{e80[v].nunique()} levels"
        m80 = e80[v].isna().mean() * 100; m75 = e75[v].isna().mean() * 100 if v in e75 else np.nan
        s += f"{esc(v)} & {'T2' if t == 'T3' else t} & {typ} & {m80:.1f} & {'--' if np.isnan(m75) else f'{m75:.1f}'} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\end{table}\n"; w("tab_S2_codebook", s)
# S3 reporters vs non-reporters
s = "\\begin{table}[h]\n\\caption{Respondents with and without usable income, by wave.}\\label{tab:S3}\n\\begin{tabular}{lrrrr}\n\\toprule\n & \\multicolumn{2}{c}{2023} & \\multicolumn{2}{c}{2018} \\\\\n & Reporters & Non-reporters & Reporters & Non-reporters \\\\\n\\midrule\n"
r80 = pd.read_csv(f"{O}/reporters_vs_nonreporters_80.csv", index_col=0); r75 = pd.read_csv(f"{O}/reporters_vs_nonreporters_75.csv", index_col=0)
lab = {"Graduation_Year": "Mean graduation year", "Age": "Mean age", "Scholarship_Pct": "Mean scholarship (\\%)", "share_female": "Share women", "share_owner_now": "Share current owners"}
for k in r80.index:
    f = (lambda v: f"{v:.3f}") if k.startswith("share") else (lambda v: f"{v:.1f}")
    s += f"{lab[k]} & {f(r80.loc[k, 'reporters'])} & {f(r80.loc[k, 'non_reporters'])} & {f(r75.loc[k, 'reporters'])} & {f(r75.loc[k, 'non_reporters'])} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\end{table}\n"; w("tab_S3_reporters", s)
# S4 LR coefficients (top 15 positive, top 15 negative)
c = pd.read_csv(f"{O}/lr_coefficients.csv"); c["feature"] = c.feature.str.replace(r"^(num|cat)__", "", regex=True)
def pretty(f):
    f = f.replace("missingindicator_", "missing: ")
    return esc(f)
top = pd.concat([c.sort_values("coef").head(15), c.sort_values("coef").tail(15)])
s = "\\begin{table}[h]\n\\caption{Logistic-regression coefficients (standardized numeric predictors, one-hot categorical predictors; $C$ = 0.3) with 95\\% bootstrap confidence intervals, fifteen most negative and fifteen most positive (2023 wave, top-quartile target, Tiers 0+1+2).}\\label{tab:S4}\n\\small\\begin{tabular}{lrrr}\n\\toprule\nFeature & Coefficient & 2.5\\% & 97.5\\% \\\\\n\\midrule\n"
for _, r in top.iterrows(): s += f"{pretty(r.feature)[:60]} & {r.coef:.3f} & {r.lo:.3f} & {r.hi:.3f} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\end{table}\n"; w("tab_S4_lr", s)
# S5 k selection + S6 k-prototypes profiles
k = pd.read_csv(f"{O}/profiles_k_selection.csv")
s = "\\begin{table}[h]\n\\caption{Selection of the number of clusters for the $k$-prototypes typology (Tier 0 + Tier 2 variables, 2023 wave): silhouette on the encoded space and bootstrap stability (adjusted Rand index).}\\label{tab:S5}\n\\begin{tabular}{rrr}\n\\toprule\n$k$ & Silhouette & Stability (ARI) \\\\\n\\midrule\n"
for _, r in k.iterrows(): s += f"{int(r.k)} & {r.silhouette:.3f} & {r.stability_ari:.3f} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\end{table}\n"; w("tab_S5_kselect", s)
p = pd.read_csv(f"{O}/profiles_kprototypes.csv")
s = "\\begin{table}[h]\n\\caption{The three $k$-prototypes groups ($k$ = 3) in the 2023 wave and the 2018 respondents assigned to the same prototypes.}\\label{tab:S6}\n\\small\\begin{tabular}{llrrrrrr}\n\\toprule\nWave & Group & $n$ & Share & Top quartile & Founded $\\le$5 y & Women & Mean grad.\\ year \\\\\n\\midrule\n"
for _, r in p.iterrows(): s += f"{r.wave} & {int(r.profile)} & {int(r.n):,} & {r.share:.2f} & {r.top25_rate:.3f} & {r.founded_le5y_rate:.3f} & {r.female_share:.2f} & {r.mean_grad_year:.0f} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\end{table}\n"; w("tab_S6_kproto", s)
# S7 joint outcomes
j = pd.read_csv(f"{O}/joint_outcomes.csv"); j = j[~j.group.str.endswith("quantiles")]
G = {"founded_le5y": "Founded $\\le$5 y after graduation", "not_founded_le5y": "Did not found $\\le$5 y", "ever_founded": "Ever founded", "never_founded": "Never founded", "owner_now": "Current owner or partner", "employee_now": "Current employee"}
s = "\\begin{table}[h]\n\\caption{Earnings position by founding status.}\\label{tab:S7}\n\\begin{tabular}{llrrrr}\n\\toprule\nWave & Group & $n$ & Top quartile & Top decile & Median income (MXN) \\\\\n\\midrule\n"
for _, r in j.iterrows(): s += f"{2023 if r.survey == 80 else 2018} & {G[r.group]} & {int(r.n):,} & {r.top25_rate:.3f} & {r.top10_rate:.3f} & {int(r.median_income):,} \\\\\n"
s += "\\botrule\n\\end{tabular}\n\\end{table}\n"; w("tab_S7_joint", s)
print(sorted(os.listdir(T)))
