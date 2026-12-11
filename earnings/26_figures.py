"""Figures for the earnings-vs-founding paper (matplotlib, grayscale-safe)."""
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "/home/claude/paper2/earnings/results"; F = "/home/claude/paper2/earnings/figures"; import os; os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
# Fig 1: ladder — earnings vs founding by tier, both waves
c = pd.read_csv(f"{O}/contrast.csv", dtype={"survey": str}); c = c[(c.model == "LGBM") & c.target.isin(["y_rel25", "y_f5"])]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True)
for ax, s, title in zip(axes, ["80", "75"], ["2023 wave", "2018 wave"]):
    d = c[c.survey == s]; sets = list(dict.fromkeys(d.set)); x = np.arange(len(sets))
    for tgt, lab, mk in [("y_rel25", "Top-quartile earnings (within cohort)", "o-"), ("y_f5", "Founding ≤5 y after graduation", "s--")]:
        v = [d[(d.set == st) & (d.target == tgt)].auc.iloc[0] for st in sets]; ax.plot(x, v, mk, color="k" if tgt == "y_rel25" else "gray", label=lab)
        for xi, vi in zip(x, v): ax.annotate(f"{vi:.3f}", (xi, vi), textcoords="offset points", xytext=(0, 6 if tgt == "y_rel25" else -12), ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([{"T0": "Pre-graduation", "T0+T1": "+ GPA", "T0+T1+T3": "+ first job", "T0+T3": "+ first job"}[st] for st in sets]); ax.set_title(title); ax.axhline(0.5, color="lightgray", lw=0.8)
    if s == "80": ax.set_ylabel("Pooled out-of-fold AUC")
axes[0].legend(frameon=False, fontsize=7, loc="lower right"); fig.text(0.5, -0.04, "Founding: the first-job tier is shown for comparison only; it is not time-ordered for founding within five years of graduation.", ha="center", fontsize=7, style="italic")
plt.tight_layout(); plt.savefig(f"{F}/fig1_ladder.png", dpi=300, bbox_inches="tight"); plt.savefig(f"{F}/fig1_ladder.pdf", bbox_inches="tight"); plt.close()
# Fig 2: SHAP shares (top 12) + block shares inset
v = pd.read_csv(f"{O}/shap_by_variable.csv", index_col=0).iloc[:, 0].sort_values().tail(12)
labels = {"Gender": "Gender", "FJ_salary_pct": "First-job salary (rank)", "FJ_years_after_grad": "Years graduation → first job", "Graduation_Year": "Graduation year", "FJ_start_year": "First-job start year", "Father_Occ": "Father's occupation at enrollment", "School": "School", "FJ_sector": "First-job sector", "Campus": "Campus", "GPA": "GPA", "FJ_size": "First-job organization size", "Age": "Age", "FJ_position": "First-job position", "Program": "Program", "State_Before": "State before studies", "Mother_Education": "Mother's education"}
fig, ax = plt.subplots(figsize=(5, 3.4)); ax.barh([labels.get(i, i) for i in v.index], v.values * 100, color=["gray" if i.startswith("FJ_") else "k" for i in v.index])
ax.set_xlabel("Share of mean |SHAP| (%)"); ax.set_title("Top-quartile earnings, 2023 wave", fontsize=9); plt.tight_layout(); plt.savefig(f"{F}/fig2_shap.png", dpi=300); plt.savefig(f"{F}/fig2_shap.pdf"); plt.close()
# Fig 3: gender gap by graduation decade (rates of top-quartile within cohort) + first-job salary persistence
d = pd.read_parquet(f"{O}/earn80.parquet"); d = d[d.y_rel25.notna()]; d["decade"] = (d.Graduation_Year // 10 * 10).clip(lower=1980)
g = d.groupby(["decade", "Gender"]).y_rel25.mean().unstack(); n = d.groupby(["decade", "Gender"]).size().unstack()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3))
ax = axes[0]; x = np.arange(len(g)); ax.bar(x - 0.18, g["M"] * 100, 0.36, color="k", label="Men"); ax.bar(x + 0.18, g["F"] * 100, 0.36, color="lightgray", edgecolor="k", label="Women")
ax.set_xticks(x); ax.set_xticklabels([f"{int(i)}s" for i in g.index]); ax.set_ylabel("% in top earnings quartile of own cohort"); ax.set_title("Gender gap by graduation decade (2023 wave)"); ax.legend(frameon=False, fontsize=7, loc="upper left")
d["fj_q"] = pd.qcut(d.FJ_salary_pct, 5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]); r = d.groupby("fj_q", observed=True).y_rel25.mean() * 100
ax = axes[1]; ax.bar(range(5), r.values, color="k"); ax.set_xticks(range(5)); ax.set_xticklabels(r.index, fontsize=7); ax.set_ylabel("% in top earnings quartile later"); ax.set_title("Persistence of first-job salary rank")
plt.tight_layout(); plt.savefig(f"{F}/fig3_gender_persistence.png", dpi=300); plt.savefig(f"{F}/fig3_gender_persistence.pdf"); plt.close()
print(g.round(3)); print(n); print(r.round(1))
