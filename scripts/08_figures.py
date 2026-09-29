"""Manuscript figures (PDF + PNG, single-column width, print-safe).

  fig1_roc_curves         ROC per model, out-of-fold predictions from script 04
  fig2_contamination      AUC by contamination tier (LR and HGB), from script 03
  fig3_shap_importance    Mean |SHAP| per variable, LR and HGB side by side
  fig4_shap_direction     Direction: category effects for the top variables (HGB)
  fig5_within_decade      AUC within graduation decade, both outcomes

Colour: a colour-blind-safe palette (blue, orange, aqua, yellow, magenta, green)
in fixed order; identity is never colour-alone (every series is labelled).
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from entrep import config as C

PAL = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
       "magenta": "#e87ba4", "green": "#008300", "gray": "#8a8a86", "ink": "#0b0b0b", "ink2": "#52514e"}
MODEL_STYLE = {"lr": ("Logistic regression", PAL["blue"]), "hgb": ("Gradient boosting", PAL["orange"]),
               "rf": ("Random forest", PAL["aqua"]), "mlp": ("MLP", PAL["yellow"]),
               "svm": ("SVM (RBF)", PAL["magenta"]), "exposure_only": ("Graduation year only", PAL["gray"])}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": PAL["ink2"], "axes.labelcolor": PAL["ink"], "xtick.color": PAL["ink2"],
                     "ytick.color": PAL["ink2"], "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.5,
                     "legend.frameon": False, "figure.dpi": 150})
W = 3.5  # inches, single column


def save(fig, name):
    C.FIGURES.mkdir(exist_ok=True)
    fig.savefig(C.FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(C.FIGURES / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote", name)


def fig_roc(tag):
    d = C.RESULTS / "nested" / tag
    fig, ax = plt.subplots(figsize=(W, W))
    for m in ["lr", "rf", "hgb", "mlp", "svm", "exposure_only"]:
        f = d / f"{m}_oof.csv"
        if not f.exists():
            continue
        o = pd.read_csv(f)
        fpr, tpr, _ = roc_curve(o.y, o.p)
        lab, col = MODEL_STYLE[m]
        ax.plot(fpr, tpr, color=col, lw=1.4 if m != "exposure_only" else 1.0,
                ls="-" if m != "exposure_only" else "--", label=f"{lab} (AUC {roc_auc_score(o.y, o.p):.3f})")
    ax.plot([0, 1], [0, 1], color="#c8c8c4", lw=0.6, ls=":")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=6.5)
    save(fig, "fig1_roc_curves")


def fig_gradient(tag):
    g = pd.read_csv(C.RESULTS / f"contamination_gradient_{tag}.csv")
    order = ["T0_audited", "T1d_Q50_narrative", "T1a_Q21_at_grad", "T1c_Q46_network", "T1b_Q21_today",
             "T2_career", "T2_T1b_combined", "T3_structural"]
    labels = ["Audited predictors only", "+ free-text narrative (Q50)", "+ competencies recalled\nas of graduation",
              "+ contacts made at Tec,\nstatus judged today", "+ competencies rated today",
              "+ career variables", "+ career and competencies\nrated today", "+ one item asked only\nof founders"]
    g = g[g.tier.isin(order)]
    fig, ax = plt.subplots(figsize=(W * 1.5, W * 1.1))
    y = np.arange(len(order))[::-1]
    for m, col, off in [("LR", PAL["blue"], 0.16), ("HGB", PAL["orange"], -0.16)]:
        d = g[g.model == m].set_index("tier").reindex(order)
        ax.errorbar(d.roc_auc, y + off, xerr=d.roc_auc_sd, fmt="o", color=col, ms=4.5, lw=0.8, capsize=1.5,
                    label=MODEL_STYLE["lr" if m == "LR" else "hgb"][0])
        for yy, v in zip(y + off, d.roc_auc):
            ax.text(v + 0.012, yy, f"{v:.3f}", va="center", fontsize=5.8, color=PAL["ink2"])
    ax.axvline(0.5, color="#c8c8c4", lw=0.6, ls=":")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlim(0.45, 1.02); ax.set_xlabel("ROC AUC (5-fold CV, mean ± SD)")
    ax.grid(axis="y", visible=False); ax.legend(loc="upper right", fontsize=6.5)
    save(fig, "fig2_contamination_gradient")


def fig_importance():
    lr = pd.read_csv(C.RESULTS / "shap" / "variable_importance_lr.csv")
    hg = pd.read_csv(C.RESULTS / "shap" / "variable_importance_hgb.csv")
    pretty = {"Father_Occupation_At_Enrollment": "Father's occupation at enrolment",
              "Mother_Occupation_At_Enrollment": "Mother's occupation at enrolment",
              "Cohort block (Graduation_Year + Age)": "Cohort (graduation year, age)",
              "Scholarship_Pct": "Scholarship %", "State_Before_Studies": "State before studies",
              "Country_Before_Studies": "Country before studies", "Father_Education": "Father's education",
              "Mother_Education": "Mother's education"}
    m = lr.merge(hg, on="variable", suffixes=("_lr", "_hgb"), how="outer").fillna(0)
    m["avg"] = (m.share_lr + m.share_hgb) / 2
    m = m.sort_values("avg").tail(12)
    fig, ax = plt.subplots(figsize=(W * 1.3, W * 1.05))
    y = np.arange(len(m)); h = 0.38
    ax.barh(y + h / 2, m.share_lr, h, color=PAL["blue"], label="Logistic regression")
    ax.barh(y - h / 2, m.share_hgb, h, color=PAL["orange"], label="Gradient boosting")
    ax.set_yticks(y); ax.set_yticklabels([pretty.get(v, v.replace("_", " ")) for v in m.variable], fontsize=7)
    ax.set_xlabel("Share of total mean |SHAP|"); ax.legend(loc="lower right", fontsize=7)
    ax.grid(axis="y", visible=False)
    save(fig, "fig3_shap_importance")


def fig_direction():
    e = pd.read_csv(C.RESULTS / "shap" / "category_effects_hgb.csv")
    school = {"Arquitectura, Arte y Diseño": "Architecture, Art & Design", "Negocios": "Business",
              "Humanidades y Educación": "Humanities & Education", "Ciencias Sociales y Gobierno": "Social Sciences & Government",
              "Ingeniería y Ciencias": "Engineering & Sciences", "Medicina y Ciencias de la Salud": "Medicine & Health Sciences"}
    panels = [("Gender", {"M": "Men", "F": "Women"}), ("Father_Occupation_At_Enrollment", {}), ("School", school)]
    titles = ["Gender", "Father's occupation at enrolment", "School"]
    fig, axes = plt.subplots(1, 3, figsize=(W * 2.2, W * 0.9), gridspec_kw={"width_ratios": [1, 2.3, 2.3]})
    for ax, (v, rename), t in zip(axes, panels, titles):
        d = e[(e.variable == v) & (e.n >= 300)].sort_values("mean_shap_when_present")
        lab = [rename.get(l, l).replace(" (federal, state or municipal)", "").replace(", which one?", "") for l in d.level]
        cols = [PAL["aqua"] if x >= 0 else PAL["orange"] for x in d.mean_shap_when_present]
        ax.barh(range(len(d)), d.mean_shap_when_present, color=cols, height=0.6)
        ax.set_yticks(range(len(d))); ax.set_yticklabels(lab, fontsize=6)
        ax.axvline(0, color=PAL["ink2"], lw=0.6)
        ax.set_title(t, fontsize=7.5, loc="left"); ax.grid(axis="y", visible=False)
        xmax = d.mean_shap_when_present.abs().max()
        ax.set_xlim(-xmax * 1.15, xmax * 1.7)
        for i, r in enumerate(d.outcome_rate):
            ax.text(xmax * 1.2, i, f"{r:.0%}", va="center", ha="left", fontsize=5.8, color=PAL["ink2"])
    axes[1].set_xlabel("Mean SHAP value when the level is present (log-odds). Right-hand labels: 10-year founding rate")
    fig.tight_layout()
    save(fig, "fig4_shap_direction")


def fig_decade():
    d = pd.read_csv(C.RESULTS / "robustness_within_decade.csv")
    d = d[(d.decade != "all")]
    d["decade"] = d.decade.astype(int)
    fig, ax = plt.subplots(figsize=(W * 1.2, W * 0.8))
    for (o, m), col, ls in [(("ever founded", "LR"), PAL["blue"], "--"), (("founded within 10 yrs", "LR"), PAL["blue"], "-"),
                            (("ever founded", "HGB"), PAL["orange"], "--"), (("founded within 10 yrs", "HGB"), PAL["orange"], "-")]:
        s = d[(d.outcome == o) & (d.model == m)].sort_values("decade")
        if s.empty:
            continue
        name = MODEL_STYLE["lr" if m == "LR" else "hgb"][0]
        ax.plot(s.decade, s.roc_auc, color=col, ls=ls, lw=1.4, marker="o", ms=3.5, label=f"{name}, {o}")
    ax.set_xlabel("Graduation decade"); ax.set_ylabel("ROC AUC within decade")
    ax.set_ylim(0.55, 0.75); ax.legend(fontsize=6, loc="upper left")
    save(fig, "fig5_within_decade")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="undergrad_h10")
    a = ap.parse_args()
    fig_roc(a.tag); fig_gradient(a.tag); fig_importance(); fig_direction(); fig_decade()


if __name__ == "__main__":
    main()
