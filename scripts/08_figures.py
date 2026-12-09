"""Manuscript figures (PDF + PNG, single-column width, print-safe).

  fig1_roc_curves         ROC per model, out-of-fold predictions from script 04
  fig2_contamination      AUC by contamination tier (LR and HGB), from script 03
  fig3_shap_importance    Mean |SHAP| per variable, LR and HGB side by side
  fig4_shap_direction     Direction: category effects for the top variables (HGB)
  fig5_subgroup_auc       LR out-of-fold AUC within subgroups with bootstrap CIs (script 15)
  fig6_within_decade      AUC within graduation decade, primary and strict targets (script 11)
  fig7_hazard             empirical hazard of first founding by year since graduation (script 16)
  figS3_calibration       reliability diagram, LR and HGB (script 04 OOF)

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
    order = ["T0_audited", "T1d_Q50_narrative_stripped", "T1d_Q50_narrative", "T1a_Q21_at_grad", "T1b_Q21_today", "T1c_Q46_network",
             "T2b_current_status", "T2a_career_trajectory", "T2_career", "T2_T1b_combined"]
    labels = ["T0: audited predictors only", "T1d': + free-text score,\noutcome words removed", "T1d: + free-text score (Q50)",
              "T1a: + competencies recalled\nas of graduation", "T1b: + competencies rated today",
              "T1c: + contacts made at Tec,\nstatus judged today", "T2b: + current employment status",
              "T2a: + career trajectory\n(without current status)", "T2: + career trajectory\nand current status",
              "T2+T1b: + career and\ntoday's competencies"]
    g = g[g.tier.isin(order)]
    fig, ax = plt.subplots(figsize=(W * 1.5, W * 1.1))
    y = np.arange(len(order))[::-1]
    for m, col, off in [("LR", PAL["blue"], 0.16), ("HGB", PAL["orange"], -0.16)]:
        d = g[g.model == m].set_index("tier").reindex(order)
        val = d.roc_auc_pooled.fillna(d.roc_auc) if "roc_auc_pooled" in d else d.roc_auc
        lo = (val - d.ci_lo).fillna(d.roc_auc_sd) if "ci_lo" in d else d.roc_auc_sd
        hi = (d.ci_hi - val).fillna(d.roc_auc_sd) if "ci_hi" in d else d.roc_auc_sd
        ax.errorbar(val, y + off, xerr=np.vstack([lo, hi]), fmt="o", color=col, ms=4.5, lw=0.8, capsize=1.5,
                    label=MODEL_STYLE["lr" if m == "LR" else "hgb"][0])
        for yy, v in zip(y + off, val):
            ax.text(v + 0.012, yy, f"{v:.3f}", va="center", fontsize=5.8, color=PAL["ink2"])
    ax.axvline(0.5, color="#c8c8c4", lw=0.6, ls=":")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.5)
    ax.axvline(float(g[(g.tier == "T0_audited") & (g.model == "LR")].roc_auc_pooled.iloc[0]), color=PAL["ink2"], lw=0.6, ls="--")
    ax.set_xlim(0.6, 0.86); ax.set_xlabel("Pooled out-of-fold ROC AUC (95% bootstrap CI; fold SD for text tiers)")
    ax.grid(axis="y", visible=False); ax.legend(loc="upper right", fontsize=6.5)
    save(fig, "fig2_contamination_gradient")


def fig_importance():
    lr = pd.read_csv(C.RESULTS / "shap" / "variable_importance_lr.csv")
    hg = pd.read_csv(C.RESULTS / "shap" / "variable_importance_hgb.csv")
    pretty = {"Father_Occupation_At_Enrollment": "Father's occupation at enrollment",
              "Mother_Occupation_At_Enrollment": "Mother's occupation at enrollment",
              "Age_At_Graduation": "Age at graduation", "Graduation_Year": "Graduation year",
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
    titles = ["Gender", "Father's occupation at enrollment", "School"]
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
    axes[1].set_xlabel("Mean SHAP value when the level is present (log-odds). Right-hand labels: five-year founding rate")
    fig.tight_layout()
    save(fig, "fig4_shap_direction")


def fig_subgroups(tag):
    d = pd.read_csv(C.RESULTS / f"subgroup_auc_{tag}.csv")
    allr = d[d.group == "All"].iloc[0]; d = d[d.group != "All"].copy()
    d = d[d.group != "Campus"]
    school = {"Arquitectura, Arte y Diseño": "Architecture, Art & Design", "Negocios": "Business",
              "Humanidades y Educación": "Humanities & Education", "Ciencias Sociales y Gobierno": "Social Sciences & Gov.",
              "Ingeniería y Ciencias": "Engineering & Sciences", "Medicina y Ciencias de la Salud": "Medicine & Health"}
    d["label"] = [f"{ {'Gender': 'Gender', 'School': 'School', 'decade': 'Decade'}[g]}: {school.get(l, {'F': 'Women', 'M': 'Men'}.get(l, l))}  (n={n:,}, rate {r:.0%})"
                  for g, l, n, r in zip(d.group, d.level, d.n, d.base_rate)]
    fig, ax = plt.subplots(figsize=(W * 1.6, W * 0.9))
    y = np.arange(len(d))[::-1]
    ax.axvspan(allr.ci_lo, allr.ci_hi, color="#e6e6e3", lw=0); ax.axvline(allr.roc_auc, color=PAL["ink2"], lw=0.8, ls="--")
    ax.errorbar(d.roc_auc, y, xerr=np.vstack([d.roc_auc - d.ci_lo, d.ci_hi - d.roc_auc]), fmt="o", color=PAL["blue"], ms=4, lw=0.8, capsize=1.5)
    ax.set_yticks(y); ax.set_yticklabels(d.label, fontsize=6.3); ax.set_xlabel("Out-of-fold ROC AUC, logistic regression (95% bootstrap CI)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig5_subgroup_auc")


def fig_decade():
    d = pd.read_csv(C.RESULTS / "robustness_strict_within_decade.csv")
    d = d[(d.decade != "all")].copy(); d["decade"] = d.decade.astype(int)
    fig, ax = plt.subplots(figsize=(W * 1.2, W * 0.8))
    for (o, m), col, ls in [(("founded within 5 yrs (primary)", "LR"), PAL["blue"], "-"), (("strictly after graduation, within 5 yrs", "LR"), PAL["blue"], "--"),
                            (("founded within 5 yrs (primary)", "HGB"), PAL["orange"], "-"), (("strictly after graduation, within 5 yrs", "HGB"), PAL["orange"], "--")]:
        s_ = d[(d.target == o) & (d.model == m)].sort_values("decade")
        if s_.empty: continue
        name = MODEL_STYLE["lr" if m == "LR" else "hgb"][0]
        ax.plot(s_.decade, s_.roc_auc, color=col, ls=ls, lw=1.4, marker="o", ms=3.5, label=f"{name}, {'primary' if 'primary' in o else 'strict'}")
    ax.set_xticks(sorted(d.decade.unique())); ax.set_xticklabels([f"{int(x)}s" for x in sorted(d.decade.unique())])
    ax.set_xlabel("Graduation decade"); ax.set_ylabel("ROC AUC within decade"); ax.set_ylim(0.55, 0.72); ax.legend(fontsize=6, loc="lower right", ncol=1)
    save(fig, "fig6_within_decade")


def fig_hazard():
    h = pd.read_csv(C.RESULTS / "hazard_by_year.csv"); hg = pd.read_csv(C.RESULTS / "hazard_by_year_gender.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W * 2.1, W * 0.85))
    ax = axes[0]
    for lab, col, off in (("excluded", PAL["blue"], -0.2), ("event at t = 0", PAL["gray"], 0.2)):
        s_ = h[(h.pregrad_founders == lab) & (h.period_int <= 20)]
        ax.bar(s_.period_int + off, s_.hazard, width=0.4, color=col, label=f"pre-graduation founders {lab}")
    ax.set_xlabel("Years since graduation"); ax.set_ylabel("Hazard of first founding"); ax.legend(fontsize=6); ax.set_title("(a) All undergraduate cohorts", fontsize=7.5, loc="left")
    ax = axes[1]
    for g, col in (("M", PAL["orange"]), ("F", PAL["aqua"])):
        s_ = hg[(hg.Gender == g) & (hg.period_int <= 20)]
        ax.plot(s_.period_int, s_.hazard, color=col, marker="o", ms=2.5, lw=1.2, label={"M": "Men", "F": "Women"}[g])
    ax.set_xlabel("Years since graduation"); ax.set_ylabel("Hazard of first founding"); ax.legend(fontsize=6); ax.set_title("(b) By gender, pre-graduation founders excluded", fontsize=7.5, loc="left")
    fig.tight_layout(); save(fig, "fig7_hazard")


def fig_calibration(tag):
    d = C.RESULTS / "nested" / tag
    fig, ax = plt.subplots(figsize=(W, W))
    for m in ("lr", "hgb"):
        f = d / f"{m}_oof.csv"
        if not f.exists(): continue
        o = pd.read_csv(f); b = pd.qcut(o.p, 10, labels=False, duplicates="drop")
        g = o.groupby(b).agg(p=("p", "mean"), y=("y", "mean"))
        lab, col = MODEL_STYLE[m]; ax.plot(g.p, g.y, marker="o", ms=3.5, lw=1.2, color=col, label=lab)
    ax.plot([0, 0.6], [0, 0.6], color="#c8c8c4", lw=0.6, ls=":"); ax.set_xlabel("Mean predicted probability (decile)"); ax.set_ylabel("Observed founding rate")
    ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.6); ax.legend(fontsize=6.5, loc="upper left"); save(fig, "figS3_calibration")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=f"undergrad_h{C.PRIMARY_HORIZON}")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    todo = {"roc": lambda: fig_roc(a.tag), "gradient": lambda: fig_gradient(a.tag), "importance": fig_importance, "direction": fig_direction,
            "subgroups": lambda: fig_subgroups(a.tag), "decade": fig_decade, "hazard": fig_hazard, "calibration": lambda: fig_calibration(a.tag)}
    for k, fn in todo.items():
        if a.only and k not in a.only: continue
        try:
            fn()
        except FileNotFoundError as e:
            print(f"skip {k}: {e}")


if __name__ == "__main__":
    main()
