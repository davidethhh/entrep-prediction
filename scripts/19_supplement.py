"""Build paper/supplement.tex (Supplementary Material) from results/ and the audit
sheet, plus the article's two static tables (paper/supp_static/) and the figures that
moved out of the main text. Objects are numbered S1, S2, ... and grouped by the article section they support;
the article refers to them by literal numbers (Table~S2, Figure~S3, ...), so if a
section is added or reordered here, update those literals in paper/main.tex
(scripts/21_check_manuscript.py verifies that every literal S-number exists here).

Run after scripts 03-18:  python scripts/19_supplement.py
"""
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from entrep import config as C
from entrep.data import align_raw_to_audited, clean_series, load_audited, load_raw
from entrep.outcomes import build_outcome
from entrep.tiers import define_tiers

warnings.filterwarnings("ignore")
R = C.RESULTS; OUT = C.ROOT / "paper" / "supplement.tex"; FIG = C.ROOT / "figures"
H = C.PRIMARY_HORIZON; PRIMARY = f"undergrad_h{H}"


def esc(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("$", r"\$"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def texminus(cell):
    """Negative numbers get a math minus; a signed zero at any precision prints as zero."""
    cell = re.sub(r"(?<![\w.])[-+]0\.0+(?![\d])", lambda m: m.group(0)[1:], cell)
    return re.sub(r"(?<![\w$\\-])-(?=\d)", "$-$", cell)


def sym(s):
    """ASCII operators carried in result files -> math symbols (applied after escaping)."""
    return s.replace(" x ", " $\\times$ ").replace("<=", "$\\le$").replace(">=", "$\\ge$").replace("+/-", "$\\pm$")


def tab(df, cols, header, caption, label, colspec=None, fmt=None, size="\\small", long=False):
    fmt = fmt or {}
    colspec = colspec or "l" * len(cols)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt: cells.append(fmt[c](v))
            elif isinstance(v, float): cells.append("---" if pd.isna(v) else f"{v:.3f}")
            else: cells.append(sym(esc(v)))
        rows.append(" & ".join(texminus(c) for c in cells) + "\\\\")
    body = "\n".join(rows)
    hdr = " & ".join(header) + "\\\\"
    if long:
        return (f"{size}\n\\begin{{longtable}}{{{colspec}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n{hdr}\n\\midrule\\endfirsthead\n"
                f"\\toprule\n{hdr}\n\\midrule\\endhead\n\\bottomrule\\endfoot\n{body}\n\\end{{longtable}}\n\\normalsize\n")
    return (f"\\begin{{table}}[htbp]\\centering{size}\n\\caption{{{caption}}}\\label{{{label}}}\\vspace{{3pt}}\n\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{hdr}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n\\normalsize\n")


def fig_incubator(aud, raw):
    """Figure S2: a founder-only item. Share of founders whose companies received ecosystem support (Q26)."""
    raw_a = align_raw_to_audited(raw, aud)
    mask, y = build_outcome(aud, raw, "undergrad", H)
    d = aud.loc[mask].reset_index(drop=True).assign(y=y)
    q26 = clean_series(raw_a["Q26"])[mask].reset_index(drop=True)
    f = d[d.y == 1].assign(inc=(q26[d.y == 1] == "Yes").astype(int))
    f["decade"] = (f.Graduation_Year // 10 * 10).astype(int).astype(str) + "s"
    by_dec = f.groupby("decade").inc.agg(["mean", "size"]); by_dec = by_dec[by_dec["size"] >= 100]
    by_school = f.groupby("School").inc.agg(["mean", "size"]); by_school = by_school[by_school["size"] >= 100].sort_values("mean")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.25]})
    axes[0].bar(by_dec.index, by_dec["mean"] * 100, color="#4C78A8"); axes[0].set_ylabel("Founders with ecosystem support (%)", fontsize=7); axes[0].set_title("(a) By graduation decade", fontsize=8, loc="left")
    for i, (m, n) in enumerate(zip(by_dec["mean"], by_dec["size"])): axes[0].text(i, m * 100 + 0.3, f"n={n:,}", ha="center", fontsize=6)
    school_en = {"Ingeniería y Ciencias": "Engineering and Sciences", "Negocios": "Business", "Arquitectura, Arte y Diseño": "Architecture, Art and Design",
                 "Humanidades y Educación": "Humanities and Education", "Ciencias Sociales y Gobierno": "Social Sciences and Government", "Medicina y Ciencias de la Salud": "Medicine and Health Sciences"}
    axes[1].barh([school_en.get(s, s) for s in by_school.index], by_school["mean"] * 100, color="#4C78A8"); axes[1].set_xlabel("Founders with ecosystem support (%)", fontsize=7); axes[1].set_title("(b) By school", fontsize=8, loc="left")
    for ax in axes: ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(FIG / "figS2_incubator_support.pdf"); fig.savefig(FIG / "figS2_incubator_support.png", dpi=200); plt.close(fig)
    pd.DataFrame({"item": ["founders in the primary sample", "founders reporting ecosystem support (incubator or Entrepreneurial Program)", "share with ecosystem support"],
                  "value": [len(f), int(f.inc.sum()), round(float(f.inc.mean()), 6)]}).to_csv(R / "incubator_support.csv", index=False)
    return f.inc.mean(), len(f), int(f.inc.sum())


def static(name):
    return (C.ROOT / "paper" / "supp_static" / name).read_text(encoding="utf-8")


def decade_table():
    d = pd.read_csv(R / "robustness_strict_within_decade.csv")
    d = d[d.decade != "all"].copy(); d["decade"] = d.decade.astype(str) + "s"
    pv = d.pivot_table(index=["decade", "n"], columns=["target", "model"], values="roc_auc").reset_index()
    pv.columns = ["decade", "n", "p_hgb", "p_lr", "s_hgb", "s_lr"] if list(pv.columns)[2][0].startswith("founded") else ["decade", "n", "s_hgb", "s_lr", "p_hgb", "p_lr"]
    pv = pv[["decade", "n", "p_lr", "p_hgb", "s_lr", "s_hgb"]]
    return tab(pv, list(pv.columns), ["Graduation decade", "$n$", "Primary, LR", "Primary, HGB", "Strict, LR", "Strict, HGB"],
               "Out-of-fold AUC of the pooled predictions evaluated within each graduation decade (models trained on all cohorts), primary target (founded within 5 years) and strict target (founded strictly after the graduation year, within 5 years).", "tab:S11_decade",
               fmt={"n": lambda v: f"{int(v):,}"})


def main():
    aud = load_audited(C.DATA_AUDITED); raw, cb = load_raw(C.DATA_RAW)
    inc_share, n_f, n_inc = fig_incubator(aud, raw)
    L = []
    L.append(r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\usepackage[margin=2.2cm]{geometry}
\usepackage{booktabs,longtable,graphicx,amsmath,placeins,needspace}\usepackage[natbibapa]{apacite}\usepackage[hidelinks]{hyperref}\AtBeginDocument{\providecommand{\doi}{}\renewcommand{\doi}[1]{\href{https://doi.org/#1}{\nolinkurl{#1}}}}
\renewcommand{\topfraction}{0.9}\renewcommand{\bottomfraction}{0.9}\renewcommand{\textfraction}{0.05}\renewcommand{\floatpagefraction}{0.75}
\graphicspath{{figures/}{./}}
\renewcommand{\thetable}{S\arabic{table}}\renewcommand{\thefigure}{S\arabic{figure}}
\title{Supplementary Material\\[4pt]\large Predicting Self-Reported Founding from Pre-Graduation Records: A Predictive Ceiling for a University Alumni Cohort}
\author{}\date{}
\begin{document}\maketitle
\noindent Tables and figures are numbered S1, S2, \ldots\ and grouped by the section of the article they support; the article cites each object by its number. Every table body except Tables~S1 and S6 (literature comparison and hyperparameter grids) is generated by \path{scripts/19_supplement.py} from the CSV files in \texttt{results/} of the analysis repository (\url{https://github.com/davidethhh/entrep-prediction}); the prose of the section ``Additional robustness checks'' is checked number by number against the same files by \path{scripts/21_check_manuscript.py}.
\tableofcontents
""")
    # Table S1: published Tec studies compared (static, from the article's literature review)
    L.append("\\section{Published studies of graduate entrepreneurship at Tecnol\\'ogico de Monterrey}")
    L.append(static("tec_precedents.tex"))
    # Table S2: representativeness, all categories
    L.append("\\section{Registry versus respondents, all categories}")
    rp = pd.read_csv(R / "representativeness.csv")
    L.append(tab(rp, ["dimension", "category", "registry_pct", "respondents_pct", "diff_pp", "response_rate_pct"], ["Dimension", "Category", "Registry \\%", "Respondents \\%", "Diff.\\ (pp)", "Response rate \\%"],
                 "Undergraduate alumni registry and survey respondents by gender, school, campus and graduation decade (alumni office tables). Response rates within a dimension use the registry records with a known value for that dimension (7,074 records lack gender, 48 school and 3,494 graduation year), so they differ slightly from the overall 8.7\\%. The office's tabulation counts 21,433 respondents by graduation decade; the cleaned survey file carries a graduation year for 21,432 undergraduates, the figure used in the article.", "tab:S2_repr",
                 fmt={"registry_pct": lambda v: f"{v:.1f}", "respondents_pct": lambda v: f"{v:.1f}", "diff_pp": lambda v: f"{v:+.1f}", "response_rate_pct": lambda v: f"{v:.1f}"}, size="\\scriptsize", long=True))
    # Table S3: participant characteristics (TRIPOD 13b)
    L.append("\\section{Participant characteristics}")
    pc = pd.read_csv(R / "participant_characteristics.csv")
    pc["predictor"] = pc["predictor"].str.replace("_", " ", regex=False)
    pc["predictor"] = pc["predictor"].where(pc["predictor"] != pc["predictor"].shift(), "")  # print each predictor name once
    L.append(tab(pc, ["predictor", "level", "n", "share", "founding_rate_5y"], ["Predictor", "Level", "$n$", "Share", "Founded within 5 yrs"],
                 "Distribution of the 15 pre-graduation predictors in the primary sample ($n$ = 16{,}792) and the five-year founding rate per level. Levels with fewer than 30 graduates are grouped, as in the model; numeric predictors are summarized by mean, SD and median.", "tab:S3_chars",
                 colspec="p{3cm}p{6.2cm}rrr", size="\\scriptsize", long=True,
                 fmt={"share": lambda v: f"{100*v:.1f}\\%", "founding_rate_5y": lambda v: "---" if pd.isna(v) else f"{100*v:.1f}\\%"}))
    L.append("\\FloatBarrier")
    # Tables S4-S5: audit dictionary and tiers
    L.append("\\section{Leakage-audit variable dictionary and tier membership}")
    ca = pd.read_excel(C.DATA_AUDITED, sheet_name="Column_Audit")
    order = ["PRE", "TARGET_SOURCE", "EXCLUDED_AMBIGUOUS", "OPEN_TEXT", "ENTREP_DETAIL", "POST_LEAKAGE", "REDUNDANT", "META"]
    ca["o"] = ca["class"].map({k: i for i, k in enumerate(order)}); ca = ca.sort_values(["o", "idx"])
    ca["question_text"] = ca.question_text.astype(str).str.replace(r"\s+", " ", regex=True).str.slice(0, 110)
    L.append("Each of the 226 columns of the raw export was read with its question text and assigned one class (Section~3.3 of the article). Columns are listed by class; question texts are truncated to 110 characters.\n")
    L.append(tab(ca, ["idx", "code", "question_text", "class"], ["\\#", "Code", "Question text", "Class"],
                 "Leakage-audit classification of the 226 columns of the raw export. Classes as in Table~1 of the article. Q1.1\\_1 (age at the survey) is PRE only after transformation to age at graduation (Section~3.3 of the article); the META fields IPAddress, LocationLatitude, LocationLongitude and ExternalReference were not used in any analysis.", "tab:S4_audit", colspec="rlp{8.4cm}l", size="\\scriptsize", long=True))
    tiers = define_tiers(raw.columns); rows = []
    for t, (cols, desc) in tiers.items():
        if not cols: continue
        for c in cols:
            q = cb.loc[cb.code == c, "question_text"]; rows.append({"tier": t, "code": c, "q": " ".join(str(q.iloc[0] if len(q) else "").split())[:100]})
    rows.append({"tier": "T1d_Q50_narrative", "code": "Q50", "q": "How has Tecnológico de Monterrey contributed to your life? (free text; TF-IDF logistic score, cross-fitted)"})
    L.append(tab(pd.DataFrame(rows), ["tier", "code", "q"], ["Tier", "Column", "Question text"], "Raw-export columns added in each contamination tier (Section~3.8 of the article).", "tab:S5_tiers", colspec="llp{10cm}", size="\\scriptsize", long=True))
    # ---------- S2: founder-only item figure ----------
    # Figure S1: founder-only item
    L.append("\\section{A founder-only item: ecosystem support}")
    L.append(f"Figure~\\ref{{fig:S1}} illustrates why the 33 \\textsc{{entrep\\_detail}} columns cannot enter the models: they are answered only by founders. Among the {n_f:,} founders in the primary sample, {n_inc:,} ({inc_share * 100:.1f}\\%) report that at least one company received support from the institution's entrepreneurship ecosystem (Q26); the item is informative about founders but undefined for everyone else.\n")
    L.append("\\begin{figure}[htbp]\\centering\\includegraphics[width=\\linewidth]{figS2_incubator_support.pdf}\\caption{Share of founders (primary sample) whose companies received ecosystem support, by graduation decade and school (groups with at least 100 founders).}\\label{fig:S1}\\end{figure}\n")
    # Table S6: hyperparameter grids (static, from the article)
    L.append("\\section{Hyperparameter grids and selected values}")
    L.append(static("grids.tex"))
    hp = pd.read_csv(R / "nested_cv_selected_hyperparameters.csv")
    rows_hp = "\n".join(f"{r.model} & {int(r.fold)} & {esc(r.selected)} & {r.roc_auc:.3f}\\\\" for r in hp.itertuples())
    panel = ("\\par\\medskip\\noindent\\footnotesize Values selected in each outer fold of the nested cross-validation (primary target). The fixed-setting analyses use, for LR, $C$ = 0.03 (selected in three folds) and, for HGB, the configuration of fold 0, which matches the value selected most often for every hyperparameter except $\\ell_2$ (1 in fold 0; 0 in three folds).\\par\\smallskip\n"
             "\\begin{tabular}{llp{8.2cm}r}\n\\toprule\nModel & Fold & Selected & Outer-fold AUC\\\\\n\\midrule\n" + rows_hp + "\n\\bottomrule\n\\end{tabular}\n")
    L[-1] = L[-1].replace("\\end{table}", panel + "\\end{table}")
    # Figure S2: ROC curves
    L.append("\\section{ROC curves}")
    L.append("\\begin{figure}[htbp]\\centering\\includegraphics[width=0.6\\linewidth]{fig1_roc_curves.pdf}\\caption{Out-of-fold ROC curves for the primary outcome (undergraduates, founded within five years of graduation), five classifiers and the graduation-year baseline.}\\label{fig:S2_roc}\\end{figure}\n")
    # Table S7, Figure S4: calibration
    L.append("\\section{Calibration}")
    cal = pd.read_csv(R / f"calibration_{PRIMARY}.csv")
    L.append(tab(cal, ["model", "mean_predicted", "observed", "slope", "intercept", "brier"], ["Model", "Mean predicted", "Observed", "Slope", "Intercept", "Brier"],
                 "Calibration of the pooled out-of-fold predictions, primary outcome: slope and intercept of a logistic recalibration of the outcome on the logit of the predicted probability (intercept estimated with the slope free).", "tab:S7_cal", fmt={"slope": lambda v: f"{v:.3f}", "intercept": lambda v: f"{v:+.3f}"}))
    L.append("\\begin{figure}[htbp]\\centering\\includegraphics[width=0.5\\linewidth]{figS3_calibration.pdf}\\caption{Reliability diagram by decile of predicted probability, logistic regression and gradient boosting (primary outcome, pooled out-of-fold predictions).}\\label{fig:S3_cal}\\end{figure}\n")
    # Table S8: subgroups incl. campus
    L.append("\\section{Discrimination within subgroups, including campus}")
    sg = pd.read_csv(R / f"subgroup_auc_{PRIMARY}.csv"); sg["level"] = sg.level.fillna("")
    L.append(tab(sg, ["group", "level", "n", "base_rate", "mean_predicted", "roc_auc", "ci_lo", "ci_hi"], ["Group", "Level", "$n$", "Observed rate", "Mean predicted", "AUC", "CI low", "CI high"],
                 "Logistic-regression out-of-fold AUC within subgroups with at least 300 respondents (percentile bootstrap, $B = 2{,}000$), primary outcome.", "tab:S8_sub", fmt={"n": lambda v: f"{int(v):,}"}, size="\\scriptsize", long=True))
    # Figure S5: SHAP importance
    L.append("\\section{Variable importance}")
    L.append("\\begin{figure}[htbp]\\centering\\includegraphics[width=\\linewidth]{fig3_shap_importance.pdf}\\caption{Share of total mean absolute SHAP value by source variable for logistic regression and gradient boosting (primary outcome, cross-fitted). The 12 predictors with the largest shares are shown; father's education, nationality and country before studies (together under 3\\% in either model) are omitted. Grouped permutation importance is given in Table~S20 of this supplement and in the variable-importance table of the article.}\\label{fig:S4_shap}\\end{figure}\n")
    # Table S9: interactions
    L.append("\\section{Pre-specified interaction contrasts}")
    it = pd.read_csv(R / "robustness_interactions.csv")
    L.append(tab(it, ["model", "roc_auc_pooled", "delta", "ci_lo", "ci_hi"], ["Model", "Pooled AUC", "$\\Delta$", "CI low", "CI high"],
                 "Logistic regression with two pre-specified interaction terms (gender $\\times$ mother's business ownership; parental business ownership $\\times$ school) against the 15-predictor logistic regression; paired percentile bootstrap, $B = 2{,}000$.", "tab:S9_int",
                 fmt={"delta": lambda v: "---" if pd.isna(v) else f"{v:+.4f}", "ci_lo": lambda v: "---" if pd.isna(v) else f"{v:+.4f}", "ci_hi": lambda v: "---" if pd.isna(v) else f"{v:+.4f}"}))
    # second panel of Table S9: the same two contrasts as explicit product terms with Wald 95% CIs
    ic = pd.read_csv(R / "robustness_interaction_coefficients.csv")
    f2 = lambda v: "---" if pd.isna(v) else texminus(f"{v:.2f}")
    panel = ["\\medskip", "\\noindent Panel B. The same contrasts as product terms in an unpenalized logistic regression with 14 predictors (program omitted because it nests within school; the residual school group, which has no founders, is pooled with the reference school); log-odds with Wald 95\\% CIs, full primary sample ($n$ = " + f"{int(ic.n.iloc[0]):,}".replace(",", "{,}") + ").", "", "\\begin{tabular}{lrrrr}", "\\toprule", "Term & Coefficient & CI low & CI high & $p$\\\\", "\\midrule"]
    for _, r in ic.iterrows():
        panel.append(f"{esc(r.term).replace(' x ', ' $\\times$ ')} & {f2(r.coef)} & {f2(r.ci_lo)} & {f2(r.ci_hi)} & {'---' if pd.isna(r.p_value) else f'{r.p_value:.2f}'}\\\\")
    panel += ["\\bottomrule", "\\end{tabular}"]
    L[-1] = L[-1].replace("\\end{table}", "\n".join(panel) + "\n\\end{table}")
    # Table S10: windows
    L.append("\\section{Outcome windows: all cohort baselines}")
    w = pd.read_csv(R / "robustness_windows.csv")
    pv = w.pivot_table(index=["window", "sample", "n", "base_rate"], columns="model", values="roc_auc").reset_index()
    _ord = {"3": 0, "5": 1, "7": 2, "10": 3, "ever": 4}
    pv = pv.assign(_k=pv["window"].astype(str).map(lambda w: _ord.get(w.replace(" yrs", "").strip(), 9))).sort_values(["_k", "sample"]).drop(columns="_k")
    pv = pv[["window", "sample", "n", "base_rate", "grad_year_linear", "cohort_5yr_dummies", "decade_dummies", "grad_year_spline", "full_LR"]]
    L.append(tab(pv, list(pv.columns), ["Window", "Sample", "$n$", "Rate", "Year (linear)", "5-yr dummies", "Decade dummies", "Spline", "Full LR"],
                 "Fold-mean AUC of graduation-year-only baselines and the full logistic regression, by outcome window and sample (repeated 5-fold CV). For the 10-year window the own sample and the common-cohort sample coincide (cohorts up to 2013), so the two rows are identical by construction.", "tab:S10_win", fmt={"n": lambda v: f"{int(v):,}"}, size="\\scriptsize", colspec="lp{2.3cm}rrrrrrr"))
    # Table S11, Figure S6: within decade
    L.append("\\section{Discrimination within graduation decade}")
    L.append(decade_table())
    L.append("\\begin{figure}[htbp]\\centering\\includegraphics[width=0.6\\linewidth]{fig6_within_decade.pdf}\\caption{Out-of-fold AUC within graduation decade, primary and strict targets, logistic regression and gradient boosting.}\\label{fig:S5_decade}\\end{figure}\n")
    # Tables S12-S14: missing founding year
    L.append("\\section{Founders with no reported founding year}")
    b = pd.read_csv(R / "robustness_missing_year_bounds.csv")
    L.append(tab(b, ["definition", "model", "n", "positives", "base_rate", "roc_auc_pooled", "ci_lo", "ci_hi"], ["Treatment", "Model", "$n$", "Positives", "Rate", "Pooled AUC", "CI low", "CI high"],
                 "Bounds of the exclusion: founders without a founding year counted as all-positive or all-negative.", "tab:S12_bounds", fmt={"n": lambda v: f"{int(v):,}", "positives": lambda v: f"{int(v):,}"}, size="\\scriptsize"))
    cv_ = pd.read_csv(R / "robustness_missing_year_covariates.csv")
    cv_["variable"] = cv_["variable"].str.replace("_", " ", regex=False)
    L.append(tab(cv_, ["variable", "level", "with_year", "without_year", "std_diff"], ["Variable", "Level", "With year", "Without year", "Std.\\ diff."],
                 "Covariate comparison of founders with and without a reported founding year (cohorts $\\le$ 2018). Means for numeric variables; shares and Cohen's $h$ for categorical levels with $\\ge$ 5\\% frequency.", "tab:S13_cov", colspec="p{4.2cm}p{5.4cm}rrr", size="\\scriptsize", long=True))
    mi = pd.read_csv(R / "robustness_multiple_imputation.csv")
    L.append(tab(mi, ["m", "n", "base_rate_mean", "auc_pooled_mean", "between_sd", "ci_lo", "ci_hi", "fmi"], ["$m$", "$n$", "Mean rate", "Mean AUC", "Between-imputation SD", "CI low", "CI high", "FMI"],
                 "Multiple imputation of the founding year (gradient-boosting regressor, bootstrap refits, out-of-bag residual draws, truncation at the survey year); logistic regression on a fixed 5-fold split; Rubin's rules.", "tab:S14_mi",
                 fmt={"m": lambda v: f"{int(v)}", "n": lambda v: f"{int(v):,}", "between_sd": lambda v: f"{v:.4f}"}, size="\\scriptsize"))
    # Tables S15-S16: time to event
    L.append("\\section{Time to first founding}")
    hz = pd.read_csv(R / "hazard_by_year.csv"); hz = hz[hz.period_int <= 20]
    hp = hz.pivot_table(index="period_int", columns="pregrad_founders", values=["at_risk", "events", "hazard"])
    hp = hp.reindex(columns=pd.MultiIndex.from_product([["at_risk", "events", "hazard"], ["excluded", "event at t = 0"]])).reset_index()
    hp.columns = ["year", "at_risk_excl", "at_risk_t0", "events_excl", "events_t0", "hazard_excl", "hazard_t0"]  # explicit order: pivot sorts levels alphabetically
    L.append(tab(hp, list(hp.columns), ["Year since graduation", "At risk (excl.)", "At risk ($t$=0)", "Events (excl.)", "Events ($t$=0)", "Hazard (excl.)", "Hazard ($t$=0)"],
                 "Empirical yearly hazard of first founding, all undergraduate cohorts with a known graduation year; pre-graduation founders excluded or counted as events at $t = 0$.", "tab:S15_haz",
                 fmt={"year": lambda v: f"{int(v)}", **{c: (lambda v: f"{int(v):,}") for c in ["at_risk_excl", "at_risk_t0", "events_excl", "events_t0"]}}, size="\\scriptsize", long=True))
    tte = pd.read_csv(R / "robustness_tte.csv")
    L.append(tab(tte, ["pregrad_founders", "model", "n", "events", "n_at_risk_5y", "auc_5y_oof", "ci_lo", "ci_hi", "harrell_c_oof"], ["Pre-grad founders", "Model", "$n$", "Events", "$n$ at risk 5 y", "5-yr AUC", "CI low", "CI high", "Harrell's $C$"],
                 "Out-of-fold discrimination of the discrete-time hazard and Cox models (5-year AUC from the out-of-fold predicted 5-year risk of each model).", "tab:S16_tte",
                 fmt={"n": lambda v: f"{int(v):,}", "events": lambda v: f"{int(v):,}", "n_at_risk_5y": lambda v: f"{int(v):,}", "auc_5y_oof": lambda v: "---" if pd.isna(v) else f"{v:.3f}"}, size="\\scriptsize", colspec="p{2.6cm}p{2.4cm}rrrrrrr"))
    # Tables S17-S20: academic records
    L.append("\\section{Administrative academic records: supporting tables}")
    cov = pd.read_csv(R / "academic" / "academic_coverage.csv")
    def covfmt(v):
        try:
            x = float(v)
        except (TypeError, ValueError):
            return esc(str(v))
        return f"{int(x):,}" if float(x).is_integer() else f"{x:.3f}"
    L.append(tab(cov, ["item", "value"], ["Item", "Value"], "Linkage of the administrative records and treatment of the missing codes.", "tab:S17_cov", colspec="p{9cm}l", size="\\scriptsize", fmt={"value": covfmt}))
    de = pd.read_csv(R / "academic" / "academic_descriptives.csv")
    L.append(tab(de, list(de.columns), ["Group", "Mean GPA", "Min", "Max", "5-yr founding rate", "$n$"], "Five-year founding by GPA quintile and by failed units (respondents with a GPA record, primary sample).", "tab:S18_desc",
                 fmt={"n": lambda v: f"{int(v):,}", "gpa_mean": lambda v: "---" if pd.isna(v) else f"{v:.1f}", "gpa_min": lambda v: "---" if pd.isna(v) else f"{v:.1f}", "gpa_max": lambda v: "---" if pd.isna(v) else f"{v:.1f}"}, size="\\scriptsize"))
    orr = pd.read_csv(R / "academic" / "academic_logit_or.csv"); orr = orr.rename(columns={orr.columns[0]: "term"})
    L.append(tab(orr, ["term", "OR", "ci_lo", "ci_hi", "p"], ["Term", "OR", "CI low", "CI high", "$p$"], "Logistic odds ratios for GPA (per SD) and any failed unit, unadjusted and adjusted (graduation year, gender, scholarship, father's business ownership, school).", "tab:S19_or",
                 fmt={"p": lambda v: ("$<$ .001" if v < 0.001 else f"{v:.2f}")}, size="\\scriptsize"))
    sh = pd.read_csv(R / "academic" / "academic_shap_share.csv"); sh = sh.rename(columns={sh.columns[0]: "variable"})
    L.append(tab(sh, ["variable", "shap_share_lr", "shap_share_hgb", "perm_delta_auc_lr", "perm_delta_auc_lr_sd"], ["Predictor", "SHAP share LR", "SHAP share HGB", "Perm.\\ $\\Delta$AUC LR", "SD"],
                 "Cross-fitted SHAP shares and grouped permutation importance with the two academic variables added (17 predictors, primary sample).", "tab:S20_shap", size="\\scriptsize"))
    # Tables S21-S26: checks added after the simulated review (scripts/22_reviewer_checks.py)
    L.append("\\section{Additional robustness checks (specified before computation)}")
    L.append(static("additional_checks.tex"))
    L.append("\\subsection*{Tables}")
    pc = lambda v: f"{100*v:.1f}\\%"
    op_all = pd.read_csv(R / "fairness_operating_point.csv")
    op_all["top"] = op_all["top_fraction"].map(lambda v: f"{int(round(100*v))}%")
    op = op_all[op_all.predictor_set == "all 15 predictors"]
    L.append(tab(op, ["top", "threshold", "group", "n", "base_rate", "selected_share", "precision", "recall", "false_positive_rate", "lift"],
                 ["Top", "Threshold", "Group", "$n$", "Base rate", "Selected", "Precision", "Recall", "FPR", "Lift"],
                 "Logistic score at fixed thresholds that select the top 5, 10, 20 and 30\\% of the primary sample: share of each group selected, precision, recall and false-positive rate (FPR) within the group, and lift relative to the group's base rate. Computed on the pooled out-of-fold predictions; the top-decile precision and lift in Table~4 of the article (40.2\\%, 2.09) are means over the five outer folds, which is why they differ slightly from the pooled 40.0\\% and 2.08 here.", "tab:S21_ops",
                 fmt={"n": lambda v: f"{int(v):,}", "base_rate": pc, "selected_share": pc, "precision": pc, "recall": pc, "false_positive_rate": pc, "lift": lambda v: f"{v:.2f}"}, size="\\scriptsize"))
    cb = pd.read_csv(R / "calibration_by_group.csv")
    L.append(tab(cb, ["model", "group", "level", "n", "observed", "mean_predicted", "calibration_slope", "calibration_in_the_large", "roc_auc"],
                 ["Model", "Group", "Level", "$n$", "Observed", "Predicted", "Slope", "CITL", "AUC"],
                 "Calibration of the pooled out-of-fold predictions within gender, father's business ownership, scholarship (defined here as scholarship percentage $>$ 0), scholarship at enrollment, school and graduation decade (primary sample; groups with at least 300 graduates). CITL: calibration-in-the-large, logit(observed) $-$ logit(mean predicted).", "tab:S22_calgroup",
                 fmt={"n": lambda v: f"{int(v):,}", "calibration_slope": lambda v: f"{v:.2f}", "calibration_in_the_large": lambda v: f"{v:+.2f}"}, size="\\scriptsize", colspec="lp{2.3cm}p{3.4cm}rrrrrr"))
    gv = pd.read_csv(R / "contamination_gradient_variants.csv")
    L.append(tab(gv, ["description", "model", "roc_auc_pooled", "ci_lo", "ci_hi", "delta_vs_T0", "delta_lo", "delta_hi"],
                 ["Tier", "Model", "AUC", "CI low", "CI high", "$\\Delta$ vs T0", "low", "high"],
                 "Contamination-gradient variants that remove the items most directly tied to the outcome (pooled out-of-fold AUC, repeated 5-fold cross-validation; $\\Delta$ with 95\\% bootstrap CI against the audited set). The ``masked'' variant recodes the ``owner'' and ``self-employment'' answers into the ``other'' and missing levels, which still differ in founding rate from the original members of those levels; it is an upper bound on what remains after masking, not a clean removal, and the article reports the variant without the items.", "tab:S23_tiervar",
                 fmt={"delta_vs_T0": lambda v: "---" if pd.isna(v) else f"{v:+.4f}", "delta_lo": lambda v: "---" if pd.isna(v) else f"{v:+.4f}", "delta_hi": lambda v: "---" if pd.isna(v) else f"{v:+.4f}"}, size="\\scriptsize", colspec="p{6.2cm}lrrrrrr"))
    ps = pd.read_csv(R / "robustness_predictor_subsets.csv")
    L.append(tab(ps, ["predictor_set", "model", "n_predictors", "roc_auc_pooled", "ci_lo", "ci_hi", "mean_pred_women", "mean_pred_men", "delta_vs_full"],
                 ["Predictor set", "Model", "$k$", "AUC", "CI low", "CI high", "Pred.\\ women", "Pred.\\ men", "$\\Delta$ vs full"],
                 "Reduced predictor sets (primary outcome, pooled out-of-fold AUC): the five registry variables alone and the full set without gender, or without gender, school and program.", "tab:S24_subsets",
                 fmt={"n_predictors": lambda v: f"{int(v)}", "delta_vs_full": lambda v: "---" if pd.isna(v) else f"{v:+.3f}"}, size="\\scriptsize", colspec="p{5.5cm}lrrrrrrr"))
    wt = pd.read_csv(R / "robustness_window_truncation.csv")
    wt["model"] = wt["model"].fillna("")
    L.append(tab(wt, ["definition", "model", "n", "positives", "base_rate", "roc_auc_pooled", "ci_lo", "ci_hi"],
                 ["Definition", "Model", "$n$", "Positives", "Base rate", "AUC", "CI low", "CI high"],
                 "Four-year window and the 2019 cohort (pooled out-of-fold AUC). The last rows give the share of positives under the primary definition whose first founding falls in year +5 (the year lost under $H$ = 4), by cohort group and for the 2014--2018 cohorts one by one (share in the base-rate column, count in the positives column, positives in the $n$ column); the 2018 cohort's year +5 is the survey year, so it cannot contribute.", "tab:S25_window",
                 fmt={"definition": lambda v: esc(v).replace("<=", "$\\le$"), "n": lambda v: f"{int(v):,}", "positives": lambda v: f"{int(v):,}", "roc_auc_pooled": lambda v: "" if pd.isna(v) else f"{v:.3f}", "ci_lo": lambda v: "" if pd.isna(v) else f"{v:.3f}", "ci_hi": lambda v: "" if pd.isna(v) else f"{v:.3f}"}, size="\\scriptsize", colspec="p{5cm}lrrrrrr"))
    # Tables S26-S27: founding-year recall error; raking
    fs = pd.read_csv(R / "robustness_founding_year_shift.csv")
    L.append(tab(fs, ["scenario", "model", "positives", "base_rate", "roc_auc", "roc_auc_sd", "roc_auc_pooled", "ci_lo", "ci_hi"],
                 ["Scenario", "Model", "Positives", "Base rate", "AUC (mean)", "SD", "AUC (pooled)", "CI low", "CI high"],
                 "Recall-error sensitivity for the reported founding years: the primary outcome rebuilt after shifting every founder's first founding year, or jittering the heaped years (ending in 0 or 5) uniformly within $\\pm$2 years; repeated 5-fold cross-validation with the tuned settings ($n$ = 16,792).", "tab:S26_shift",
                 fmt={"positives": lambda v: f"{int(v):,}"}, size="\\scriptsize", colspec="p{4.0cm}lrrrrrrr"))
    rk = pd.read_csv(R / "robustness_raking.csv").fillna("")
    rk = rk[~rk["quantity"].str.startswith("margin check")]
    L.append(tab(rk, ["quantity", "LR", "HGB", "note"], ["Quantity", "LR", "HGB", "Note"],
                 "Raked-weights sensitivity: respondents in the primary sample raked by iterative proportional fitting to the alumni-office registry margins (gender, school, Monterrey against other campuses, graduation decade restricted to cohorts $\\le$ 2018; the first three margins are available for all cohorts only). Out-of-fold predictions from the nested cross-validation.", "tab:S27_raking",
                 fmt={"LR": lambda v: v if isinstance(v, str) else f"{v:.3f}", "HGB": lambda v: v if isinstance(v, str) else f"{v:.3f}", "quantity": lambda v: esc(v)}, size="\\scriptsize", colspec="p{5.5cm}rrp{5.5cm}"))
    # Tables S28-S30: no-gender operating points, skip patterns, over-response
    op14 = op_all[op_all.predictor_set != "all 15 predictors"]
    L.append(tab(op14, ["top", "threshold", "group", "n", "base_rate", "selected_share", "precision", "recall", "false_positive_rate", "lift"],
                 ["Top", "Threshold", "Group", "$n$", "Base rate", "Selected", "Precision", "Recall", "FPR", "Lift"],
                 "Same operating points for the 14-predictor logistic model without gender (fixed-setting out-of-fold predictions): what happens to the selection rates when the protected attribute is removed but its correlates (school, program, campus) remain.", "tab:S28_ops_nogender",
                 fmt={"n": lambda v: f"{int(v):,}", "base_rate": pc, "selected_share": pc, "precision": pc, "recall": pc, "false_positive_rate": pc, "lift": lambda v: f"{v:.2f}"}, size="\\scriptsize"))
    sk = pd.read_csv(R / "contamination_gradient_skip_patterns.csv")
    L.append(tab(sk, ["tier", "n_items", "share_rows_any_missing", "roc_auc_pooled", "delta_vs_T0", "delta_lo", "delta_hi"],
                 ["Tier", "Items", "Rows with any missing item", "AUC, T0 + indicators", "$\\Delta$ vs T0", "low", "high"],
                 "Skip-pattern leakage in the contamination gradient: for each tier, the share of primary-sample rows with at least one added item missing, and the pooled out-of-fold AUC of the 15 audited predictors plus one 0/1 missingness indicator per added item, with no item content (logistic regression, fixed settings; paired bootstrap against T0). Item non-response is part of what each tier adds; T3's single founder-only item is missing for every non-founder by design.", "tab:S29_skip",
                 fmt={"n_items": lambda v: f"{int(v)}", "share_rows_any_missing": lambda v: "---" if pd.isna(v) else pc(v), "delta_vs_T0": lambda v: "---" if pd.isna(v) else f"{v:+.4f}", "delta_lo": lambda v: "---" if pd.isna(v) else f"{v:+.4f}", "delta_hi": lambda v: "---" if pd.isna(v) else f"{v:+.4f}"}, size="\\scriptsize", colspec="lrrrrrr"))
    ov = pd.read_csv(R / "robustness_overresponse_by_group.csv")
    L.append(tab(ov, ["scenario", "k", "rate_women", "rate_men", "gender_gap_pp", "rate_father_owner", "rate_father_not_owner", "ownership_gap_pp", "roc_auc_weighted"],
                 ["Scenario", "$k$", "Women", "Men", "Gap (pp)", "Owner father", "Other father", "Gap (pp)", "Wtd AUC"],
                 "Founder over-response that depends on the outcome jointly with a predictor: founders in the named group are assumed to have responded $k$ times less often than the other founders and are upweighted by $k$ (non-founders unweighted). Weighted five-year founding rates, the two gaps in percentage points, and the weighted out-of-fold AUC of the logistic model.", "tab:S30_overresp",
                 fmt={"k": lambda v: f"{v:g}", "rate_women": pc, "rate_men": pc, "rate_father_owner": pc, "rate_father_not_owner": pc, "gender_gap_pp": lambda v: f"{v:+.1f}", "ownership_gap_pp": lambda v: f"{v:+.1f}", "roc_auc_weighted": lambda v: f"{v:.3f}"}, size="\\scriptsize", colspec="p{3.6cm}rrrrrrrr"))
    # Supporting tables cited from Methods and Discussion (after the robustness tables so the numbering is S31-S34)
    L.append("\\section{Supporting tables cited from Methods and Discussion}")
    fo = pd.read_csv(R / "descriptives_father_occupation.csv")
    L.append(tab(fo, ["contrast", "n", "share_of_sample", "rate_5y"], ["Contrast", "$n$", "Share of sample", "5-yr founding rate"],
                 "Father's occupation at enrollment: share of the primary sample and five-year founding rate for the binary contrast used in the model and for its alternatives.", "tab:S31_father",
                 fmt={"n": lambda v: f"{int(v):,}", "share_of_sample": pc, "rate_5y": pc}, size="\\scriptsize", colspec="p{9cm}rrr"))
    # Tables S32-S34: column probe by class, missingness, LR coefficients (TRIPOD)
    cp = pd.read_csv(R / "column_probe.csv")
    g = cp.groupby("class").agg(columns=("auc", "size"), scored=("auc", "count"), mean_auc=("auc", "mean"), median_auc=("auc", "median"), max_auc=("auc", "max")).reset_index()
    best = cp.loc[cp.groupby("class").auc.idxmax().dropna(), ["class", "code", "question_text"]].set_index("class")
    g["best_column"] = g["class"].map(lambda c: (str(best.loc[c, "code"]) + ": " + str(best.loc[c, "question_text"])[:60]) if c in best.index else "")
    L.append(tab(g, ["class", "columns", "scored", "mean_auc", "median_auc", "max_auc", "best_column"],
                 ["Audit class", "Columns", "Scored", "Mean AUC", "Median AUC", "Max AUC", "Column with the highest AUC"],
                 "Single-column probe (\\texttt{scripts/01\\_column\\_probe.py}): five-fold cross-validated AUC of a logistic regression on each column alone, ever-founded outcome, all 25,358 respondents. Columns with no variation or more than 400 distinct values were not scored. The classes are those of Table~S4.", "tab:S32_probe",
                 fmt={"columns": lambda v: f"{int(v)}", "scored": lambda v: f"{int(v)}"}, size="\\scriptsize", colspec="lrrrrrp{3.7cm}"))
    pm = pd.read_csv(R / "predictor_missingness.csv"); pm["type"] = pm["type"].fillna("")
    pm["predictor"] = pm["predictor"].replace({"total": "Any of the 15 (rows with >= 1 missing value)"})
    L.append(tab(pm, ["predictor", "type", "n_missing", "share_missing", "n_levels_raw", "n_model_columns"],
                 ["Predictor", "Type", "Missing ($n$)", "Missing (share)", "Levels", "Model columns"],
                 "Missingness and encoding of the 15 predictors in the primary sample ($n$ = 16,792). Model columns: one-hot columns after grouping levels with fewer than 30 cases, plus a missing indicator where applicable; 176 in total. The last row counts rows with at least one missing predictor, not the sum of the column.", "tab:S33_missing",
                 fmt={"n_missing": lambda v: f"{int(v):,}", "share_missing": lambda v: f"{100*v:.1f}\\%", "n_levels_raw": lambda v: "" if pd.isna(v) else f"{int(v)}", "n_model_columns": lambda v: f"{int(v)}"}, size="\\scriptsize", colspec="llrrrr"))
    lc = pd.read_csv(R / "lr_coefficients_full.csv")
    lc["feature"] = lc["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
    L.append("\\clearpage")
    L.append("\\scriptsize\n\\begin{longtable}{p{9cm}rr}\n\\caption{Coefficients of the tuned logistic regression ($C$ = 0.03, $\\ell_2$) fitted to the full primary sample, on the standardized and one-hot encoded predictors; odds ratios per unit of the encoded column.}\\label{tab:S34_coef}\\\\\n\\toprule\nFeature & Coefficient & Odds ratio\\\\\n\\midrule\\endfirsthead\n\\toprule\nFeature & Coefficient & Odds ratio\\\\\n\\midrule\\endhead\n\\bottomrule\\endfoot\n"
             + "\n".join(f"{esc(str(r.feature))} & {texminus(f'{r.coefficient:.3f}')} & {'' if pd.isna(r.odds_ratio) else f'{r.odds_ratio:.3f}'}\\\\" for r in lc.itertuples()) + "\n\\end{longtable}\n\\normalsize\n")
    scl = pd.read_csv(R / "numeric_scalers.csv")
    L.append("\\noindent\\small Standardization of the numeric predictors (primary sample, median-imputed before scaling, population SD): " + "; ".join(f"{esc(r.variable.replace('_', ' '))} mean {r.mean:.2f}, SD {r.sd:.2f}" for r in scl.itertuples()) + ". A new record is scored by subtracting the mean and dividing by the SD before applying the coefficients above.\\normalsize\n")
    L.append("\\section{Tables and figure moved from the article}")
    L.append("\\noindent Tables S35--S38 and Figure S6 were part of the Results and Methods sections of the article and were moved here to shorten it; the article cites them by number.\n")
    L.append(static("moved_results.tex"))
    ss = pd.read_csv(R / "seed_sensitivity_lr.csv")
    L.append(tab(ss, ["seed", "roc_auc_pooled"], ["Fold-assignment seed", "Pooled out-of-fold AUC"],
                 "Seed sensitivity of the nested cross-validation: pooled out-of-fold AUC of the primary logistic regression (15 predictors, founded within 5 years, $n$ = 16{,}792) under five fold assignments other than the one used in the article (which gives 0.672).",
                 "tab:S39_seeds", colspec="lr", fmt={"roc_auc_pooled": lambda v: f"{v:.3f}"}))
    L.append("\\clearpage\n\\bibliographystyle{apacite}\n\\bibliography{references}")
    L.append("\\end{document}")
    body = "\n".join(L).replace("\n\\section{", "\n\\FloatBarrier\\needspace{0.4\\textheight}\n\\section{")
    OUT.write_text(body, encoding="utf-8"); print("wrote", OUT)


if __name__ == "__main__":
    main()
