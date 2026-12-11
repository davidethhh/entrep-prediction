"""Generate the paper tables (markdown) from the result CSVs. Every number in the draft must come from here."""
import pandas as pd, numpy as np
O = "/home/claude/paper2/earnings/results"; out = []
nc = pd.read_csv(f"{O}/nested_cv.csv"); ts = pd.read_csv(f"{O}/transfer_sensitivity.csv"); log = pd.read_csv(f"{O}/income_cleaning_log.csv")
f = lambda r: f"{r.auc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]"
out.append("## Table 1. Sample and income cleaning\n"); out.append(log.T.to_markdown())
out.append("\n## Table 2. Nested-CV discrimination (pooled out-of-fold AUC [95% bootstrap CI]), by wave, target, tier, model\n")
t = nc.copy(); t["AUC"] = t.apply(f, axis=1); t["AUPRC"] = t.auprc.round(3); t["Brier"] = t.brier.round(3); t["Cal. slope"] = t.calib_slope.round(2)
out.append(t[["survey", "target", "set", "model", "n", "base", "AUC", "AUPRC", "Brier", "Cal. slope"]].to_markdown(index=False))
out.append("\n## Table 3. Within-decade AUC (2023 wave, LightGBM)\n")
w = nc[(nc.survey == 80) & (nc.model == "LGBM")][["target", "set", "auc", "dec1980", "dec1990", "dec2000", "dec2010"]].round(3); out.append(w.to_markdown(index=False))
out.append("\n## Table 4. Out-of-time transfer\n"); tr = ts[ts.analysis.str.startswith("train")].copy(); tr["AUC"] = tr.apply(f, axis=1); out.append(tr[["analysis", "target", "set", "model", "n_test", "AUC"]].to_markdown(index=False))
out.append("\n## Table 5. Sensitivities (2023 wave, LightGBM, T0+T1+T3 unless noted)\n"); se = ts[ts.analysis == "sensitivity_80"].copy(); se["AUC"] = se.apply(f, axis=1); out.append(se[["set", "target", "n_test", "AUC"]].to_markdown(index=False))
out.append("\n## Table 6. Founding vs earnings on the same rows (T0, LightGBM)\n"); c = ts[ts.analysis == "contrast_same_rows_T0"].round(3); out.append(c[["target", "auc", "ci_lo", "ci_hi", "n_test"]].to_markdown(index=False))
try:
    out.append("\n## Table 7. SHAP share by block and variable (2023, T0+T1+T3)\n"); out.append(pd.read_csv(f"{O}/shap_by_block.csv").round(3).to_markdown(index=False)); out.append("\n"); out.append(pd.read_csv(f"{O}/shap_by_variable.csv").round(3).to_markdown(index=False))
    out.append("\n## Table 8. Gender fairness at the top-25% threshold\n"); out.append(pd.read_csv(f"{O}/fairness_gender.csv").round(3).to_markdown(index=False))
    out.append("\n## Table 9. Program effects (mean SHAP, programs with n ≥ 100)\n"); p = pd.read_csv(f"{O}/pd_program.csv").round(3); out.append(p.head(10).to_markdown(index=False)); out.append("\n…\n"); out.append(p.tail(10).to_markdown(index=False))
except FileNotFoundError: pass
open(f"{O}/tables.md", "w").write("\n".join(out)); print("\n".join(out))
