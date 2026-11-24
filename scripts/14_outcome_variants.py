"""Sensitivity of the primary result to the outcome definition (manuscript
robustness ii, iii, vi, ix; Table outcome_defs and the interaction contrast).

Parts
  variants   primary; (a) >= 1 company still operating; (b) company-1 last-year
             sales > 0; (c) >= 2 companies; founders with first founding before
             graduation excluded; strict post-graduation target. Tuned LR and
             HGB held fixed; repeated 5-fold CV (fold mean +- SD) and pooled
             out-of-fold AUC with percentile bootstrap CI (N_BOOT).
  bounds     founders with no reported founding year counted as all-positive /
             all-negative (the two bounds of the exclusion).
  compare    covariate comparison: founders with vs without a founding year
             (cohorts <= SURVEY_YEAR - 5), standardized differences.
  mi         multiple imputation (m = 20) of the founding year for founders
             with no year: HGB regressor of (first founding year - graduation
             year) fitted on founders with a year, bootstrap-refitted per
             imputation, residual drawn from the out-of-bag residuals, truncated
             at the survey year; tuned LR on a fixed 5-fold split; Rubin's rules
             on the pooled AUC with bootstrap within-imputation variance.
  interact   two pre-specified contrasts added to the LR: gender x mother's
             business ownership, parental business ownership x school. Paired
             bootstrap difference against the 15-predictor LR.

Outputs (results/): robustness_outcome_variants.csv, robustness_missing_year_bounds.csv,
  robustness_missing_year_covariates.csv, robustness_multiple_imputation.csv, robustness_interactions.csv
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from entrep import config as C
from entrep.data import align_raw_to_audited, load_audited, load_raw
from entrep.evaluation import evaluate, oof_predictions, summarise
from entrep.outcomes import build_outcome, first_founding_year
from entrep.preprocessing import build_preprocessor

warnings.filterwarnings("ignore")
OWNER = "Partner or owner of a company"


def models():
    return {"LR": (LogisticRegression(random_state=C.SEED, **C.TUNED_LR), True),
            "HGB": (HistGradientBoostingClassifier(random_state=C.SEED, **C.TUNED_HGB), False)}


def boot_idx(n, B, rng):
    return [rng.integers(0, n, n) for _ in range(B)]


def cv_block(aud, mask, y, label, cat, repeats, B, rng, num=None, extra_cols=None):
    num = C.NUMERIC if num is None else num
    X = aud.loc[mask, num + cat].reset_index(drop=True); y = pd.Series(np.asarray(y)); idx = boot_idx(len(y), B, rng)
    out = []
    for m, (est, sc) in models().items():
        r = summarise(evaluate(est, build_preprocessor(num, cat, sc), X, y, n_repeats=repeats), m)
        p = oof_predictions(est, build_preprocessor(num, cat, sc), X, y)
        bs = np.array([roc_auc_score(y.values[i], p[i]) for i in idx])
        out.append({"definition": label, "model": m, "n": len(y), "positives": int(y.sum()), "base_rate": round(y.mean(), 4),
                    "roc_auc": round(r["roc_auc_mean"], 4), "roc_auc_sd": round(r["roc_auc_sd"], 4),
                    "roc_auc_pooled": round(roc_auc_score(y, p), 4), "ci_lo": round(np.percentile(bs, 2.5), 4),
                    "ci_hi": round(np.percentile(bs, 97.5), 4), "pr_auc": round(r["pr_auc_mean"], 4), "brier": round(r["brier_mean"], 4)})
        print(f"{label:58s} {m:4s} n={len(y):6,} pos={int(y.sum()):5,} AUC {out[-1]['roc_auc']:.4f} ± {out[-1]['roc_auc_sd']:.4f} pooled {out[-1]['roc_auc_pooled']:.4f} [{out[-1]['ci_lo']:.4f}, {out[-1]['ci_hi']:.4f}]")
    return out


def part_variants(aud, raw, cat, a, rng):
    H = C.PRIMARY_HORIZON; rows = []
    for label, kw in [("primary: founded within 5 years", {}),
                      ("(a) ... and >= 1 company still in operation", {"seriousness": "active"}),
                      ("(b) ... and company 1 last-year sales > 0", {"seriousness": "sales"}),
                      ("(c) ... and >= 2 companies founded", {"seriousness": "serial"}),
                      ("excluding founders with first founding < graduation year", {"exclude_pregrad_founders": True}),
                      ("positives only if a company was founded > graduation year (strict)", {"strict_after_graduation": True})]:
        m, y = build_outcome(aud, raw, "undergrad", H, **kw)
        rows += cv_block(aud, m, y, label, cat, a.repeats, a.boot, rng)
    pd.DataFrame(rows).to_csv(C.RESULTS / "robustness_outcome_variants.csv", index=False)


def part_bounds(aud, raw, cat, a, rng):
    rows = []
    for mode, lab in (("exclude", "no-year founders excluded (primary)"),
                      ("positive", "no-year founders counted as positive (upper bound)"),
                      ("negative", "no-year founders counted as negative (lower bound)")):
        m, y = build_outcome(aud, raw, "undergrad", C.PRIMARY_HORIZON, missing_year=mode)
        rows += cv_block(aud, m, y, lab, cat, a.repeats, a.boot, rng)
    pd.DataFrame(rows).to_csv(C.RESULTS / "robustness_missing_year_bounds.csv", index=False)


def part_compare(aud, raw, cat):
    raw_a = align_raw_to_audited(raw, aud); first = first_founding_year(raw_a)
    gy = aud["Graduation_Year"]; founder = aud["is_entrepreneur"].values == 1
    under = (aud["Degree_Level"] == "Profesional").values & gy.notna().values & (gy <= C.SURVEY_YEAR - C.PRIMARY_HORIZON).values
    f = aud.loc[under & founder].assign(has_year=first[under & founder].notna().values)
    rows = []
    for c in C.NUMERIC:
        a_, b_ = f.loc[f.has_year, c].astype(float), f.loc[~f.has_year, c].astype(float)
        sd = np.sqrt((a_.var() + b_.var()) / 2)
        rows.append({"variable": c, "level": "(mean)", "with_year": round(a_.mean(), 3), "without_year": round(b_.mean(), 3),
                     "std_diff": round((b_.mean() - a_.mean()) / sd, 3) if sd > 0 else np.nan})
    for c in cat:
        for lvl, share_a in f.loc[f.has_year, c].value_counts(normalize=True).items():
            if share_a < 0.05:
                continue
            share_b = (f.loc[~f.has_year, c] == lvl).mean()
            h = 2 * np.arcsin(np.sqrt(share_b)) - 2 * np.arcsin(np.sqrt(share_a))
            rows.append({"variable": c, "level": str(lvl), "with_year": round(share_a, 3), "without_year": round(share_b, 3), "std_diff": round(h, 3)})
    df = pd.DataFrame(rows); df.attrs = {}
    df.to_csv(C.RESULTS / "robustness_missing_year_covariates.csv", index=False)
    print(f"founders with year {int(f.has_year.sum()):,} / without {int((~f.has_year).sum()):,}; max |std diff| = {df.std_diff.abs().max():.3f}")
    print(df.reindex(df.std_diff.abs().sort_values(ascending=False).index).head(8).to_string(index=False))


def part_mi(aud, raw, cat, a, rng, m_imp=20, B_within=400):
    H = C.PRIMARY_HORIZON
    raw_a = align_raw_to_audited(raw, aud); first = first_founding_year(raw_a)
    gy = pd.to_numeric(aud["Graduation_Year"], errors="coerce"); founder = aud["is_entrepreneur"].values == 1
    under = (aud["Degree_Level"] == "Profesional").values & gy.notna().values & (gy <= C.SURVEY_YEAR - H).values
    sub = aud.loc[under].reset_index(drop=True); f_ = founder[under]; lag = (first - gy)[under].reset_index(drop=True).astype(float)
    known = f_ & lag.notna().values; unknown = f_ & lag.isna().values
    print(f"MI sample n={len(sub):,}; founders with year {known.sum():,}; without {unknown.sum():,}")
    X = sub[C.NUMERIC + cat]
    pre_reg = build_preprocessor(C.NUMERIC, cat, False)
    Xk, lk = X[known], lag[known].values
    splits = list(StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(X, f_.astype(int)))  # fixed split
    aucs, wvars, rates = [], [], []
    idx_b = None
    for mi in range(m_imp):
        r = np.random.default_rng(C.SEED + 100 + mi)
        bs = r.integers(0, len(lk), len(lk)); oob = np.setdiff1d(np.arange(len(lk)), bs)
        reg = Pipeline([("p", pre_reg), ("m", HistGradientBoostingRegressor(random_state=C.SEED + mi, max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50))])
        reg.fit(Xk.iloc[bs], lk[bs])
        resid = lk[oob] - reg.predict(Xk.iloc[oob])
        pred = reg.predict(X[unknown]) + r.choice(resid, size=int(unknown.sum()), replace=True)
        cap = (C.SURVEY_YEAR - gy[under].values[unknown])
        pred = np.minimum(np.round(pred), cap)
        lag_i = lag.copy(); lag_i[unknown] = pred
        y_i = (f_ & (lag_i.values <= H)).astype(int)
        oof = np.zeros(len(y_i))
        for tr, te in splits:
            pipe = Pipeline([("p", build_preprocessor(C.NUMERIC, cat, True)), ("m", LogisticRegression(random_state=C.SEED, **C.TUNED_LR))]).fit(X.iloc[tr], y_i[tr])
            oof[te] = pipe.predict_proba(X.iloc[te])[:, 1]
        auc = roc_auc_score(y_i, oof)
        if idx_b is None:
            idx_b = [r.integers(0, len(y_i), len(y_i)) for _ in range(B_within)]
        wv = np.var([roc_auc_score(y_i[i], oof[i]) for i in idx_b], ddof=1)
        aucs.append(auc); wvars.append(wv); rates.append(y_i.mean())
        print(f"  imputation {mi + 1:2d}: base rate {y_i.mean():.4f}  AUC {auc:.4f}")
    qbar = np.mean(aucs); W = np.mean(wvars); Bv = np.var(aucs, ddof=1); T = W + (1 + 1 / m_imp) * Bv
    fmi = (1 + 1 / m_imp) * Bv / T
    df = pd.DataFrame([{"m": m_imp, "n": len(sub), "auc_pooled_mean": round(qbar, 4), "between_sd": round(np.sqrt(Bv), 4),
                        "within_var": W, "between_var": Bv, "total_var": T, "ci_lo": round(qbar - 1.96 * np.sqrt(T), 4),
                        "ci_hi": round(qbar + 1.96 * np.sqrt(T), 4), "fmi": round(fmi, 4),
                        "base_rate_mean": round(float(np.mean(rates)), 4)}])
    df.to_csv(C.RESULTS / "robustness_multiple_imputation.csv", index=False)
    print(f"MI: AUC {qbar:.4f} (between-imputation SD {np.sqrt(Bv):.4f}); Rubin 95% [{df.ci_lo[0]:.4f}, {df.ci_hi[0]:.4f}]; FMI {fmi:.3f}")


def part_interact(aud, raw, cat, a, rng):
    m, y = build_outcome(aud, raw, "undergrad", C.PRIMARY_HORIZON); y = pd.Series(y)
    X = aud.loc[m, C.NUMERIC + cat].reset_index(drop=True)
    Xi = X.copy()
    Xi["Gender_x_MotherOwner"] = X["Gender"].astype(str) + "|" + (X["Mother_Occupation_At_Enrollment"] == OWNER).map({True: "owner", False: "other"})
    parent = ((X["Father_Occupation_At_Enrollment"] == OWNER) | (X["Mother_Occupation_At_Enrollment"] == OWNER)).map({True: "owner", False: "other"})
    Xi["ParentOwner_x_School"] = parent + "|" + X["School"].astype(str)
    cat_i = cat + ["Gender_x_MotherOwner", "ParentOwner_x_School"]
    est = LogisticRegression(random_state=C.SEED, **C.TUNED_LR)
    p0 = oof_predictions(est, build_preprocessor(C.NUMERIC, cat, True), X, y)
    p1 = oof_predictions(est, build_preprocessor(C.NUMERIC, cat_i, True), Xi, y)
    idx = boot_idx(len(y), a.boot, rng); yv = y.values
    d = np.array([roc_auc_score(yv[i], p1[i]) - roc_auc_score(yv[i], p0[i]) for i in idx])
    df = pd.DataFrame([{"model": "LR, 15 predictors", "roc_auc_pooled": round(roc_auc_score(y, p0), 4), "delta": np.nan, "ci_lo": np.nan, "ci_hi": np.nan},
                       {"model": "LR + gender x mother owner + parental owner x school", "roc_auc_pooled": round(roc_auc_score(y, p1), 4),
                        "delta": round(roc_auc_score(y, p1) - roc_auc_score(y, p0), 4), "ci_lo": round(np.percentile(d, 2.5), 4), "ci_hi": round(np.percentile(d, 97.5), 4)}])
    df.to_csv(C.RESULTS / "robustness_interactions.csv", index=False); print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["variants", "bounds", "compare", "mi", "interact", "all"], default="all")
    ap.add_argument("--repeats", type=int, default=C.N_REPEATS); ap.add_argument("--boot", type=int, default=C.N_BOOT)
    a = ap.parse_args()
    aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW); cat = C.categorical_for("undergrad")
    rng = np.random.default_rng(C.SEED)
    if a.part in ("variants", "all"): part_variants(aud, raw, cat, a, rng)
    if a.part in ("bounds", "all"): part_bounds(aud, raw, cat, a, rng)
    if a.part in ("compare", "all"): part_compare(aud, raw, cat)
    if a.part in ("mi", "all"): part_mi(aud, raw, cat, a, rng)
    if a.part in ("interact", "all"): part_interact(aud, raw, cat, a, rng)


if __name__ == "__main__":
    main()
