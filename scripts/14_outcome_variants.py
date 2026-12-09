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
        out.append({"definition": label, "model": m, "n": len(y), "positives": int(y.sum()), "base_rate": round(y.mean(), 6),
                    "roc_auc": round(r["roc_auc_mean"], 6), "roc_auc_sd": round(r["roc_auc_sd"], 6),
                    "roc_auc_pooled": round(roc_auc_score(y, p), 6), "ci_lo": round(np.percentile(bs, 2.5), 6),
                    "ci_hi": round(np.percentile(bs, 97.5), 6), "pr_auc": round(r["pr_auc_mean"], 6), "brier": round(r["brier_mean"], 6)})
        print(f"{label:58s} {m:4s} n={len(y):6,} pos={int(y.sum()):5,} AUC {out[-1]['roc_auc']:.4f} ± {out[-1]['roc_auc_sd']:.4f} pooled {out[-1]['roc_auc_pooled']:.4f} [{out[-1]['ci_lo']:.4f}, {out[-1]['ci_hi']:.4f}]")
    return out


def part_variants(aud, raw, cat, a, rng):
    H = C.PRIMARY_HORIZON; rows = []
    for label, kw in [("primary: founded within 5 years", {}),
                      ("(a) ... and >= 1 company still in operation", {"seriousness": "active"}),
                      ("(b) ... and company 1 last-year sales > 0", {"seriousness": "sales"}),
                      ("(c) ... and >= 2 companies founded", {"seriousness": "serial"}),
                      ("excluding founders with first founding < graduation year", {"exclude_pregrad_founders": True}),
                      ("excluding founders with first founding <= graduation year", {"exclude_pregrad_founders": "at_or_before"}),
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
    df = pd.DataFrame([{"m": m_imp, "n": len(sub), "auc_pooled_mean": round(qbar, 6), "between_sd": round(np.sqrt(Bv), 6),
                        "within_var": W, "between_var": Bv, "total_var": T, "ci_lo": round(qbar - 1.96 * np.sqrt(T), 6),
                        "ci_hi": round(qbar + 1.96 * np.sqrt(T), 6), "fmi": round(fmi, 6),
                        "base_rate_mean": round(float(np.mean(rates)), 6)}])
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
    df = pd.DataFrame([{"model": "LR, 15 predictors", "roc_auc_pooled": round(roc_auc_score(y, p0), 6), "delta": np.nan, "ci_lo": np.nan, "ci_hi": np.nan},
                       {"model": "LR + gender x mother owner + parental owner x school", "roc_auc_pooled": round(roc_auc_score(y, p1), 6),
                        "delta": round(roc_auc_score(y, p1) - roc_auc_score(y, p0), 6), "ci_lo": round(np.percentile(d, 2.5), 6), "ci_hi": round(np.percentile(d, 97.5), 6)}])
    df.to_csv(C.RESULTS / "robustness_interactions.csv", index=False); print(df.to_string(index=False))


def part_interact_coef(aud, raw, cat):
    """Explicit product terms with Wald 95% CIs (unpenalized logistic regression on the pipeline's design matrix, full
    primary sample). Companion to part_interact, which reports the out-of-fold AUC gain of the same two contrasts."""
    import statsmodels.api as sm
    m, y = build_outcome(aud, raw, "undergrad", C.PRIMARY_HORIZON); y = np.asarray(y, dtype=float)
    X = aud.loc[m, C.NUMERIC + cat].reset_index(drop=True)
    cat = [c for c in cat if c != "Program"]  # program nests within school: with both, the unpenalized fit is not identified
    pre = build_preprocessor(C.NUMERIC, cat, True).fit(X[C.NUMERIC + cat])
    T = pre.transform(X[C.NUMERIC + cat]); D = pd.DataFrame(T.toarray() if hasattr(T, "toarray") else T, columns=pre.get_feature_names_out())
    D.columns = [c.replace("num__", "").replace("cat__", "") for c in D.columns]
    # drop one reference level per categorical so the unpenalized fit is identified (the reference is the most frequent level)
    for v in cat:
        cols = [c for c in D.columns if c.startswith(v + "_")]
        if len(cols) > 1:
            ref = D[cols].sum().idxmax(); D = D.drop(columns=[ref])
    D = D.loc[:, D.std() > 0]
    D = D.drop(columns=[c for c in D.columns if c == "School_OTHER"])  # no founders in the residual school group: complete separation
    from scipy.linalg import qr
    def independent(M):  # pivoted QR: indices of a maximal linearly independent column set
        _, Rm, piv = qr(M, mode="economic", pivoting=True)
        return sorted(piv[: int((np.abs(np.diag(Rm)) > 1e-8 * np.abs(Rm[0, 0])).sum())])
    keep = [i - 1 for i in independent(np.column_stack([np.ones(len(D)), D.values])) if i > 0]
    D = D.iloc[:, keep].copy()  # base design made full rank (intercept protected)
    woman = (X["Gender"].astype(str) == "F").astype(float).values
    mother = (X["Mother_Occupation_At_Enrollment"] == OWNER).astype(float).values
    parent = ((X["Father_Occupation_At_Enrollment"] == OWNER) | (X["Mother_Occupation_At_Enrollment"] == OWNER)).astype(float).values
    D["woman x mother owner"] = woman * mother
    schools = [c for c in D.columns if c.startswith("School_")]
    for c in schools:
        D[f"parental owner x {c[7:]}"] = parent * D[c].values
    # remove linearly dependent columns (e.g. a missing indicator that duplicates a MISSING one-hot level) so the
    # unpenalized fit is identified; pivoted QR keeps the first independent set in column order
    Dc = sm.add_constant(D, has_constant="add")
    terms = ["woman x mother owner"] + [f"parental owner x {c[7:]}" for c in schools]
    dependent = [t for t in terms if t not in set(Dc.columns[independent(Dc.values)])]
    Dc = Dc.drop(columns=dependent)
    res = sm.Logit(y, Dc).fit(disp=0, maxiter=500, method="newton")
    ci = res.conf_int()
    rows = []
    for term in terms:
        if term in dependent:
            rows.append({"term": term, "coef": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_value": np.nan, "n": int(len(y)), "note": "not estimable: the residual school group has no founders (complete separation); it is pooled with the reference school"}); continue
        rows.append({"term": term, "coef": round(float(res.params[term]), 6), "ci_lo": round(float(ci.loc[term, 0]), 6), "ci_hi": round(float(ci.loc[term, 1]), 6),
                     "p_value": round(float(res.pvalues[term]), 6), "n": int(len(y)), "note": "log-odds; unpenalized logistic regression with 14 predictors (program omitted because it nests within school), full primary sample; school reference = most frequent school; the residual school group (OTHER) is pooled with the reference"})
    df = pd.DataFrame(rows); df.to_csv(C.RESULTS / "robustness_interaction_coefficients.csv", index=False); print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["variants", "bounds", "compare", "mi", "interact", "interact_coef", "all"], default="all")
    ap.add_argument("--repeats", type=int, default=C.N_REPEATS); ap.add_argument("--boot", type=int, default=C.N_BOOT)
    a = ap.parse_args()
    aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW); cat = C.categorical_for("undergrad")
    rng = np.random.default_rng(C.SEED)
    if a.part in ("variants", "all"): part_variants(aud, raw, cat, a, rng)
    if a.part in ("bounds", "all"): part_bounds(aud, raw, cat, a, rng)
    if a.part in ("compare", "all"): part_compare(aud, raw, cat)
    if a.part in ("mi", "all"): part_mi(aud, raw, cat, a, rng)
    if a.part in ("interact", "all"): part_interact(aud, raw, cat, a, rng)
    if a.part in ("interact_coef", "all"): part_interact_coef(aud, raw, cat)


if __name__ == "__main__":
    main()
