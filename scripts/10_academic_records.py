"""Extension: administrative academic records (graduation GPA, failed credit
units) added to the audited predictor set.

Manuscript v2 specification: undergraduates, founded within 5 years of
graduation, cohorts <= survey_year - 5, founders without a founding year
excluded; age at graduation instead of survey-time age; tuned LR / HGB held
fixed; repeated stratified 5-fold CV (N_REPEATS) for fold mean +- SD; pooled
out-of-fold predictions (5-fold, SEED) with a paired percentile bootstrap
(N_BOOT) for AUC intervals and the difference against T0.

Outputs (results/academic/):
  academic_cv.csv            fold mean +- SD, pooled AUC, PR-AUC, Brier, top-10% lift
  academic_bootstrap.csv     pooled AUC [95% CI] and paired delta vs T0 [95% CI]
  academic_shap_share.csv    cross-fitted SHAP share (LR, HGB) and grouped
                             permutation importance (LR), 17 predictors, primary
  academic_descriptives.csv  founding rate by GPA quintile; any failed unit
  academic_logit_or.csv      OR per SD of GPA, unadjusted and adjusted
  academic_coverage.csv      matching and missing-code counts (cleaning log addendum)
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from entrep import config as C
from entrep.academic import add_age_at_graduation, load_academic, merge_academic
from entrep.data import load_audited, load_raw
from entrep.evaluation import evaluate, oof_predictions, summarise
from entrep.outcomes import build_outcome, survey_year
from entrep.preprocessing import build_preprocessor

warnings.filterwarnings("ignore")


def models():
    return {"LR": (LogisticRegression(random_state=C.SEED, **C.TUNED_LR), True),
            "HGB": (HistGradientBoostingClassifier(random_state=C.SEED, **C.TUNED_HGB), False)}


def feature_sets(cat):
    base = C.NUMERIC_V2
    return {"T0: 15 pre-graduation predictors": (base, cat),
            "T0 + GPA": (base + ["GPA"], cat),
            "T0 + GPA + failed units": (base + C.ACADEMIC_NUMERIC, cat),
            "GPA only": (["GPA"], []),
            "GPA + failed units only": (C.ACADEMIC_NUMERIC, [])}


def samples(aud, raw, sy):
    out = {}
    m, y = build_outcome(aud, raw, "undergrad", 5)
    out["within 5 yrs, undergraduates (primary)"] = (m, y)
    gpa_obs = m & aud["GPA"].notna().values
    out["within 5 yrs, GPA observed only"] = (gpa_obs, y[aud.loc[m, "GPA"].notna().values])
    m10, y10 = build_outcome(aud, raw, "undergrad", 10)
    out["within 10 yrs, undergraduates"] = (m10, y10)
    me, ye = build_outcome(aud, raw, "undergrad", None)
    out["ever founded, undergraduates"] = (me, ye)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=C.N_REPEATS)
    ap.add_argument("--boot", type=int, default=C.N_BOOT)
    a = ap.parse_args()
    out = C.RESULTS / "academic"; out.mkdir(parents=True, exist_ok=True)
    aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW); sy = survey_year(raw)
    aud = merge_academic(aud, load_academic(C.DATA_ACADEMIC))
    aud = add_age_at_graduation(aud, sy)
    cat = C.categorical_for("undergrad")
    under = aud["Degree_Level"] == "Profesional"

    # --- coverage / cleaning-log addendum ---
    cov = aud.loc[under]
    _age = pd.to_numeric(cov.Age, errors="coerce") - (sy - pd.to_numeric(cov.Graduation_Year, errors="coerce"))
    _oob = _age.notna() & ~_age.between(*C.AGE_AT_GRADUATION_BOUNDS)
    cov_rows = [("undergraduate respondents matched to an academic record", int(under.sum())),
                ("GPA numeric (OK)", int((cov.GPA_missing_code == "OK").sum())),
                ("GPA 'SD' -> missing", int((cov.GPA_missing_code == "SD").sum())),
                ("GPA 0 -> missing", int((cov.GPA_missing_code == "ZERO").sum())),
                ("GPA 0 rows with Failed_Units_raw = 0", int(((cov.GPA_missing_code == "ZERO") & (cov.Failed_Units_raw == 0)).sum())),
                ("GPA 0 rows in cohorts < 2000 (share)", round((cov.loc[cov.GPA_missing_code == "ZERO", "Graduation_Year"] < 2000).mean(), 3)),
                ("GPA observed share, undergraduates", round(cov.GPA.notna().mean(), 6)),
                ("GPA observed share, cohorts >= 2000", round(cov.loc[cov.Graduation_Year >= 2000, "GPA"].notna().mean(), 6)),
                ("GPA observed share, cohorts < 1990", round(cov.loc[cov.Graduation_Year < 1990, "GPA"].notna().mean(), 6)),
                ("GPA min / mean / sd / max (observed)", f"{cov.GPA.min():.2f} / {cov.GPA.mean():.2f} / {cov.GPA.std():.2f} / {cov.GPA.max():.2f}"),
                ("share with >= 1 failed unit (observed)", round((cov.Failed_Units > 0).mean(), 6)),
                ("corr(GPA, Graduation_Year)", round(cov[["GPA", "Graduation_Year"]].corr().iloc[0, 1], 3)),
                ("Age_At_Graduation out of bounds -> missing (undergraduates)", int(_oob.sum()))]
    pd.DataFrame(cov_rows, columns=["item", "value"]).to_csv(out / "academic_coverage.csv", index=False)
    print(pd.DataFrame(cov_rows, columns=["item", "value"]).to_string(index=False))

    # --- CV and bootstrap ---
    rng = np.random.default_rng(C.SEED)
    cv_rows, boot_rows = [], []
    for sname, (mask, y) in samples(aud, raw, sy).items():
        y = pd.Series(np.asarray(y)); n = len(y)
        print(f"\n## {sname}: n={n:,} base rate {y.mean():.3f}")
        if sname.startswith("within 5 yrs, GPA"):
            assert aud.loc[mask, "GPA"].notna().all()
        gpa_obs_share = aud.loc[mask, "GPA"].notna().mean()
        oof = {}
        for fname, (num, c) in feature_sets(cat).items():
            X = aud.loc[mask, num + c].reset_index(drop=True)
            for m, (est, sc) in models().items():
                if not c and m == "HGB":
                    continue
                folds = evaluate(est, build_preprocessor(num, c, sc), X, y, n_repeats=a.repeats)
                r = summarise(folds, m)
                p = oof_predictions(est, build_preprocessor(num, c, sc), X, y)
                oof[(fname, m)] = p
                top = p >= np.quantile(p, 0.9)
                cv_rows.append({"sample": sname, "n": n, "base_rate": round(y.mean(), 6), "gpa_observed_share": round(gpa_obs_share, 6),
                                "features": fname, "model": m,
                                "roc_auc": round(r["roc_auc_mean"], 6), "roc_auc_sd": round(r["roc_auc_sd"], 6),
                                "roc_auc_pooled": round(roc_auc_score(y, p), 6),
                                "pr_auc": round(average_precision_score(y, p), 6), "brier": round(brier_score_loss(y, p), 6),
                                "top10_lift": round(y[top].mean() / y.mean(), 3)})
                print(f"  {fname:32s} {m:4s} AUC {r['roc_auc_mean']:.4f} ± {r['roc_auc_sd']:.4f} pooled {roc_auc_score(y, p):.4f}")
        idx = [rng.integers(0, n, n) for _ in range(a.boot)]
        yv = y.values
        for m in ("LR", "HGB"):
            base = oof[("T0: 15 pre-graduation predictors", m)]
            ab = np.array([roc_auc_score(yv[i], base[i]) for i in idx])
            boot_rows.append({"sample": sname, "model": m, "features": "T0: 15 pre-graduation predictors",
                              "roc_auc": round(roc_auc_score(yv, base), 6), "ci_lo": round(np.percentile(ab, 2.5), 6),
                              "ci_hi": round(np.percentile(ab, 97.5), 6), "delta_vs_T0": np.nan, "delta_lo": np.nan, "delta_hi": np.nan})
            for fname in ("T0 + GPA", "T0 + GPA + failed units"):
                p = oof[(fname, m)]
                aa = np.array([roc_auc_score(yv[i], p[i]) for i in idx]); d = aa - ab
                boot_rows.append({"sample": sname, "model": m, "features": fname,
                                  "roc_auc": round(roc_auc_score(yv, p), 6), "ci_lo": round(np.percentile(aa, 2.5), 6),
                                  "ci_hi": round(np.percentile(aa, 97.5), 6),
                                  "delta_vs_T0": round(roc_auc_score(yv, p) - roc_auc_score(yv, base), 6),
                                  "delta_lo": round(np.percentile(d, 2.5), 6), "delta_hi": round(np.percentile(d, 97.5), 6)})
    pd.DataFrame(cv_rows).to_csv(out / "academic_cv.csv", index=False)
    bdf = pd.DataFrame(boot_rows); bdf.to_csv(out / "academic_bootstrap.csv", index=False)
    print("\n" + bdf.to_string(index=False))

    # --- cross-fitted SHAP shares and grouped permutation importance (primary, 17 predictors) ---
    mask, y = build_outcome(aud, raw, "undergrad", 5); y = pd.Series(y)
    num = C.NUMERIC_V2 + C.ACADEMIC_NUMERIC
    X = aud.loc[mask, num + cat].reset_index(drop=True)
    shares = {}
    for m, (est, sc) in models().items():
        acc = None; names = None
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(X, y):
            pipe = Pipeline([("p", build_preprocessor(num, cat, sc)), ("m", est)]).fit(X.iloc[tr], y.iloc[tr])
            Xt_tr = pipe[:-1].transform(X.iloc[tr]); Xt_te = pipe[:-1].transform(X.iloc[te])
            fold_names = list(pipe[:-1].get_feature_names_out())
            if m == "LR":
                sv = shap.LinearExplainer(pipe[-1], Xt_tr, feature_perturbation="interventional").shap_values(Xt_te)
            else:
                sv = shap.TreeExplainer(pipe[-1]).shap_values(Xt_te); sv = sv[1] if isinstance(sv, list) else sv
            sv = pd.DataFrame(sv, columns=fold_names)
            if names is None:
                names = fold_names
            sv = sv.reindex(columns=names, fill_value=0.0)
            acc = sv if acc is None else pd.concat([acc, sv], ignore_index=True)

        def src(n):
            n2 = n.split("__", 1)[1].replace("missingindicator_", "")
            for v in sorted(num + cat, key=len, reverse=True):
                if n2 == v or n2.startswith(v + "_"):
                    return v
            return n2
        groups = {}
        for n in names:
            groups.setdefault(src(n), []).append(n)
        imp = pd.Series({v: acc[cols].sum(axis=1).abs().mean() for v, cols in groups.items()})
        shares[m] = imp / imp.sum()
    perm = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(X, y):
        est, sc = models()["LR"]
        pipe = Pipeline([("p", build_preprocessor(num, cat, sc)), ("m", est)]).fit(X.iloc[tr], y.iloc[tr])
        Xte = X.iloc[te].reset_index(drop=True); base = roc_auc_score(y.iloc[te], pipe.predict_proba(Xte)[:, 1]); d = {}
        for v in num + cat:
            drops = []
            for _ in range(10):  # 10 permutations per fold, averaged; SD over folds
                Xp = Xte.copy(); Xp[v] = rng.permutation(Xp[v].values)
                drops.append(base - roc_auc_score(y.iloc[te], pipe.predict_proba(Xp)[:, 1]))
            d[v] = float(np.mean(drops))
        perm.append(d)
    perm = pd.DataFrame(perm)
    sh = pd.DataFrame({"shap_share_lr": shares["LR"], "shap_share_hgb": shares["HGB"],
                       "perm_delta_auc_lr": perm.mean(), "perm_delta_auc_lr_sd": perm.std(ddof=0)}).sort_values("shap_share_lr", ascending=False)
    sh.round(6).to_csv(out / "academic_shap_share.csv"); print("\n" + sh.round(3).to_string())

    # --- descriptives and odds ratios (primary sample, GPA observed) ---
    b = aud.loc[mask].reset_index(drop=True).assign(y=y.values)
    b = b[b.GPA.notna()].copy()
    b["GPA_quintile"] = pd.qcut(b.GPA, 5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
    desc = b.groupby("GPA_quintile", observed=True).agg(gpa_mean=("GPA", "mean"), gpa_min=("GPA", "min"), gpa_max=("GPA", "max"),
                                                       rate_5y=("y", "mean"), n=("y", "size")).round(4)
    fail = b.assign(any_failed=(b.Failed_Units > 0)).groupby("any_failed").agg(rate_5y=("y", "mean"), n=("y", "size")).round(4)
    fail.index = ["no failed unit", ">= 1 failed unit"]
    pd.concat([desc, fail.rename_axis("GPA_quintile")]).to_csv(out / "academic_descriptives.csv")
    print("\n" + desc.to_string() + "\n" + fail.to_string())
    d = b.copy(); gsd = d.GPA.std()
    d["GPA_z"] = (d.GPA - d.GPA.mean()) / gsd; d["AnyFail"] = (d.Failed_Units > 0).astype(int)
    d["Female"] = (d.Gender == "F").astype(int); d["Schol"] = (d.Scholarship == "Yes").astype(int)
    d["GY_c"] = d.Graduation_Year - 2010
    d["FatherOwner"] = (d.Father_Occupation_At_Enrollment == "Partner or owner of a company").astype(int)
    Xm = sm.add_constant(pd.get_dummies(d[["GPA_z", "AnyFail", "GY_c", "Female", "Schol", "FatherOwner", "School"]],
                                        columns=["School"], drop_first=True, dtype=float))
    r = sm.Logit(d.y.astype(int), Xm).fit(disp=0, maxiter=500)
    r0 = sm.Logit(d.y.astype(int), sm.add_constant(d[["GPA_z"]])).fit(disp=0)
    ors = pd.DataFrame({"OR": np.exp(r.params), "ci_lo": np.exp(r.conf_int()[0]), "ci_hi": np.exp(r.conf_int()[1]), "p": r.pvalues}).loc[["GPA_z", "AnyFail"]]
    ors.loc["GPA_z (unadjusted)"] = [np.exp(r0.params["GPA_z"]), np.exp(r0.conf_int().loc["GPA_z", 0]), np.exp(r0.conf_int().loc["GPA_z", 1]), r0.pvalues["GPA_z"]]
    ors["note"] = f"per 1 SD of GPA = {gsd:.2f} points; adjusted for graduation year, gender, scholarship, father business owner, school; n = {len(d):,}"
    ors.round(4).to_csv(out / "academic_logit_or.csv"); print("\n" + ors.round(3).to_string())


if __name__ == "__main__":
    main()
