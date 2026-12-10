"""Analyses requested in the simulated review of 4 Dec 2026 (paper/simulated_review_2026-12-04.md, group B).

Parts (each writes one CSV in results/):
  forward    cohort-forward validation: tuned LR/HGB fitted on cohorts <= TRAIN_LAST (2008), scored on
             2009-2013 and 2014-2018 (all observable at 5 years by 2023); with and without Graduation_Year.
             -> robustness_cohort_forward.csv
  ops        operating-point table from the nested-CV out-of-fold LR predictions: at the top 5/10/20/30 %,
             selected share, precision, recall, overall and by gender and father's business ownership.
             -> fairness_operating_point.csv
  calib      calibration slope / intercept / mean predicted vs observed within gender, school and decade,
             LR and HGB out-of-fold predictions. -> calibration_by_group.csv
  tiers      contamination-gradient variants without the outcome-defined response options:
             T1c without Q46#1_2 ("partner in a company"); T2a with the "Owner" position and the
             "Self employment" firm-size options masked; T2a without the position and firm-size items.
             -> contamination_gradient_variants.csv
  subsets    predictor subsets: registry-only (gender, campus, program, school, graduation year);
             all 15 without gender; all 15 without gender, school and program. -> robustness_predictor_subsets.csv
  window     window truncation: primary H = 5 on cohorts <= 2017; H = 4 on cohorts <= 2018; share of
             positives in the 2014-2018 cohorts whose first founding falls in year +5. -> robustness_window_truncation.csv
  father     father's occupation contrasts: owner vs all others; self-employed (owner, trader, freelancer)
             vs employee; share with an owner father. -> descriptives_father_occupation.csv
  mnar       founding-year recall-error sensitivity: all years shifted by -2..+2, heaped years jittered
             -> robustness_founding_year_shift.csv
  rake       raked weights to registry margins (gender, school, Monterrey vs other, decade); weighted rate and
             out-of-fold AUC; founder over-response bound. -> robustness_raking.csv
  tripod     missingness and number of one-hot columns per predictor; logistic coefficients of the tuned LR
             fitted on the full primary sample. -> predictor_missingness.csv, lr_coefficients_full.csv

Usage: python scripts/22_reviewer_checks.py [--parts forward,ops,...] [--boot 2000] [--repeats 2]
"""
import argparse
import warnings

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from entrep import config as C
from entrep.data import align_raw_to_audited, clean_series, load_audited, load_raw
from entrep.evaluation import evaluate, oof_predictions, summarise
from entrep.outcomes import build_outcome, first_founding_year
from entrep.preprocessing import build_preprocessor
from entrep.tiers import define_tiers

warnings.filterwarnings("ignore")
R = C.RESULTS
OWNER = "Partner or owner of a company"
EMPLOYEE = "Employee of a company"
SELF_EMPLOYED = [OWNER, "Trader", "Freelancer"]
TRAIN_LAST = 2008


def models():
    return {"LR": (LogisticRegression(random_state=C.SEED, **C.TUNED_LR), True),
            "HGB": (HistGradientBoostingClassifier(random_state=C.SEED, **C.TUNED_HGB), False)}


def boot_idx(n, B, rng):
    return [rng.integers(0, n, n) for _ in range(B)]


def calib(y, p):
    """Logistic recalibration slope and intercept of y on logit(p), and calibration-in-the-large
    measured as logit(observed rate) - logit(mean predicted probability)."""
    from sklearn.linear_model import LogisticRegression as LRcal
    pc = np.clip(p, 1e-6, 1 - 1e-6); z = np.log(pc / (1 - pc)).reshape(-1, 1)
    m = LRcal(C=1e6, max_iter=1000).fit(z, y)
    lg = lambda q: float(np.log(q / (1 - q)))
    return float(m.coef_[0, 0]), float(m.intercept_[0]), lg(y.mean()) - lg(pc.mean())


def primary(aud, raw):
    mask, y = build_outcome(aud, raw, "undergrad", C.PRIMARY_HORIZON)
    d = aud.loc[mask].reset_index(drop=True); return d, np.asarray(y), mask


# ----------------------------------------------------------------------------- forward
def part_forward(aud, raw, cat, a, rng):
    d, y, _ = primary(aud, raw); gy = d.Graduation_Year
    rows = []
    for drop_year in (False, True):
        num = [c for c in C.NUMERIC if not (drop_year and c == "Graduation_Year")]
        cols = num + cat
        tr = gy <= TRAIN_LAST
        for m, (est, sc) in models().items():
            pipe = Pipeline([("prep", build_preprocessor(num, cat, sc)), ("clf", clone(est))]).fit(d.loc[tr, cols], y[tr])
            for lo, hi in ((2009, 2013), (2014, 2018)):
                te = gy.between(lo, hi); p = pipe.predict_proba(d.loc[te, cols])[:, 1]; yt = y[te]
                idx = boot_idx(len(yt), a.boot, rng); bs = np.array([roc_auc_score(yt[i], p[i]) for i in idx])
                slope, intercept, citl = calib(yt, p)
                oof_same = round(roc_auc_score(yt, load_oof(m.lower(), d, y)[te.values]), 6) if not drop_year else np.nan
                rows.append({"predictors": "15 (with graduation year)" if not drop_year else "14 (without graduation year)", "model": m, "pooled_oof_auc_same_cohorts": oof_same,
                             "train_cohorts": f"<= {TRAIN_LAST}", "n_train": int(tr.sum()), "test_cohorts": f"{lo}-{hi}", "n_test": int(te.sum()),
                             "base_rate_test": round(yt.mean(), 6), "mean_predicted": round(p.mean(), 6),
                             "roc_auc": round(roc_auc_score(yt, p), 6), "ci_lo": round(np.percentile(bs, 2.5), 6), "ci_hi": round(np.percentile(bs, 97.5), 6),
                             "calibration_slope": round(slope, 6), "calibration_intercept": round(intercept, 6), "calibration_in_the_large": round(citl, 6),
                             "top10_precision": round(yt[np.argsort(-p)[: max(1, len(p) // 10)]].mean(), 6)})
                print(f"forward {rows[-1]['predictors']:28s} {m:4s} test {lo}-{hi} n={int(te.sum()):5,} AUC {rows[-1]['roc_auc']:.3f} [{rows[-1]['ci_lo']:.3f}, {rows[-1]['ci_hi']:.3f}] slope {slope:.2f} CITL {citl:+.2f} pred {p.mean():.3f} obs {yt.mean():.3f}")
    pd.DataFrame(rows).to_csv(R / "robustness_cohort_forward.csv", index=False)


# ----------------------------------------------------------------------------- ops
def load_oof(model, d, y):
    o = pd.read_csv(R / "nested" / f"undergrad_h{C.PRIMARY_HORIZON}" / f"{model}_oof.csv").sort_values("row")
    assert len(o) == len(d) and (o.y.values == y).all(), "out-of-fold file does not match the primary sample"
    return o.p.values


def part_ops(aud, raw, cat, a, rng):
    """Selection rate, precision, recall, false-negative and false-positive rate by group at fixed top-fraction
    thresholds, for the full 15-predictor logistic model (nested-CV out-of-fold predictions) and for the
    14-predictor model without gender (fixed-setting out-of-fold predictions, same folds as part_subsets)."""
    d, y, _ = primary(aud, raw); ys = pd.Series(y)
    groups = {"all": np.ones(len(d), bool),
              "women": (d.Gender == "F").values, "men": (d.Gender == "M").values,
              "father owner": (d.Father_Occupation_At_Enrollment == OWNER).values,
              "father not owner": (d.Father_Occupation_At_Enrollment != OWNER).values}
    est, sc = models()["LR"]; cc = [c for c in cat if c != "Gender"]
    preds = {"all 15 predictors": load_oof("lr", d, y),
             "14 predictors (without gender)": oof_predictions(est, build_preprocessor(C.NUMERIC, cc, sc), d[C.NUMERIC + cc], ys)}
    rows = []
    for pset, p in preds.items():
        for frac in (0.05, 0.10, 0.20, 0.30):
            thr = np.quantile(p, 1 - frac); sel = p >= thr
            for g, gm in groups.items():
                s, yy = sel[gm], y[gm]
                rows.append({"predictor_set": pset, "top_fraction": frac, "threshold": round(thr, 6), "group": g, "n": int(gm.sum()), "base_rate": round(yy.mean(), 6),
                             "selected_share": round(s.mean(), 6), "n_selected": int(s.sum()), "precision": round(yy[s].mean(), 6) if s.any() else np.nan,
                             "recall": round(yy[s].sum() / yy.sum(), 6), "false_negative_rate": round(1 - yy[s].sum() / yy.sum(), 6),
                             "false_positive_rate": round(s[yy == 0].mean(), 6),
                             "lift": round(yy[s].mean() / yy.mean(), 6) if s.any() else np.nan})
    df = pd.DataFrame(rows); df.to_csv(R / "fairness_operating_point.csv", index=False)
    print(df[df.top_fraction == 0.10].to_string(index=False))


# ----------------------------------------------------------------------------- calib
def part_calib(aud, raw, cat, a, rng):
    d, y, _ = primary(aud, raw); rows = []
    for m in ("lr", "hgb"):
        p = load_oof(m, d, y)
        dec = (d.Graduation_Year // 10 * 10).astype(int).astype(str) + "s"
        fown = pd.Series(np.where(d.Father_Occupation_At_Enrollment == OWNER, "father owner", "father not owner"), index=d.index)
        schol = pd.Series(np.where(pd.to_numeric(d.Scholarship_Pct, errors="coerce").fillna(0) > 0, "scholarship", "no scholarship"), index=d.index)
        for gname, series in (("All", pd.Series(["All"] * len(d))), ("Gender", d.Gender), ("Father's business ownership", fown), ("Scholarship at enrollment", schol), ("School", d.School), ("Decade", dec)):
            for lvl in series.dropna().unique():
                gm = (series == lvl).values
                if gm.sum() < 300:
                    continue
                slope, intercept, citl = calib(y[gm], p[gm])
                rows.append({"model": m.upper(), "group": gname, "level": lvl, "n": int(gm.sum()), "observed": round(y[gm].mean(), 6),
                             "mean_predicted": round(p[gm].mean(), 6), "calibration_slope": round(slope, 6), "calibration_intercept": round(intercept, 6),
                             "calibration_in_the_large": round(citl, 6), "roc_auc": round(roc_auc_score(y[gm], p[gm]), 6)})
    df = pd.DataFrame(rows); df.to_csv(R / "calibration_by_group.csv", index=False); print(df.to_string(index=False))


# ----------------------------------------------------------------------------- tiers
def tier_block(aud_p, raw_p, y, base_cat, extra, label, desc, a, rng, idx, base_oof, recode=None):
    X = aud_p[C.NUMERIC + base_cat].copy()
    for c in extra:
        s = clean_series(raw_p[c])
        if recode and c in recode:
            s = s.replace(recode[c])
        X[c] = s.values
    num = C.NUMERIC + [c for c in extra if pd.to_numeric(X[c], errors="coerce").notna().sum() > 0.9 * X[c].notna().sum() and X[c].nunique() > 10]
    cat = base_cat + [c for c in extra if c not in num]
    for c in num:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    rows = []
    for m, (est, sc) in models().items():
        r = summarise(evaluate(est, build_preprocessor(num, cat, sc), X, y, n_repeats=a.repeats), f"{label}|{m}")
        p = oof_predictions(est, build_preprocessor(num, cat, sc), X, y)
        bs = np.array([roc_auc_score(y.values[i], p[i]) for i in idx])
        row = {"tier": label, "description": desc, "model": m, "n_extra": len(extra), "roc_auc": round(r["roc_auc_mean"], 6), "roc_auc_sd": round(r["roc_auc_sd"], 6),
               "roc_auc_pooled": round(roc_auc_score(y, p), 6), "ci_lo": round(np.percentile(bs, 2.5), 6), "ci_hi": round(np.percentile(bs, 97.5), 6)}
        if label == "T0_audited":
            base_oof[m] = bs
        else:
            dd = bs - base_oof[m]; row.update({"delta_vs_T0": round(float(np.mean(dd)), 6), "delta_lo": round(np.percentile(dd, 2.5), 6), "delta_hi": round(np.percentile(dd, 97.5), 6)})
        print(f"{label:34s} {m:4s} pooled {row['roc_auc_pooled']:.4f} [{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]" + (f" Δ {row['delta_vs_T0']:+.4f} [{row['delta_lo']:+.4f}, {row['delta_hi']:+.4f}]" if 'delta_vs_T0' in row else ''))
        rows.append(row)
    return rows


def part_tiers(aud, raw, cat, a, rng):
    d, y, mask = primary(aud, raw); raw_p = align_raw_to_audited(raw, aud).loc[mask].reset_index(drop=True); y = pd.Series(y)
    idx = boot_idx(len(y), a.boot, rng); base = {}; tiers = define_tiers(raw.columns); rows = []
    rows += tier_block(d, raw_p, y, cat, [], "T0_audited", "15 pre-graduation predictors", a, rng, idx, base)
    q46 = tiers["T1c_Q46_network"][0]; career = tiers["T2a_career_trajectory"][0]
    rows += tier_block(d, raw_p, y, cat, q46, "T1c_Q46_network", "+ Tec contacts, all four items (as in the contamination-gradient table of the article)", a, rng, idx, base)
    rows += tier_block(d, raw_p, y, cat, [c for c in q46 if c != "Q46#1_2"], "T1c_without_business_partner_item", "+ Tec contacts without Q46#1_2 (partner in a company)", a, rng, idx, base)
    rows += tier_block(d, raw_p, y, cat, career, "T2a_career_trajectory", "+ career trajectory, all items (as in the contamination-gradient table of the article)", a, rng, idx, base)
    recode = {"Q11#1_1": {"Owner": "Other"}, "Q11#1_2": {"Owner": "Other"}, "Q11.1#1_1": {"Self employment": None}, "Q11.1#1_2": {"Self employment": None}}
    rows += tier_block(d, raw_p, y, cat, career, "T2a_owner_options_masked", "+ career trajectory with the 'Owner' position and 'Self employment' size options masked", a, rng, idx, base, recode=recode)
    no_pos = [c for c in career if not (c.startswith("Q11#1") or c.startswith("Q11.1#1"))]
    rows += tier_block(d, raw_p, y, cat, no_pos, "T2a_without_position_items", "+ career trajectory without the position and firm-size items (Q19 and Q18 only)", a, rng, idx, base)
    pd.DataFrame(rows).to_csv(R / "contamination_gradient_variants.csv", index=False)


# ----------------------------------------------------------------------------- subsets
def part_subsets(aud, raw, cat, a, rng):
    d, y, _ = primary(aud, raw); y = pd.Series(y); idx = boot_idx(len(y), a.boot, rng); rows = []; base = {}
    specs = [("all 15 predictors", C.NUMERIC, cat),
             ("registry only: gender, campus, program, school, graduation year", ["Graduation_Year"], ["Gender", "Campus", "Program", "School"]),
             ("all 15 without gender", C.NUMERIC, [c for c in cat if c != "Gender"]),
             ("all 15 without gender, school and program", C.NUMERIC, [c for c in cat if c not in ("Gender", "School", "Program")])]
    for label, num, cc in specs:
        X = d[num + cc]
        for m, (est, sc) in models().items():
            r = summarise(evaluate(est, build_preprocessor(num, cc, sc), X, y, n_repeats=a.repeats), m)
            p = oof_predictions(est, build_preprocessor(num, cc, sc), X, y); bs = np.array([roc_auc_score(y.values[i], p[i]) for i in idx])
            row = {"predictor_set": label, "model": m, "n_predictors": len(num) + len(cc), "roc_auc": round(r["roc_auc_mean"], 6), "roc_auc_sd": round(r["roc_auc_sd"], 6),
                   "roc_auc_pooled": round(roc_auc_score(y, p), 6), "ci_lo": round(np.percentile(bs, 2.5), 6), "ci_hi": round(np.percentile(bs, 97.5), 6),
                   "mean_pred_women": round(p[(d.Gender == "F").values].mean(), 6), "mean_pred_men": round(p[(d.Gender == "M").values].mean(), 6)}
            if label.startswith("all 15 predictors"):
                base[m] = bs
            else:
                dd = bs - base[m]; row.update({"delta_vs_full": round(float(np.mean(dd)), 6), "delta_lo": round(np.percentile(dd, 2.5), 6), "delta_hi": round(np.percentile(dd, 97.5), 6)})
            print(f"{label:62s} {m:4s} pooled {row['roc_auc_pooled']:.4f} [{row['ci_lo']:.4f}, {row['ci_hi']:.4f}] pred W/M {row['mean_pred_women']:.3f}/{row['mean_pred_men']:.3f}")
            rows.append(row)
    pd.DataFrame(rows).to_csv(R / "robustness_predictor_subsets.csv", index=False)


# ----------------------------------------------------------------------------- window
def part_window(aud, raw, cat, a, rng):
    raw_a = align_raw_to_audited(raw, aud); first = first_founding_year(raw_a); gy = aud.Graduation_Year
    rows = []
    specs = [("H = 5, cohorts <= 2018 (primary)", 5, 2018), ("H = 5, cohorts <= 2017", 5, 2017), ("H = 4, cohorts <= 2018", 4, 2018), ("H = 4, cohorts <= 2019", 4, 2019)]
    for label, H, last in specs:
        mask, y = build_outcome(aud, raw, "undergrad", H)
        keep = (gy.loc[mask] <= last).values; X = aud.loc[mask, C.NUMERIC + cat].reset_index(drop=True)[keep]; yy = pd.Series(np.asarray(y)[keep])
        idx = boot_idx(len(yy), a.boot, rng)
        for m, (est, sc) in models().items():
            r = summarise(evaluate(est, build_preprocessor(C.NUMERIC, cat, sc), X, yy, n_repeats=a.repeats), m)
            p = oof_predictions(est, build_preprocessor(C.NUMERIC, cat, sc), X, yy); bs = np.array([roc_auc_score(yy.values[i], p[i]) for i in idx])
            rows.append({"definition": label, "model": m, "n": len(yy), "positives": int(yy.sum()), "base_rate": round(yy.mean(), 6), "roc_auc": round(r["roc_auc_mean"], 6),
                         "roc_auc_sd": round(r["roc_auc_sd"], 6), "roc_auc_pooled": round(roc_auc_score(yy, p), 6), "ci_lo": round(np.percentile(bs, 2.5), 6), "ci_hi": round(np.percentile(bs, 97.5), 6)})
            print(f"{label:34s} {m:4s} n={len(yy):6,} rate {yy.mean():.3f} pooled {rows[-1]['roc_auc_pooled']:.4f}")
    # share of primary positives in the 2014-2018 cohorts whose first founding is in year +5 (the partly truncated year)
    mask, y = build_outcome(aud, raw, "undergrad", 5); d = aud.loc[mask]; lag = (first - gy).loc[mask]
    pos = np.asarray(y) == 1
    for lo, hi, lab in ((2014, 2018, "cohorts 2014-2018"), (2014, 2017, "cohorts 2014-2017 (2018 cannot contribute: its year +5 is the survey year)"), (1900, 2018, "all primary cohorts")):
        rec = d.Graduation_Year.between(lo, hi).values & pos
        rows.append({"definition": f"share of positives with first founding in year +5, {lab}", "model": "", "n": int(rec.sum()), "positives": int((lag[rec] == 5).sum()), "base_rate": round(float((lag[rec] == 5).mean()), 6)})
        print(f"share of positives in year +5, {lab}: {rows[-1]['base_rate']:.4f} ({rows[-1]['positives']}/{rows[-1]['n']})")
    for cy in range(2014, 2019):
        rec = (d.Graduation_Year == cy).values & pos
        rows.append({"definition": f"share of positives with first founding in year +5, cohort {cy}", "model": "", "n": int(rec.sum()), "positives": int((lag[rec] == 5).sum()), "base_rate": round(float((lag[rec] == 5).mean()), 6)})
    pd.DataFrame(rows).to_csv(R / "robustness_window_truncation.csv", index=False)


# ----------------------------------------------------------------------------- father
def part_father(aud, raw, cat, a, rng):
    d, y, _ = primary(aud, raw); f = d.Father_Occupation_At_Enrollment; rows = []
    def add(label, sel):
        rows.append({"contrast": label, "n": int(sel.sum()), "share_of_sample": round(float(sel.mean()), 6), "rate_5y": round(float(y[sel.values].mean()), 6)})
    add("father owner or partner of a company", f == OWNER); add("father not owner (all other answers)", f != OWNER)
    add("father self-employed (owner, trader or freelancer)", f.isin(SELF_EMPLOYED)); add("father employee of a company", f == EMPLOYEE)
    add("father other non-self-employed answers (manager, public servant, other, missing)", ~f.isin(SELF_EMPLOYED + [EMPLOYEE]))
    for lvl in f.value_counts().index[:8]:
        add(f"father = {lvl}", f == lvl)
    mo = d.Mother_Occupation_At_Enrollment; add("mother owner or partner of a company", mo == OWNER); add("either parent owner", (f == OWNER) | (mo == OWNER))
    df = pd.DataFrame(rows); df.to_csv(R / "descriptives_father_occupation.csv", index=False); print(df.to_string(index=False))


# ----------------------------------------------------------------------------- tripod
def part_tripod(aud, raw, cat, a, rng):
    d, y, _ = primary(aud, raw); rows = []
    prep = build_preprocessor(C.NUMERIC, cat, True).fit(d[C.NUMERIC + cat], y)
    names = prep.get_feature_names_out()
    for c in C.NUMERIC + cat:
        bare = [n.split("__", 1)[1] for n in names]
        if c in C.NUMERIC:
            n_cols = int(sum(1 for b in bare if b == c or b == f"missingindicator_{c}"))
        else:
            others = [o for o in C.NUMERIC + cat if o != c and o.startswith(c)]
            n_cols = int(sum(1 for b in bare if b.startswith(c + "_") and not any(b == o or b.startswith(o + "_") or b == f"missingindicator_{o}" for o in others)))
        rows.append({"predictor": c, "type": "numeric" if c in C.NUMERIC else "categorical", "n_missing": int(d[c].isna().sum()), "share_missing": round(float(d[c].isna().mean()), 6),
                     "n_levels_raw": int(d[c].nunique()) if c in cat else np.nan, "n_model_columns": n_cols})
    rows.append({"predictor": "total", "type": "", "n_missing": int(d[C.NUMERIC + cat].isna().any(axis=1).sum()), "share_missing": round(float(d[C.NUMERIC + cat].isna().any(axis=1).mean()), 6), "n_levels_raw": np.nan, "n_model_columns": int(sum(r["n_model_columns"] for r in rows))})
    pd.DataFrame(rows).to_csv(R / "predictor_missingness.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))
    est = LogisticRegression(random_state=C.SEED, **C.TUNED_LR)
    pipe = Pipeline([("prep", build_preprocessor(C.NUMERIC, cat, True)), ("clf", est)]).fit(d[C.NUMERIC + cat], y)
    coef = pd.DataFrame({"feature": pipe["prep"].get_feature_names_out(), "coefficient": pipe["clf"].coef_[0]})
    coef["odds_ratio"] = np.exp(coef.coefficient).round(3); coef["coefficient"] = coef.coefficient.round(4)
    coef = pd.concat([pd.DataFrame([{"feature": "intercept", "coefficient": round(float(pipe['clf'].intercept_[0]), 6), "odds_ratio": np.nan}]), coef])
    coef.to_csv(R / "lr_coefficients_full.csv", index=False); print(f"coefficients written: {len(coef)} rows (numeric predictors standardized; C = {C.TUNED_LR['C']})")


# ----------------------------------------------------------------------------- mnar
def part_mnar(aud, raw, cat, a, rng):
    """Recall-error sensitivity for the reported founding years (reviewer B10). The primary outcome is
    recomputed after shifting every founder's first founding year by a fixed delta (systematic recall
    error) and after a random jitter of the heaped years (those ending in 0 or 5), then LR and HGB are
    re-evaluated with the same repeated CV. Rows that leave the sample (founders whose shifted year is
    unknown relative to the window) are handled exactly as in build_outcome: no row leaves, because the
    shift is applied to the year itself."""
    rawa = align_raw_to_audited(raw, aud); sy = C.SURVEY_YEAR; H = C.PRIMARY_HORIZON
    founder = aud["is_entrepreneur"].values == 1; gy = aud["Graduation_Year"]; first = first_founding_year(rawa)
    base_mask = (aud["Degree_Level"] == "Profesional").values & gy.notna().values & (gy <= sy - H).values & ~(founder & first.isna().values)
    d = aud.loc[base_mask].reset_index(drop=True); f0 = first[base_mask].reset_index(drop=True); g = gy[base_mask].reset_index(drop=True); fd = founder[base_mask]
    X = d[C.NUMERIC + cat]; rows = []
    scenarios = [("reported years (primary)", 0, None), ("all founding years one year earlier", -1, None), ("all founding years two years earlier", -2, None),
                 ("all founding years one year later", +1, None), ("all founding years two years later", +2, None),
                 ("heaped years (ending in 0 or 5) jittered uniformly within +/-2 years", 0, 2)]
    for label, delta, jit in scenarios:
        f = f0 + delta
        if jit:
            heap = fd & (f0 % 5 == 0).values
            f = f.copy(); f[heap] = f0[heap] + rng.integers(-jit, jit + 1, int(heap.sum()))
        y = pd.Series((fd & (f <= g + H).values).astype(int)); idx = boot_idx(len(y), a.boot, rng)
        for m, (est, sc) in models().items():
            r = summarise(evaluate(est, build_preprocessor(C.NUMERIC, cat, sc), X, y, n_repeats=a.repeats), m)
            p = oof_predictions(est, build_preprocessor(C.NUMERIC, cat, sc), X, y); bs = np.array([roc_auc_score(y.values[i], p[i]) for i in idx])
            rows.append({"scenario": label, "shift_years": delta, "model": m, "n": len(y), "positives": int(y.sum()), "base_rate": round(y.mean(), 6),
                         "roc_auc": round(r["roc_auc_mean"], 6), "roc_auc_sd": round(r["roc_auc_sd"], 6), "roc_auc_pooled": round(roc_auc_score(y, p), 6),
                         "ci_lo": round(np.percentile(bs, 2.5), 6), "ci_hi": round(np.percentile(bs, 97.5), 6)})
            print(f"{label:70s} {m:4s} rate {y.mean():.3f} pooled {rows[-1]['roc_auc_pooled']:.4f} [{rows[-1]['ci_lo']:.4f}, {rows[-1]['ci_hi']:.4f}]")
    pd.DataFrame(rows).to_csv(R / "robustness_founding_year_shift.csv", index=False)


# ----------------------------------------------------------------------------- rake
def part_rake(aud, raw, cat, a, rng):
    """Raked-weights sensitivity (reviewer B11): respondents in the primary sample are raked (iterative
    proportional fitting) to the alumni-office registry margins by gender, school, Monterrey campus vs
    other, and graduation decade (decade margins restricted to cohorts <= SURVEY_YEAR - H; the other three
    margins are available for all cohorts only), then the weighted five-year founding rate and the weighted
    out-of-fold AUC are recomputed. Also reports the founder over-response bound: if founders responded k
    times more often than non-founders, the frame rate implied by the observed rate."""
    from entrep.academic import load_registry_tables
    d, y, _ = primary(aud, raw); Rg = load_registry_tables(C.DATA_ACADEMIC); H = C.PRIMARY_HORIZON
    yrs = Rg["years"]; yrs = yrs[yrs.year <= C.SURVEY_YEAR - H]
    dec_reg = yrs.assign(b=np.where(yrs.year < 1980, "<1980", (yrs.year // 10 * 10).astype(int).astype(str) + "s")).groupby("b").registry.sum()
    dec_res = pd.Series(np.where(d.Graduation_Year < 1980, "<1980", (d.Graduation_Year // 10 * 10).astype(int).astype(str) + "s"), index=d.index)
    school = d.School.where(d.School.isin(Rg["school"]["registry"].keys()), None)
    mty_reg = pd.Series({"MTY": Rg["campus"]["registry"]["MTY"], "other": sum(v for k, v in Rg["campus"]["registry"].items() if k != "MTY")})
    mty_res = pd.Series(np.where(d.Campus == "Monterrey", "MTY", "other"), index=d.index)
    margins = [("gender", d.Gender, pd.Series(Rg["gender"]["registry"])), ("school", school, pd.Series(Rg["school"]["registry"])),
               ("campus", mty_res, mty_reg), ("decade", dec_res, dec_reg)]
    w = np.ones(len(d))
    for it in range(50):
        for name, var, reg in margins:
            tgt = reg / reg.sum(); ok = var.notna().values
            for lvl, share in tgt.items():
                sel = ok & (var.values == lvl)
                if sel.sum(): w[sel] *= share * w[ok].sum() / w[sel].sum()
    w = w / w.mean()
    rows = []; p = {m: load_oof(m.lower(), d, y) for m in ("LR", "HGB")}
    idx = boot_idx(len(y), a.boot, rng)
    rows.append({"quantity": "weights: minimum", "LR": round(float(w.min()), 6), "HGB": round(float(w.min()), 6), "note": "weights normalized to mean 1"})
    rows.append({"quantity": "weights: median", "LR": round(float(np.median(w)), 3), "HGB": round(float(np.median(w)), 3), "note": ""})
    rows.append({"quantity": "weights: maximum", "LR": round(float(w.max()), 6), "HGB": round(float(w.max()), 6), "note": ""})
    rows.append({"quantity": "design effect (1 + squared coefficient of variation of the weights)", "LR": round(float(1 + w.var()), 3), "HGB": round(float(1 + w.var()), 3), "note": ""})
    rows.append({"quantity": "five-year founding rate, unweighted", "LR": round(float(y.mean()), 6), "HGB": round(float(y.mean()), 6), "note": ""})
    rows.append({"quantity": "five-year founding rate, raked", "LR": round(float(np.average(y, weights=w)), 6), "HGB": round(float(np.average(y, weights=w)), 6), "note": "registry margins: gender, school, Monterrey vs other campus, decade (cohorts up to 2018)"})
    for name, var, reg in margins:
        tgt = (reg / reg.sum()).round(3).to_dict(); obs = var.value_counts(normalize=True).round(3).to_dict(); wtd = pd.Series(w, index=var.index).groupby(var).sum(); wtd = (wtd / wtd.sum()).round(3).to_dict()
        rows.append({"quantity": f"margin check: {name}", "LR": "", "HGB": "", "note": f"registry {tgt}; respondents {obs}; raked {wtd}"})
    auc_u = {m: round(roc_auc_score(y, p[m]), 6) for m in p}; auc_w = {m: round(roc_auc_score(y, p[m], sample_weight=w), 6) for m in p}
    ci = {m: np.percentile([roc_auc_score(y[i], p[m][i], sample_weight=w[i]) for i in idx], [2.5, 97.5]).round(4) for m in p}
    rows.append({"quantity": "out-of-fold AUC, unweighted", "LR": auc_u["LR"], "HGB": auc_u["HGB"], "note": ""})
    rows.append({"quantity": "out-of-fold AUC, raked", "LR": auc_w["LR"], "HGB": auc_w["HGB"], "note": f"95% bootstrap CI LR [{ci['LR'][0]:.3f}, {ci['LR'][1]:.3f}], HGB [{ci['HGB'][0]:.3f}, {ci['HGB'][1]:.3f}]"})
    pr = y.mean()
    for k in (1.5, 2.0, 3.0):
        rows.append({"quantity": f"frame founding rate if founders responded {k:g}x more often", "LR": round(pr / (pr + k * (1 - pr)), 6), "HGB": round(pr / (pr + k * (1 - pr)), 6), "note": "odds(observed) = k x odds(frame); AUC is unchanged in expectation when response depends on the outcome alone"})
    out = pd.DataFrame(rows); out.to_csv(R / "robustness_raking.csv", index=False); print(out.to_string())


# ----------------------------------------------------------------------------- skip
def part_skip(aud, raw, cat, a, rng):
    """Skip-pattern leakage in the contamination gradient (reviewer): for each structured tier, the share of rows
    with at least one missing added item, and the AUC of the audited predictors plus the tier's missingness
    indicators alone (one 0/1 column per added item, no item content)."""
    d, y, mask = primary(aud, raw); raw_p = align_raw_to_audited(raw, aud).loc[mask].reset_index(drop=True); y = pd.Series(y)
    idx = boot_idx(len(y), a.boot, rng); tiers = define_tiers(raw.columns); rows = []
    est, sc = models()["LR"]
    p0 = oof_predictions(est, build_preprocessor(C.NUMERIC, cat, sc), d[C.NUMERIC + cat], y); b0 = np.array([roc_auc_score(y.values[i], p0[i]) for i in idx])
    rows.append({"tier": "T0_audited", "n_items": 0, "share_rows_any_missing": np.nan, "roc_auc_pooled": round(roc_auc_score(y, p0), 6), "delta_vs_T0": np.nan, "delta_lo": np.nan, "delta_hi": np.nan})
    for t in ("T1a_Q21_at_grad", "T1b_Q21_today", "T1c_Q46_network", "T2a_career_trajectory", "T2b_current_status", "T3_structural"):
        cols = tiers[t][0]; M = pd.DataFrame({f"miss_{c}": clean_series(raw_p[c]).isna().astype(int).values for c in cols})
        X = pd.concat([d[C.NUMERIC + cat].reset_index(drop=True), M], axis=1)
        p = oof_predictions(est, build_preprocessor(C.NUMERIC + list(M.columns), cat, sc), X, y); bs = np.array([roc_auc_score(y.values[i], p[i]) for i in idx]); dd = bs - b0
        rows.append({"tier": t, "n_items": len(cols), "share_rows_any_missing": round(float(M.max(axis=1).mean()), 6), "roc_auc_pooled": round(roc_auc_score(y, p), 6),
                     "delta_vs_T0": round(float(dd.mean()), 6), "delta_lo": round(np.percentile(dd, 2.5), 6), "delta_hi": round(np.percentile(dd, 97.5), 6)})
        print(f"{t:24s} items {len(cols):3d} any-missing {rows[-1]['share_rows_any_missing']:.3f} AUC(T0+indicators) {rows[-1]['roc_auc_pooled']:.4f} Δ {rows[-1]['delta_vs_T0']:+.4f}")
    pd.DataFrame(rows).to_csv(R / "contamination_gradient_skip_patterns.csv", index=False)


# ----------------------------------------------------------------------------- overresp
def part_overresp(aud, raw, cat, a, rng):
    """Founder over-response that depends on outcome x predictor (reviewer): founders in a named group are assumed to
    have responded k times LESS often than the other founders, and are upweighted by k; non-founders are untouched.
    Reports the weighted base rates by gender and father's ownership, the gaps, and the weighted out-of-fold AUC."""
    d, y, _ = primary(aud, raw); p = load_oof("lr", d, y); rows = []
    W = (d.Gender == "F").values; O = (d.Father_Occupation_At_Enrollment == OWNER).values; F = y == 1
    scen = {"none (observed)": np.zeros(len(d), bool), "women founders under-respond": W & F, "founders with a non-owner father under-respond": (~O) & F,
            "both (women and non-owner-father founders)": (W | ~O) & F}
    for name, cell in scen.items():
        for k in ((1.0,) if name.startswith("none") else (1.5, 2.0, 3.0)):
            w = np.ones(len(d)); w[cell] = k
            rate = lambda m: float(np.average(y[m], weights=w[m]))
            rows.append({"scenario": name, "k": k, "rate_women": round(rate(W), 6), "rate_men": round(rate(~W), 6), "gender_gap_pp": round(100 * (rate(~W) - rate(W)), 1),
                         "rate_father_owner": round(rate(O), 6), "rate_father_not_owner": round(rate(~O), 6), "ownership_gap_pp": round(100 * (rate(O) - rate(~O)), 1),
                         "overall_rate": round(float(np.average(y, weights=w)), 6), "roc_auc_weighted": round(roc_auc_score(y, p, sample_weight=w), 6)})
            print(f"{name:48s} k={k:3.1f} gap gender {rows[-1]['gender_gap_pp']:5.1f} pp, ownership {rows[-1]['ownership_gap_pp']:5.1f} pp, AUC {rows[-1]['roc_auc_weighted']:.4f}")
    pd.DataFrame(rows).to_csv(R / "robustness_overresponse_by_group.csv", index=False)


# ----------------------------------------------------------------------------- hp
def part_hp(aud, raw, cat, a, rng):
    """Hyperparameters selected in each outer fold of the nested cross-validation (primary target)."""
    import json, glob
    rows = []
    for f in sorted(glob.glob(str(C.RESULTS / "nested" / "undergrad_h5" / "*_fold[0-9].csv"))):
        r = pd.read_csv(f).iloc[0]; m = Path(f).name.split("_fold")[0]
        if m == "exposure_only":
            continue
        rows.append({"model": m.upper(), "fold": int(Path(f).stem[-1]), "selected": ", ".join(f"{k} = {v}" for k, v in json.loads(r.best_params).items()), "roc_auc": round(float(r.roc_auc), 6)})
    df = pd.DataFrame(rows); df.to_csv(R / "nested_cv_selected_hyperparameters.csv", index=False); print(df.to_string(index=False))


PARTS = {"forward": part_forward, "ops": part_ops, "calib": part_calib, "tiers": part_tiers, "subsets": part_subsets, "window": part_window, "father": part_father, "tripod": part_tripod, "mnar": part_mnar, "rake": part_rake, "skip": part_skip, "overresp": part_overresp, "hp": part_hp}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parts", default=",".join(PARTS)); ap.add_argument("--boot", type=int, default=C.N_BOOT); ap.add_argument("--repeats", type=int, default=C.N_REPEATS)
    a = ap.parse_args(); aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW); cat = C.categorical_for("undergrad")
    for part in a.parts.split(","):
        print(f"\n== {part}"); rng = np.random.default_rng(C.SEED); PARTS[part](aud, raw, cat, a, rng)


if __name__ == "__main__":
    main()
