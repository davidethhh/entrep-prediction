"""Time-to-event models of first founding after graduation (manuscript
robustness viii; Table tte and the hazard figure).

Population: all undergraduate cohorts with a known graduation year, followed
from graduation to the survey year (right-censored). Founders with no reported
founding year are censored at graduation (contribute no person-periods).
Founders whose first company predates graduation are excluded (main) or
treated as events at t = 0 (sensitivity: counted as an event in the first
person-period).

Models (both out-of-fold, 5-fold on persons, SEED):
  discrete-time hazard: person-period logistic regression with year-since-
      graduation dummies (1..15, 15+ pooled) and 5-year cohort strata dummies,
      C = 0.1 (not tuned), on the 15 audited predictors.
  Cox PH (lifelines), 5-year cohort strata, l2 penalizer 0.05, on the one-hot
      predictors.
Evaluation: AUC of the predicted 5-year cumulative probability on cohorts with
>= 5 years of follow-up (against founding within 5 years), and Harrell's C.

Outputs (results/): robustness_tte.csv, hazard_by_year.csv, hazard_by_year_gender.csv
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from entrep import config as C
from entrep.data import align_raw_to_audited, load_audited, load_raw
from entrep.outcomes import first_founding_year
from entrep.preprocessing import build_preprocessor

warnings.filterwarnings("ignore")
MAXP = 15


def person_table(aud, raw, pregrad):
    """Return DataFrame of persons with time (years to event/censoring, >= 1) and event flag."""
    raw_a = align_raw_to_audited(raw, aud); first = first_founding_year(raw_a)
    gy = pd.to_numeric(aud["Graduation_Year"], errors="coerce"); founder = aud["is_entrepreneur"].values == 1
    base = (aud["Degree_Level"] == "Profesional").values & gy.notna().values & (gy < C.SURVEY_YEAR).values
    lag = (first - gy)
    no_year = founder & lag.isna().values
    pre = founder & (lag < 0).values
    at0 = founder & (lag == 0).values
    keep = base & ~no_year
    if pregrad == "exclude":
        keep &= ~pre
    d = aud.loc[keep].reset_index(drop=True).copy()
    L = lag[keep].reset_index(drop=True); fu = (C.SURVEY_YEAR - gy[keep]).reset_index(drop=True)
    ev = founder[keep]
    # event time: lag years after graduation; founding in the graduation year (lag 0) or before (t0 mode) -> event in period 1
    t_ev = np.where(ev, np.clip(L.fillna(0).values, 1, None), np.inf)
    time = np.minimum(t_ev, fu.values).astype(int)
    event = (ev & (t_ev <= fu.values)).astype(int)
    d["time"] = np.clip(time, 1, None); d["event"] = event; d["followup"] = fu.values
    d["cohort5"] = (d["Graduation_Year"] // 5 * 5).astype(int).astype(str)
    print(f"pregrad={pregrad}: persons {len(d):,} events {int(event.sum()):,} (pre-grad founders {int(pre[keep].sum()):,}, at graduation {int(at0[keep].sum()):,})")
    return d


def expand(d):
    rows = np.repeat(np.arange(len(d)), d["time"].values)
    period = np.concatenate([np.arange(1, t + 1) for t in d["time"].values])
    pp = d.iloc[rows].reset_index(drop=True)
    pp["period"] = np.minimum(period, MAXP).astype(str)
    pp["y"] = ((period == d["time"].values[rows]) & (d["event"].values[rows] == 1)).astype(int)
    return pp


def discrete_time(d, cat, seed):
    pp_cat = cat + ["period", "cohort5"]
    out_c5 = np.zeros(len(d)); risk = np.zeros(len(d)); hazard_rows = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(d, d["event"]):
        ptr = expand(d.iloc[tr]); pipe = Pipeline([("p", build_preprocessor(C.NUMERIC, pp_cat, True)),
                                                   ("m", LogisticRegression(C=0.1, max_iter=5000, random_state=seed))])
        pipe.fit(ptr[C.NUMERIC + pp_cat], ptr["y"])
        dte = d.iloc[te].reset_index(drop=True)
        # predicted hazard for periods 1..5 for every test person (regardless of follow-up), -> 5-year cumulative probability
        surv = np.ones(len(dte))
        for k in range(1, 6):
            q = dte.copy(); q["period"] = str(k)
            h = pipe.predict_proba(q[C.NUMERIC + pp_cat])[:, 1]; surv *= (1 - h)
        out_c5[te] = 1 - surv
        risk[te] = 1 - surv
    return out_c5, risk


def cox(d, cat, seed):
    pre = build_preprocessor(C.NUMERIC, cat, True); risk = np.zeros(len(d)); c5 = np.zeros(len(d))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(d, d["event"]):
        dtr, dte = d.iloc[tr], d.iloc[te]
        Xtr = pd.DataFrame(pre.fit_transform(dtr[C.NUMERIC + cat])); Xte = pd.DataFrame(pre.transform(dte[C.NUMERIC + cat]))
        Xtr.columns = [f"x{i}" for i in range(Xtr.shape[1])]; Xte.columns = Xtr.columns
        Xtr = Xtr.loc[:, Xtr.std() > 0]; Xte = Xte[Xtr.columns]
        Xtr["time"] = dtr["time"].values; Xtr["event"] = dtr["event"].values; Xtr["cohort5"] = dtr["cohort5"].values
        cph = CoxPHFitter(penalizer=0.05, l1_ratio=0.0).fit(Xtr, "time", "event", strata=["cohort5"])
        Xte["cohort5"] = dte["cohort5"].values
        risk[te] = cph.predict_partial_hazard(Xte).values
        # with strata, lifelines returns the survival columns grouped by stratum, not in input order:
        # align explicitly on the row index before assigning
        sf = cph.predict_survival_function(Xte, times=[5])
        c5[te] = 1 - sf.loc[5].reindex(Xte.index).values
    return c5, risk


def evaluate_models(d, cat, label):
    rows = []; y5 = ((d["event"] == 1) & (d["time"] <= 5)).astype(int).values; at_risk5 = (d["followup"] >= 5).values
    rng = np.random.default_rng(C.SEED); idx = [rng.integers(0, int(at_risk5.sum()), int(at_risk5.sum())) for _ in range(C.N_BOOT)]
    for name, fn in (("discrete-time hazard (cohort strata)", discrete_time), ("Cox PH (cohort strata)", cox)):
        c5, risk = fn(d, cat, C.SEED)
        yy, pp = y5[at_risk5], c5[at_risk5]; auc = roc_auc_score(yy, pp); bs = np.array([roc_auc_score(yy[i], pp[i]) for i in idx])
        cidx = concordance_index(d["time"].values, -risk, d["event"].values)
        rows.append({"pregrad_founders": label, "model": name, "n": len(d), "events": int(d["event"].sum()), "n_at_risk_5y": int(at_risk5.sum()),
                     "auc_5y_oof": round(auc, 4), "ci_lo": round(np.percentile(bs, 2.5), 4), "ci_hi": round(np.percentile(bs, 97.5), 4),
                     "harrell_c_oof": round(cidx, 4)})
        print(f"  {name:40s} 5-yr AUC {auc:.4f} [{rows[-1]['ci_lo']:.4f}, {rows[-1]['ci_hi']:.4f}]  C {cidx:.4f}")
    return rows


def empirical_hazard(d, by=None):
    pp = expand(d); pp["period_int"] = np.minimum(np.concatenate([np.arange(1, t + 1) for t in d["time"].values]), 25)
    g = ["period_int"] + ([by] if by else [])
    h = pp.groupby(g).agg(at_risk=("y", "size"), events=("y", "sum")).reset_index(); h["hazard"] = h.events / h.at_risk
    return h


def main():
    ap = argparse.ArgumentParser(); a = ap.parse_args()
    aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW); cat = C.categorical_for("undergrad")
    rows = []; hz = []
    for mode, label in (("exclude", "excluded"), ("t0", "event at t = 0")):
        d = person_table(aud, raw, mode)
        rows += evaluate_models(d, cat, label)
        h = empirical_hazard(d); h["pregrad_founders"] = label; hz.append(h)
        if mode == "exclude":
            empirical_hazard(d, by="Gender").to_csv(C.RESULTS / "hazard_by_year_gender.csv", index=False)
    pd.DataFrame(rows).to_csv(C.RESULTS / "robustness_tte.csv", index=False)
    pd.concat(hz).to_csv(C.RESULTS / "hazard_by_year.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
