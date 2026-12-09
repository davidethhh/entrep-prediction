"""RQ1 post-processing of the nested-CV out-of-fold predictions (script 04).

For a tag (default: the primary outcome):
  rq1_table_<tag>.csv        fold mean +- SD, pooled AUC [95% CI], paired delta vs LR [95% CI],
                             PR-AUC, Brier, Brier skill score, top-10% precision and lift
  calibration_<tag>.csv      mean predicted, observed, calibration slope and intercept (LR, HGB)
  subgroup_auc_<tag>.csv     LR AUC within gender, school, campus and graduation decade
                             (levels with n >= 300) with percentile-bootstrap CIs, plus mean
                             predicted vs observed rate per level
Percentile bootstrap over respondents, B = N_BOOT, same resamples for every model (paired).
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from entrep import config as C
from entrep.data import load_audited, load_raw
from entrep.outcomes import build_outcome

warnings.filterwarnings("ignore")
NAMES = {"exposure_only": "Graduation year only (baseline)", "lr": "Logistic regression", "rf": "Random forest",
         "hgb": "Gradient boosting", "mlp": "MLP", "svm": "SVM (RBF)"}
ORDER = ["exposure_only", "lr", "rf", "hgb", "mlp", "svm"]


def calib(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    r = sm.Logit(y, sm.add_constant(lp)).fit(disp=0)
    return r.params[1], r.params[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default=f"undergrad_h{C.PRIMARY_HORIZON}")
    ap.add_argument("--boot", type=int, default=C.N_BOOT); a = ap.parse_args()
    d = C.RESULTS / "nested" / a.tag
    oof = {m: pd.read_csv(d / f"{m}_oof.csv").sort_values("row") for m in ORDER if (d / f"{m}_oof.csv").exists()}
    folds = {m: pd.read_csv(d / f"{m}_fold0.csv") for m in oof}
    folds = {m: pd.concat(pd.read_csv(f) for f in sorted(d.glob(f"{m}_fold[0-9].csv"))) for m in oof}
    y = oof["lr"].y.values; n = len(y); rng = np.random.default_rng(C.SEED); idx = [rng.integers(0, n, n) for _ in range(a.boot)]
    boots = {m: np.array([roc_auc_score(y[i], o.p.values[i]) for i in idx]) for m, o in oof.items()}
    rows = []
    for m, o in oof.items():
        p = o.p.values; f = folds[m]; top = p >= np.quantile(p, 0.9)
        r = {"model": NAMES[m], "key": m, "n": n, "base_rate": round(y.mean(), 6),
             "roc_auc_mean": round(f.roc_auc.mean(), 6), "roc_auc_sd": round(f.roc_auc.std(ddof=1), 6),
             "roc_auc_pooled": round(roc_auc_score(y, p), 6), "ci_lo": round(np.percentile(boots[m], 2.5), 6), "ci_hi": round(np.percentile(boots[m], 97.5), 6),
             "pr_auc": round(f.pr_auc.mean(), 6), "pr_auc_sd": round(f.pr_auc.std(ddof=1), 6), "brier": round(f.brier.mean(), 6), "brier_sd": round(f.brier.std(ddof=1), 6),
             "brier_base": round(brier_score_loss(y, np.full(n, y.mean())), 6),
             "brier_skill": round(1 - brier_score_loss(y, p) / brier_score_loss(y, np.full(n, y.mean())), 6),
             "top10_precision": round(f.top10_precision.mean(), 6), "top10_lift": round(f.top10_lift.mean(), 3), "top10_lift_sd": round(f.top10_lift.std(ddof=1), 3)}
        if m != "lr":
            dd = boots[m] - boots["lr"]
            r.update({"delta_vs_lr": round(roc_auc_score(y, p) - roc_auc_score(y, oof["lr"].p.values), 6),
                      "delta_lo": round(np.percentile(dd, 2.5), 6), "delta_hi": round(np.percentile(dd, 97.5), 6)})
        rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(C.RESULTS / f"rq1_table_{a.tag}.csv", index=False); print(t.to_string(index=False))
    # calibration
    cal = []
    for m in ("lr", "hgb"):
        if m not in oof: continue
        p = oof[m].p.values; s_, i_ = calib(y, p)
        cal.append({"model": NAMES[m], "mean_predicted": round(p.mean(), 6), "observed": round(y.mean(), 6), "slope": round(s_, 3), "intercept": round(i_, 3), "brier": round(brier_score_loss(y, p), 6)})
    pd.DataFrame(cal).to_csv(C.RESULTS / f"calibration_{a.tag}.csv", index=False); print(pd.DataFrame(cal).to_string(index=False))
    # subgroups (LR)
    aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW)
    pop, H = a.tag.split("_h")[0], a.tag.split("_h")[1].replace("strict", "")
    mask, yy = build_outcome(aud, raw, pop, None if H == "ever" else int(H), strict_after_graduation=a.tag.endswith("strict"))
    sub = aud.loc[mask].reset_index(drop=True); assert (sub.index.values == oof["lr"].row.values).all() and (yy == y).all()
    sub["decade"] = (sub["Graduation_Year"] // 10 * 10).astype("Int64").astype(str).str.replace("<NA>", "unknown") + "s"
    p = oof["lr"].p.values; rows = []
    overall = {"group": "All", "level": "", "n": n, "base_rate": round(y.mean(), 6), "mean_predicted": round(p.mean(), 6),
               "roc_auc": round(roc_auc_score(y, p), 6), "ci_lo": round(np.percentile(boots["lr"], 2.5), 6), "ci_hi": round(np.percentile(boots["lr"], 97.5), 6)}
    rows.append(overall)
    for g in ("Gender", "School", "Campus", "decade"):
        for lvl, cnt in sub[g].value_counts().items():
            if cnt < 300 or lvl in ("unknowns", "MISSING"): continue
            sel = (sub[g] == lvl).values; ys, ps = y[sel], p[sel]
            if len(np.unique(ys)) < 2: continue
            k = int(sel.sum()); r2 = np.random.default_rng(C.SEED); bs = np.array([roc_auc_score(ys[i], ps[i]) for i in (r2.integers(0, k, k) for _ in range(a.boot))])
            rows.append({"group": g, "level": str(lvl), "n": k, "base_rate": round(ys.mean(), 6), "mean_predicted": round(ps.mean(), 6),
                         "roc_auc": round(roc_auc_score(ys, ps), 6), "ci_lo": round(np.percentile(bs, 2.5), 6), "ci_hi": round(np.percentile(bs, 97.5), 6)})
    sg = pd.DataFrame(rows); sg.to_csv(C.RESULTS / f"subgroup_auc_{a.tag}.csv", index=False); print(sg.to_string(index=False))


if __name__ == "__main__":
    main()
