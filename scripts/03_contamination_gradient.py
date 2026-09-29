"""RQ3: add progressively more contaminated raw-export columns to the
audited predictors and measure the AUC inflation.

Uses the same outcome and population as RQ1 (script 04) by default:
undergraduates, founded within 10 years of graduating.

Model settings are held FIXED across tiers (the configurations nested CV
selected for the clean model in script 04), so differences between tiers
reflect the information added, not re-tuning.

Tier T1d (free text, Q50) is scored with a fold-internal TF-IDF model whose
training-row scores come from an inner cross-fit (see entrep.text). It is run
twice: with the full text, and with outcome vocabulary removed.
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from entrep import config as C
from entrep.data import align_raw_to_audited, clean_series, load_audited, load_raw
from entrep.evaluation import evaluate, summarise
from entrep.outcomes import build_outcome
from entrep.preprocessing import build_preprocessor
from entrep.text import normalise, strip_outcome_words, text_scores
from entrep.tiers import TEXT_TIERS, define_tiers

warnings.filterwarnings("ignore")


def models():
    return {
        "LR": (LogisticRegression(random_state=C.SEED, **C.TUNED_LR), True),
        "HGB": (HistGradientBoostingClassifier(random_state=C.SEED, **C.TUNED_HGB), False),
    }


def run_text_tier(X, y, text, est, scale, num, cat, n_repeats):
    """Repeated CV where a text score is added as one numeric feature."""
    rows = []
    for rep in range(n_repeats):
        cv = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED + rep)
        for fold, (tr, te) in enumerate(cv.split(X, y)):
            s_tr, s_te = text_scores(text[tr], y.iloc[tr], text[te], seed=C.SEED + rep)
            Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
            Xtr["txt_score"], Xte["txt_score"] = s_tr, s_te
            pipe = Pipeline([("prep", build_preprocessor(num + ["txt_score"], cat, scale)),
                             ("clf", clone(est))]).fit(Xtr, y.iloc[tr])
            p = pipe.predict_proba(Xte)[:, 1]
            yt = y.iloc[te]
            rows.append({"rep": rep, "fold": fold, "roc_auc": roc_auc_score(yt, p),
                         "pr_auc": average_precision_score(yt, p), "brier": brier_score_loss(yt, p),
                         "precision_pos": np.nan, "recall_pos": np.nan, "f1_pos": np.nan, "accuracy": np.nan})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", default="undergrad", choices=["undergrad", "all"])
    ap.add_argument("--horizon", type=int, default=10, help="0 = ever founded")
    ap.add_argument("--repeats", type=int, default=C.N_REPEATS)
    ap.add_argument("--skip-text", action="store_true", help="structured tiers only")
    ap.add_argument("--only-text", action="store_true", help="text tier only; rows are merged into the existing CSV")
    ap.add_argument("--text-variant", choices=["full", "stripped", "both"], default="both")
    ap.add_argument("--text-model", choices=["LR", "HGB", "both"], default="both")
    a = ap.parse_args()

    aud = load_audited(C.DATA_AUDITED)
    raw, _ = load_raw(C.DATA_RAW)
    mask, y = build_outcome(aud, raw, a.population, a.horizon or None)
    raw = align_raw_to_audited(raw, aud).loc[mask].reset_index(drop=True)
    aud = aud.loc[mask].reset_index(drop=True)
    y = pd.Series(y)
    base_cat = C.categorical_for(a.population)
    print(f"population={a.population} horizon={a.horizon or 'ever'} n={len(y):,} base rate {y.mean():.3f}")

    out = []
    for tier, (extra, desc) in define_tiers(raw.columns).items():
        X = aud[C.NUMERIC + base_cat].copy()
        if tier in TEXT_TIERS:
            if a.skip_text:
                continue
            text_full = clean_series(raw[TEXT_TIERS[tier]]).fillna("").map(normalise).values
            variants = {}
            if a.text_variant in ("full", "both"):
                variants[tier] = text_full
            if a.text_variant in ("stripped", "both"):
                variants[tier + "_stripped"] = np.array([strip_outcome_words(t) for t in text_full], dtype=object)
            for name, text in variants.items():
                for m, (est, sc) in models().items():
                    if a.text_model != "both" and m != a.text_model:
                        continue
                    r = summarise(run_text_tier(X, y, text, est, sc, C.NUMERIC, base_cat, a.repeats), f"{name}|{m}")
                    out.append({"tier": name, "description": desc + (" (outcome words removed)" if "stripped" in name else ""),
                                "model": m, "n_extra": 1, "roc_auc": round(r["roc_auc_mean"], 4),
                                "roc_auc_sd": round(r["roc_auc_sd"], 4), "pr_auc": round(r["pr_auc_mean"], 4),
                                "brier": round(r["brier_mean"], 4)})
                    print(f"{name:26s} {m:4s} AUC {out[-1]['roc_auc']:.4f} ± {out[-1]['roc_auc_sd']:.4f}")
            continue
        if a.only_text:
            continue
        for c in extra:
            X[c] = clean_series(raw[c]).values
        num = C.NUMERIC + [c for c in extra
                           if pd.to_numeric(X[c], errors="coerce").notna().sum()
                           > 0.9 * X[c].notna().sum() and X[c].nunique() > 10]
        cat = base_cat + [c for c in extra if c not in num]
        for c in num:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        for m, (est, sc) in models().items():
            r = summarise(evaluate(est, build_preprocessor(num, cat, sc), X, y, n_repeats=a.repeats), f"{tier}|{m}")
            out.append({"tier": tier, "description": desc, "model": m, "n_extra": len(extra),
                        "roc_auc": round(r["roc_auc_mean"], 4), "roc_auc_sd": round(r["roc_auc_sd"], 4),
                        "pr_auc": round(r["pr_auc_mean"], 4), "brier": round(r["brier_mean"], 4)})
            print(f"{tier:26s} {m:4s} AUC {out[-1]['roc_auc']:.4f} ± {out[-1]['roc_auc_sd']:.4f}")

    C.RESULTS.mkdir(exist_ok=True)
    tag = f"{a.population}_h{a.horizon or 'ever'}"
    path = C.RESULTS / f"contamination_gradient_{tag}.csv"
    new = pd.DataFrame(out)
    if path.exists():
        old = pd.read_csv(path)
        keys = set(zip(new.tier, new.model))
        old = old[[k not in keys for k in zip(old.tier, old.model)]]
        new = pd.concat([old, new], ignore_index=True)
    order = list(define_tiers([]).keys())
    order = [t for t in order] + [t + "_stripped" for t in TEXT_TIERS]
    new["_o"] = new.tier.map({t: i for i, t in enumerate(order)})
    new.sort_values(["_o", "model"]).drop(columns="_o").to_csv(path, index=False)


if __name__ == "__main__":
    main()
