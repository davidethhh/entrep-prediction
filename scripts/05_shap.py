"""RQ2: which pre-graduation predictors drive the prediction, and in which
direction. SHAP values for the tuned logistic regression and gradient
boosting models on the primary outcome.

Design: 5-fold cross-fitting. Each fold's model is fitted on the training
rows and SHAP values are computed for the TEST rows only, so every person's
attribution comes from a model that never saw them. One-hot columns are then
summed back to their source variable, so importance is reported per original
variable (e.g. 'Program'), not per dummy.

Outputs (results/shap/):
  variable_importance_<model>.csv   mean |SHAP| per original variable
  category_effects_<model>.csv      mean SHAP per category level (direction)
  numeric_effects_<model>.csv       mean SHAP by quintile of each numeric predictor
  shap_values_<model>.npz           full per-row SHAP matrix (for script 08)
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from entrep import config as C
from entrep.data import load_audited, load_raw
from entrep.outcomes import build_outcome
from entrep.preprocessing import build_preprocessor

warnings.filterwarnings("ignore")


def source_variable(name: str, numeric, categorical) -> tuple[str, str | None]:
    """Map a transformed column name back to (variable, level)."""
    if name.startswith("num__"):
        n = name[5:]
        if n.startswith("missingindicator_"):
            return n.replace("missingindicator_", ""), None   # indicator folded into its source variable
        return n, None
    n = name[5:]  # 'cat__'
    for v in sorted(categorical, key=len, reverse=True):
        if n.startswith(v + "_"):
            return v, n[len(v) + 1:]
    return n, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lr", "hgb"], default="lr")
    ap.add_argument("--population", default="undergrad", choices=["undergrad", "all"])
    ap.add_argument("--horizon", type=int, default=C.PRIMARY_HORIZON)
    a = ap.parse_args()

    aud = load_audited(C.DATA_AUDITED)
    raw, _ = load_raw(C.DATA_RAW)
    mask, y = build_outcome(aud, raw, a.population, a.horizon or None)
    cat = C.categorical_for(a.population)
    X = aud.loc[mask, C.NUMERIC + cat].reset_index(drop=True)
    y = pd.Series(y)
    print(f"{a.model} | n={len(y):,} | base rate {y.mean():.3f}")

    if a.model == "lr":
        make = lambda: Pipeline([("p", build_preprocessor(C.NUMERIC, cat, True)),
                                 ("m", LogisticRegression(random_state=C.SEED, **C.TUNED_LR))])
    else:
        make = lambda: Pipeline([("p", build_preprocessor(C.NUMERIC, cat, False)),
                                 ("m", HistGradientBoostingClassifier(random_state=C.SEED, **C.TUNED_HGB))])

    shap_rows, xt_rows, names = [], [], None
    order = np.zeros(len(y), dtype=int)
    pos = 0
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(X, y)):
        pipe = make().fit(X.iloc[tr], y.iloc[tr])
        Xt_tr = pipe[:-1].transform(X.iloc[tr])
        Xt_te = pipe[:-1].transform(X.iloc[te])
        fold_names = list(pipe[:-1].get_feature_names_out())
        if names is None:
            names = fold_names
        # Fold vocabularies can differ (rare-category grouping); align to fold 0's columns.
        te_df = pd.DataFrame(Xt_te, columns=fold_names).reindex(columns=names, fill_value=0.0)
        if a.model == "lr":
            expl = shap.LinearExplainer(pipe[-1], Xt_tr, feature_perturbation="interventional")
            sv = expl.shap_values(Xt_te)
        else:
            expl = shap.TreeExplainer(pipe[-1])
            sv = expl.shap_values(Xt_te)
            if isinstance(sv, list):
                sv = sv[1]
        sv_df = pd.DataFrame(sv, columns=fold_names).reindex(columns=names, fill_value=0.0)
        shap_rows.append(sv_df); xt_rows.append(te_df)
        order[pos:pos + len(te)] = te; pos += len(te)
        print(f"  fold {k}: {len(te):,} rows explained")

    S = pd.concat(shap_rows, ignore_index=True)
    T = pd.concat(xt_rows, ignore_index=True)
    outdir = C.RESULTS / "shap"; outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / f"shap_values_{a.model}.npz", shap=S.values, x=T.values,
                        names=np.array(names, dtype=object), row=order)

    # --- per-variable importance: sum SHAP over a variable's dummies, then mean |.| ---
    src = {n: source_variable(n, C.NUMERIC, cat) for n in names}
    per_var = {}
    for n in names:
        per_var.setdefault(src[n][0], []).append(n)
    imp = pd.DataFrame({
        "variable": list(per_var),
        "mean_abs_shap": [S[cols].sum(axis=1).abs().mean() for cols in per_var.values()],
        "n_columns": [len(cols) for cols in per_var.values()],
    }).sort_values("mean_abs_shap", ascending=False)
    imp["share"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    imp.to_csv(outdir / f"variable_importance_{a.model}_raw.csv", index=False)

    # Manuscript v2 uses age at graduation, which is not a near-duplicate of Graduation_Year,
    # so the two cohort variables are reported separately (no cohort block).
    imp.to_csv(outdir / f"variable_importance_{a.model}.csv", index=False)

    # --- grouped permutation importance (LR only): drop in out-of-fold AUC when all columns of a predictor are permuted ---
    if a.model == "lr":
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(C.SEED); perm = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(X, y):
            pipe = make().fit(X.iloc[tr], y.iloc[tr]); Xte = X.iloc[te].reset_index(drop=True)
            base = roc_auc_score(y.iloc[te], pipe.predict_proba(Xte)[:, 1]); d_ = {}
            for v in C.NUMERIC + cat:
                drops = []
                for _ in range(10):  # 10 permutations per fold, averaged; SD is still taken over folds
                    Xp = Xte.copy(); Xp[v] = rng.permutation(Xp[v].values)
                    drops.append(base - roc_auc_score(y.iloc[te], pipe.predict_proba(Xp)[:, 1]))
                d_[v] = float(np.mean(drops))
            perm.append(d_)
        perm = pd.DataFrame(perm)
        pd.DataFrame({"variable": perm.columns, "perm_mean": perm.mean().values, "perm_sd": perm.std(ddof=1).values}).sort_values("perm_mean", ascending=False).to_csv(outdir / "permutation_importance_lr.csv", index=False)

    # --- direction for categorical levels: mean SHAP when the level is present ---
    rows = []
    for n in names:
        v, lvl = src[n]
        if lvl is None:
            continue
        present = T[n].values == 1
        if present.sum() < 30:
            continue
        rows.append({"variable": v, "level": lvl, "n": int(present.sum()),
                     "share_of_sample": present.mean(),
                     "outcome_rate": y.values[order][present].mean(),
                     "mean_shap_when_present": S[n].values[present].mean()})
    eff = pd.DataFrame(rows).sort_values(["variable", "mean_shap_when_present"], ascending=[True, False])
    eff.to_csv(outdir / f"category_effects_{a.model}.csv", index=False)

    # --- numeric predictors: mean SHAP by quintile of the raw value ---
    rows = []
    Xo = X.iloc[order].reset_index(drop=True)
    for v in C.NUMERIC:
        col = f"num__{v}"
        if col not in S:
            continue
        q = pd.qcut(Xo[v].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
        for lvl in [1, 2, 3, 4, 5]:
            m = (q == lvl).values
            rows.append({"variable": v, "quintile": lvl, "value_min": Xo.loc[m, v].min(),
                         "value_max": Xo.loc[m, v].max(), "mean_shap": S[col].values[m].mean(),
                         "outcome_rate": y.values[order][m].mean()})
    pd.DataFrame(rows).to_csv(outdir / f"numeric_effects_{a.model}.csv", index=False)

    print("\nTop variables by mean |SHAP|:")
    print(imp.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
