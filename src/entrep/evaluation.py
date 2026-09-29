"""Repeated stratified CV with fold-internal fitting."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .config import N_FOLDS, N_REPEATS, SEED

METRICS = ["roc_auc", "pr_auc", "brier", "precision_pos", "recall_pos", "f1_pos", "accuracy"]


def evaluate(estimator, preprocessor, X, y, n_folds=N_FOLDS, n_repeats=N_REPEATS):
    rows = []
    for rep in range(n_repeats):
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED + rep)
        for fold, (tr, te) in enumerate(cv.split(X, y)):
            pipe = Pipeline([("prep", clone(preprocessor)), ("clf", clone(estimator))])
            pipe.fit(X.iloc[tr], y.iloc[tr])
            proba = pipe.predict_proba(X.iloc[te])[:, 1]
            pred = (proba >= 0.5).astype(int)
            yte = y.iloc[te]
            rows.append({
                "rep": rep, "fold": fold,
                "roc_auc": roc_auc_score(yte, proba),
                "pr_auc": average_precision_score(yte, proba),
                "brier": brier_score_loss(yte, proba),
                "precision_pos": precision_score(yte, pred, zero_division=0),
                "recall_pos": recall_score(yte, pred, zero_division=0),
                "f1_pos": f1_score(yte, pred, zero_division=0),
                "accuracy": (pred == yte).mean(),
            })
    return pd.DataFrame(rows)


def oof_predictions(estimator, preprocessor, X, y, n_folds=N_FOLDS, seed=SEED):
    """Out-of-fold predicted probabilities; each row scored once as test data."""
    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(X, y):
        pipe = Pipeline([("prep", clone(preprocessor)), ("clf", clone(estimator))])
        pipe.fit(X.iloc[tr], y.iloc[tr])
        out[te] = pipe.predict_proba(X.iloc[te])[:, 1]
    return out


def summarise(folds: pd.DataFrame, name: str) -> dict:
    out = {"model": name}
    for m in METRICS:
        out[f"{m}_mean"] = folds[m].mean()
        out[f"{m}_sd"] = folds[m].std(ddof=1)
    return out
