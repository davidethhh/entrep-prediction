"""Single-feature cross-validated AUC for every column of the raw export,
joined to its audit class. Evidence that nothing outside PRE is admissible,
and that post-graduation items carry signal because they encode the outcome.

Columns are addressed by POSITION throughout: the export contains duplicate
column names (two 'Campus' columns), so name-based access is ambiguous.
Position i matches `idx` in the Column_Audit sheet."""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from entrep.config import DATA_AUDITED, DATA_RAW, RESULTS, SEED, TARGET
from entrep.data import align_raw_to_audited, clean_series, load_audit_table, load_audited, load_raw

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DATA_RAW)
    ap.add_argument("--audited", default=DATA_AUDITED)
    a = ap.parse_args()

    aud = load_audited(a.audited)
    raw, codebook = load_raw(a.raw)
    raw = align_raw_to_audited(raw, aud)
    y = aud[TARGET].values
    audit_class = load_audit_table(a.audited).set_index("idx")["class"]

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for i in range(raw.shape[1]):
        code = raw.columns[i]
        s = clean_series(raw.iloc[:, i])
        cov, nu = s.notna().mean(), s.nunique()
        row = {"idx": i, "code": code, "class": audit_class.get(i, "?"),
               "coverage": round(float(cov), 3), "nunique": int(nu)}
        if cov == 0 or nu < 2 or nu > 400:
            rows.append(row | {"auc": np.nan})
            continue
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().sum() > 0.9 * s.notna().sum() and nu > 10:
            X = num.to_frame("v")
            pre = ColumnTransformer([("n", SimpleImputer(strategy="median", add_indicator=True), ["v"])])
        else:
            X = s.fillna("MISSING").to_frame("v")
            pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                         min_frequency=30), ["v"])])
        pipe = Pipeline([("p", pre), ("m", LogisticRegression(max_iter=1000))])
        aucs = []
        for tr, te in cv.split(X, y):
            pipe.fit(X.iloc[tr], y[tr])
            aucs.append(roc_auc_score(y[te], pipe.predict_proba(X.iloc[te])[:, 1]))
        rows.append(row | {"auc": round(float(np.mean(aucs)), 4)})

    out = pd.DataFrame(rows)
    out["question_text"] = codebook["question_text"].values
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "column_probe.csv", index=False)
    print(out.groupby("class")["auc"].agg(["count", "mean", "max"]).round(3))


if __name__ == "__main__":
    main()
