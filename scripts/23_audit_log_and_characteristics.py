"""Two reporting files requested at review.

results/leakage_audit_log.csv      the Column_Audit sheet of the audited workbook (code, question text, class, reason) --
                                   no respondent data; the per-column ruling of the temporal-leakage audit (Section 3.3).
results/participant_characteristics.csv
                                   distribution of the 15 pre-graduation predictors in the primary sample and the
                                   five-year founding rate per level (TRIPOD item 13b).
results/numeric_scalers.csv        mean and SD of the numeric predictors in the primary sample, the standardization used
                                   by the logistic coefficients in the supplement (TRIPOD item 15a).
"""
import numpy as np
import pandas as pd

from entrep import config as C
from entrep.data import load_audited, load_raw
from entrep.outcomes import build_outcome


def main():
    x = pd.ExcelFile(C.DATA_AUDITED)
    ca = x.parse("Column_Audit")
    assert set(ca.columns) >= {"code", "question_text", "class", "reason"} and len(ca) == 226
    # clarifying clauses appended to the audit reasons where the class or the article needs them stated explicitly
    NOTES = {
        "Q1": "; excluded as ambiguous because the item does not say when the reported status applies (the registry gender is used)",
        "Q1.1_1": "; used as age at graduation = age at survey - (2023 - graduation year), Section 3.3",
        "Q46#1_1": "; ambiguous: the contact began during studies but its status is judged in 2023; used only in contamination tier T1c",
        "Q46#1_2": "; ambiguous: the contact began during studies but its status is judged in 2023; used only in contamination tier T1c",
        "Q46#1_3": "; ambiguous: the contact began during studies but its status is judged in 2023; used only in contamination tier T1c",
        "Q46#1_4": "; ambiguous: the contact began during studies but its status is judged in 2023; used only in contamination tier T1c",
    }
    ca["reason"] = [str(r) + NOTES.get(str(c), "") for c, r in zip(ca["code"], ca["reason"])]
    ca[["idx", "code", "question_text", "class", "reason"]].to_csv(C.RESULTS / "leakage_audit_log.csv", index=False)
    print("audit log:", ca["class"].value_counts().to_dict())

    aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW); cat = C.categorical_for("undergrad")
    m, y = build_outcome(aud, raw, "undergrad", C.PRIMARY_HORIZON)
    X = aud.loc[m, C.NUMERIC + cat].reset_index(drop=True); y = pd.Series(np.asarray(y), name="y")
    rows = []
    for v in cat:
        s = X[v].astype("object")
        counts = s.value_counts(dropna=False)
        for level, n in counts.items():
            if pd.isna(level):
                continue
            if n < 30:  # levels grouped in the model
                continue
            sel = s == level
            rows.append({"predictor": v, "level": str(level), "n": int(n), "share": round(n / len(X), 6), "founding_rate_5y": round(float(y[sel].mean()), 6)})
        small = counts[[k for k in counts.index if not pd.isna(k) and counts[k] < 30]].sum()
        if small:
            sel = s.isin([k for k in counts.index if not pd.isna(k) and counts[k] < 30])
            rows.append({"predictor": v, "level": f"other levels (each < 30; {int((counts < 30)[[k for k in counts.index if not pd.isna(k)]].sum())} level" + ("s" if int((counts < 30)[[k for k in counts.index if not pd.isna(k)]].sum()) != 1 else "") + ")", "n": int(small), "share": round(small / len(X), 6), "founding_rate_5y": round(float(y[sel].mean()), 6)})
        miss = int(s.isna().sum())
        if miss:
            rows.append({"predictor": v, "level": "missing", "n": miss, "share": round(miss / len(X), 6), "founding_rate_5y": round(float(y[s.isna()].mean()), 6)})
    for v in C.NUMERIC:
        s = pd.to_numeric(X[v], errors="coerce")
        rows.append({"predictor": v, "level": f"mean {s.mean():.2f}, SD {s.std():.2f}, median {s.median():.0f}", "n": int(s.notna().sum()), "share": round(s.notna().mean(), 6), "founding_rate_5y": np.nan})
        if s.isna().sum():
            rows.append({"predictor": v, "level": "missing", "n": int(s.isna().sum()), "share": round(s.isna().mean(), 6), "founding_rate_5y": round(float(y[s.isna()].mean()), 6)})
    pc = pd.DataFrame(rows); pc.to_csv(C.RESULTS / "participant_characteristics.csv", index=False)
    print("characteristics rows:", len(pc))
    imp = lambda v: pd.to_numeric(X[v], errors="coerce").fillna(pd.to_numeric(X[v], errors="coerce").median())  # as the pipeline: median imputation, then StandardScaler
    sc = pd.DataFrame([{"variable": v, "mean": round(float(imp(v).mean()), 6), "sd": round(float(imp(v).std(ddof=0)), 6),
                        "note": "primary sample; median-imputed before scaling in the pipeline (StandardScaler, population SD)"} for v in C.NUMERIC])
    sc.to_csv(C.RESULTS / "numeric_scalers.csv", index=False); print(sc.to_string(index=False))
    pm = pd.read_csv(C.RESULTS / "predictor_missingness.csv")
    ncol = int(pm.loc[pm.predictor == "total", "n_model_columns"].iloc[0])
    ss = pd.DataFrame([{"item": "events (founded within 5 years), primary sample", "value": int(y.sum())},
                       {"item": "model columns", "value": ncol},
                       {"item": "events per model column", "value": round(float(y.sum()) / ncol, 6)},
                       {"item": "Q23 = yes, all respondents (share)", "value": round(float(aud["is_entrepreneur"].mean()), 6)},
                       {"item": "Q23 = yes, all respondents (count)", "value": int(aud["is_entrepreneur"].sum())}])
    ss.to_csv(C.RESULTS / "sample_size.csv", index=False); print(ss.to_string(index=False))


if __name__ == "__main__":
    main()
