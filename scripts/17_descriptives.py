"""Descriptive statistics quoted in the manuscript text (Results and Discussion),
all on the primary sample unless stated, so every number in the prose has a
row in results/descriptives.csv.
"""
import warnings

import numpy as np
import pandas as pd

from entrep import config as C
from entrep.data import align_raw_to_audited, clean_series, load_audited, load_raw
from entrep.outcomes import build_outcome, first_founding_year

warnings.filterwarnings("ignore")
OWNER = "Partner or owner of a company"; EMPLOYEE = "Employee of a company"


def main():
    aud = load_audited(C.DATA_AUDITED); raw, _ = load_raw(C.DATA_RAW); raw_a = align_raw_to_audited(raw, aud)
    H = C.PRIMARY_HORIZON; rows = []
    add = lambda k, v, n=None: rows.append({"item": k, "value": round(float(v), 4) if isinstance(v, (float, np.floating)) else v, "n": n})
    mask, y = build_outcome(aud, raw, "undergrad", H); d = aud.loc[mask].reset_index(drop=True).assign(y=y)
    first = first_founding_year(raw_a); gy = aud["Graduation_Year"]; lag_all = first - gy
    d["lag"] = lag_all[mask].values
    add("primary sample n", len(d)); add("primary base rate", d.y.mean())
    for g, lv in (("Gender", "F"), ("Gender", "M")): add(f"5y rate, {g}={lv}", d.loc[d[g] == lv, "y"].mean(), int((d[g] == lv).sum()))
    for par in ("Father", "Mother"):
        c = f"{par}_Occupation_At_Enrollment"
        for lv in (OWNER, EMPLOYEE):
            if (d[c] == lv).sum(): add(f"5y rate, {par.lower()} = {lv}", d.loc[d[c] == lv, "y"].mean(), int((d[c] == lv).sum()))
    print(d["Father_Occupation_At_Enrollment"].value_counts().head(6).to_dict())
    for lv, k in d.School.value_counts().items(): add(f"5y rate, school = {lv}", d.loc[d.School == lv, "y"].mean(), int(k))
    sp = pd.to_numeric(d.Scholarship_Pct, errors="coerce")
    for lab, sel in (("scholarship 0%", sp == 0), ("scholarship 1-49%", (sp > 0) & (sp < 50)), ("scholarship >= 50%", sp >= 50)):
        add(f"5y rate, {lab}", d.loc[sel, "y"].mean(), int(sel.sum()))
    age = d.Age_At_Graduation
    q = pd.qcut(age, 5, duplicates="drop")
    for iv, k in q.value_counts().sort_index().items(): add(f"5y rate, age at graduation quintile {iv}", d.loc[q == iv, "y"].mean(), int(k))
    for cap in (30, 26):
        qa = pd.qcut(age.clip(upper=cap), 5, duplicates="drop")
        for iv, k in qa.value_counts().sort_index().items(): add(f"5y rate, age at graduation capped at {cap}, quintile {iv}", d.loc[qa == iv, "y"].mean(), int(k))
    for lo, hi in ((2015, 2018), (2014, 2018), (1995, 2009), (2010, 2014)):
        sel = d.Graduation_Year.between(lo, hi); add(f"5y rate, cohorts {lo}-{hi}", d.loc[sel, "y"].mean(), int(sel.sum()))
    # founding at or before graduation as share of first foundings, by decade (positives in primary sample)
    pos = d[d.y == 1]
    for dec, g in pos.groupby(pos.Graduation_Year // 10 * 10):
        add(f"share of 5y first foundings at or before graduation, {int(dec)}s", (g.lag <= 0).mean(), len(g))
    sel = pos.Graduation_Year.between(2014, 2018); add("share of 5y first foundings at or before graduation, 2014-2018", (pos.loc[sel, "lag"] <= 0).mean(), int(sel.sum()))
    add("positives founded before graduation year", int((pos.lag < 0).sum())); add("positives founded in graduation year", int((pos.lag == 0).sum()))
    # heaping of founding years (all undergraduate founders with a year)
    under = (aud.Degree_Level == "Profesional").values
    fy = first[under].dropna(); add("founding years ending in 0 or 5, share (undergrad founders with a year)", ((fy % 5) == 0).mean(), len(fy))
    age_ev = C.SURVEY_YEAR - fy; sel = age_ev.between(3, 5); add("founding years ending in 0 or 5, events 3-5 years old", ((fy[sel] % 5) == 0).mean(), int(sel.sum()))
    # recalled vs today competencies, within person
    q21 = [c for c in raw_a.columns if c.startswith("Q21_")]; q211 = [c for c in raw_a.columns if c.startswith("Q21.1_")]
    rs = []
    for a_, b_ in zip(q21, q211):
        xa = pd.to_numeric(clean_series(raw_a[a_]), errors="coerce"); xb = pd.to_numeric(clean_series(raw_a[b_]), errors="coerce")
        if xa.notna().sum() > 100 and xb.notna().sum() > 100:
            r = xa.corr(xb); rs.append(r); add(f"corr recalled vs today competency {a_}", r, int((xa.notna() & xb.notna()).sum())); add(f"mean difference today - recalled {a_}", (xb - xa).mean())
    if rs: add("corr recalled vs today competencies, min", min(rs)); add("corr recalled vs today competencies, max", max(rs))
    # ever founded among 1980s respondents; 'before or within 5 years' share of all alumni with >= 5 y follow-up
    u = aud[under]; dec80 = (u.Graduation_Year // 10 * 10) == 1980; add("ever founded, 1980s undergraduate respondents", u.loc[dec80, "is_entrepreneur"].mean(), int(dec80.sum()))
    at5 = under & gy.notna().values & (gy <= C.SURVEY_YEAR - H).values
    add("founded before or within 5 years, share of all undergrad alumni with >= 5y follow-up (no-year founders as 0)", ((aud.is_entrepreneur.values == 1) & (lag_all <= H).values)[at5].mean(), int(at5.sum()))
    add("undergraduate founders without a founding year", int(((aud.is_entrepreneur.values == 1) & first.isna().values & under).sum()))
    add("undergraduate founders without a founding year, cohorts <= 2018", int(((aud.is_entrepreneur.values == 1) & first.isna().values & at5).sum()))
    # model-free mean predicted probabilities by gender / decade from LR OOF (if available)
    f = C.RESULTS / "nested" / f"undergrad_h{H}" / "lr_oof.csv"
    if f.exists():
        o = pd.read_csv(f).sort_values("row"); d["p_lr"] = o.p.values
        for lv in ("F", "M"): add(f"LR mean predicted probability, Gender={lv}", d.loc[d.Gender == lv, "p_lr"].mean())
        d80 = (d.Graduation_Year // 10 * 10) == 1980; add("LR mean predicted probability, 1980s cohort", d.loc[d80, "p_lr"].mean()); add("observed 5y rate, 1980s cohort", d.loc[d80, "y"].mean())
    df = pd.DataFrame(rows); df.to_csv(C.RESULTS / "descriptives.csv", index=False); print(df.to_string(index=False))


if __name__ == "__main__":
    main()
