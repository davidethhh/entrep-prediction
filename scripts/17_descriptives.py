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
    add = lambda k, v, n=None: rows.append({"item": k, "value": round(float(v), 6) if isinstance(v, (float, np.floating)) else v, "n": n})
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
    add("share with any scholarship at enrollment (primary sample)", float((sp > 0).mean()), int((sp > 0).sum()))
    add("share graduating in 1990 or later (primary sample)", float((d.Graduation_Year >= 1990).mean()), int((d.Graduation_Year >= 1990).sum()))
    MO = d.Mother_Occupation_At_Enrollment == OWNER; FO = d.Father_Occupation_At_Enrollment == OWNER; W = d.Gender == "F"
    for lab, m in (("women, mother owner", W & MO), ("women, mother not owner", W & ~MO), ("men, mother owner", ~W & MO), ("men, mother not owner", ~W & ~MO),
                   ("women, father owner", W & FO), ("women, father not owner", W & ~FO), ("men, father owner", ~W & FO), ("men, father not owner", ~W & ~FO)):
        add(f"5y rate, {lab}", d.loc[m, "y"].mean(), int(m.sum()))
    add("ratio of 5y rates, women / men", d.loc[W, "y"].mean() / d.loc[~W, "y"].mean(), int(W.sum()))
    add("ratio of 5y rates, women: mother owner / mother not owner", d.loc[W & MO, "y"].mean() / d.loc[W & ~MO, "y"].mean(), int((W & MO).sum()))
    add("ratio of 5y rates, men: mother owner / mother not owner", d.loc[~W & MO, "y"].mean() / d.loc[~W & ~MO, "y"].mean(), int((~W & MO).sum()))
    age = d.Age_At_Graduation
    q = pd.qcut(age, 5, duplicates="drop")
    for iv, k in q.value_counts().sort_index().items(): add(f"5y rate, age at graduation quartile {iv}", d.loc[q == iv, "y"].mean(), int(k))
    for cap in (30, 26):  # exclude (not winsorise) mature graduates and re-cut the quartiles
        sub = d[age <= cap]; qa = pd.qcut(sub.Age_At_Graduation, 5, duplicates="drop")
        for iv, k in qa.value_counts().sort_index().items(): add(f"5y rate, age at graduation <= {cap} only, quartile {iv}", sub.loc[qa == iv, "y"].mean(), int(k))
        add(f"5y rate, age at graduation > {cap} (excluded group)", d.loc[age > cap, "y"].mean(), int((age > cap).sum()))
    for lo, hi in ((2015, 2018), (2014, 2018), (1995, 2009), (2010, 2014)):
        sel = d.Graduation_Year.between(lo, hi); add(f"5y rate, cohorts {lo}-{hi}", d.loc[sel, "y"].mean(), int(sel.sum()))
    # founding at or before graduation as share of first foundings, by decade (positives in primary sample)
    pos = d[d.y == 1]
    for dec, g in pos.groupby(pos.Graduation_Year // 10 * 10):
        add(f"share of 5y first foundings at or before graduation, {int(dec)}s", (g.lag <= 0).mean(), len(g))
    sel = pos.Graduation_Year.between(2014, 2018); add("share of 5y first foundings at or before graduation, 2014-2018", (pos.loc[sel, "lag"] <= 0).mean(), int(sel.sum()))
    # founding strictly before graduation as share of first foundings, by decade and for 2014-2018
    for dec, g in pos.groupby(pos.Graduation_Year // 10 * 10):
        add(f"share of 5y first foundings strictly before graduation, {int(dec)}s", (g.lag < 0).mean(), len(g))
    add("share of 5y first foundings strictly before graduation, 2014-2018", (pos.loc[sel, "lag"] < 0).mean(), int(sel.sum()))
    # 5y rate in five-year cohort groups 1995-2009 (range quoted in Results 4.2)
    for lo in (1995, 2000, 2005):
        sel2 = d.Graduation_Year.between(lo, lo + 4); add(f"5y rate, cohorts {lo}-{lo+4}", d.loc[sel2, "y"].mean(), int(sel2.sum()))
    # age-at-graduation gradient under the strict target (founded strictly after the graduation year)
    _, ys = build_outcome(aud, raw, "undergrad", H, strict_after_graduation=True)
    qa = pd.cut(d.Age_At_Graduation, [16.999, 21, 22, 23, 60])
    for q, g in d.assign(ys=ys, qa=qa).groupby("qa", observed=True):
        add(f"5y rate, strictly after graduation, age at graduation quartile {q}", g.ys.mean(), len(g))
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
    add("undergraduate founders (all cohorts)", int(((aud.is_entrepreneur.values == 1) & under).sum()))
    add("undergraduate founders without a founding year", int(((aud.is_entrepreneur.values == 1) & first.isna().values & under).sum()))
    add("undergraduate founders without a founding year, cohorts <= 2018", int(((aud.is_entrepreneur.values == 1) & first.isna().values & at5).sum()))
    # sample flow for the time-to-event population (all cohorts with a known graduation year)
    wg = under & gy.notna().values
    add("undergraduate respondents with a known graduation year", int(wg.sum()))
    add("undergraduate respondents without a graduation year", int((under & gy.isna().values).sum()))
    ny = (aud.is_entrepreneur.values == 1) & first.isna().values & wg
    add("no-year founders among respondents with a graduation year", int(ny.sum()))
    add("time-to-event sample, pre-graduation founders as events at t = 0", int(wg.sum() - ny.sum()))
    pg = (aud.is_entrepreneur.values == 1) & (lag_all < 0).values & wg
    add("pre-graduation founders, all cohorts with a graduation year", int(pg.sum()))
    add("time-to-event sample, pre-graduation founders excluded", int(wg.sum() - ny.sum() - pg.sum()))
    # model-free mean predicted probabilities by gender / decade from LR OOF (if available)
    f = C.RESULTS / "nested" / f"undergrad_h{H}" / "lr_oof.csv"
    if f.exists():
        o = pd.read_csv(f).sort_values("row"); d["p_lr"] = o.p.values
        for lv in ("F", "M"): add(f"LR mean predicted probability, Gender={lv}", d.loc[d.Gender == lv, "p_lr"].mean())
        d80 = (d.Graduation_Year // 10 * 10) == 1980; add("LR mean predicted probability, 1980s cohort", d.loc[d80, "p_lr"].mean()); add("observed 5y rate, 1980s cohort", d.loc[d80, "y"].mean())
    df = pd.DataFrame(rows); df.to_csv(C.RESULTS / "descriptives.csv", index=False); print(df.to_string(index=False))
    comparable_rates(aud, raw)
    heaping(aud, raw)


def heaping(aud, raw):
    """Digit heaping in recalled founding years: share of reported first founding years ending in 0 or 5,
    overall and for events 3-5 years before the survey (expected share if uniform: 20%).
    -> results/founding_year_heaping.csv"""
    from entrep.outcomes import first_founding_year
    fy = first_founding_year(raw).reindex(aud.index)
    m = (aud["Degree_Level"] == "Profesional")
    y = fy[m].dropna().astype(int)
    def row(name, yy):
        # expected share under no heaping = share of calendar years in the subset's range that end in 0 or 5
        yrs = np.arange(int(yy.min()), int(yy.max()) + 1) if len(yy) else np.array([])
        return {"subset": name, "n": len(yy), "share_ending_0_or_5": round(float((yy % 5 == 0).mean()), 6),
                "expected_share": round(float((yrs % 5 == 0).mean()), 6) if len(yrs) else np.nan}
    rows = [row("all undergraduate founders with a year", y)]
    recent = y[(C.SURVEY_YEAR - y >= 3) & (C.SURVEY_YEAR - y <= 5)]
    rows.append(row("events 3-5 years before the survey", recent))
    older = y[(C.SURVEY_YEAR - y >= 10) & (C.SURVEY_YEAR - y <= 19)]
    rows.append(row("events 10-19 years before the survey", older))
    oldest = y[(C.SURVEY_YEAR - y >= 20)]
    rows.append(row("events 20 or more years before the survey", oldest))
    for d in range(1980, 2020, 10):
        rows.append(row(f"events in the {d}s", y[(y >= d) & (y < d + 10)]))
    df = pd.DataFrame(rows); df.to_csv(C.RESULTS / "founding_year_heaping.csv", index=False); print(df.to_string(index=False))


def comparable_rates(aud, raw, H=5):
    """Founding before or within H years of graduation by graduation decade, in the
    definition of Ayala-Gaytan et al. (2024, Table 3, 'At most at 5 years'):
    cumulative share of graduates with >= H years of follow-up whose first company
    was founded at or before graduation + H. Founders without a founding year are
    counted as 0 ('negative') or dropped ('exclude', the primary-analysis rule).
    -> results/base_rates_comparable.csv"""
    out = []
    for pop in ("undergrad", "all"):
        for my in ("negative", "exclude"):
            m, y = build_outcome(aud, raw, pop, H, missing_year=my)
            gy = aud.loc[m, "Graduation_Year"].values
            spans = [("all cohorts", 0, 9999), ("before 1970", 0, 1969), ("1970s", 1970, 1979), ("1980s", 1980, 1989),
                     ("1990s", 1990, 1999), ("2000s", 2000, 2009), ("2010s (2010-2018)", 2010, 2018),
                     ("2010-2012 (Ayala-Gaytan 2010s with 5y follow-up)", 2010, 2012), ("2013-2018", 2013, 2018)]
            for lab, lo, hi in spans:
                s = (gy >= lo) & (gy <= hi)
                out.append({"population": pop, "no_year_founders": my, "cohort": lab, "n": int(s.sum()), "rate": round(float(y[s].mean()), 6)})
    df = pd.DataFrame(out); df.to_csv(C.RESULTS / "base_rates_comparable.csv", index=False); print(df.to_string(index=False))


if __name__ == "__main__":
    main()
