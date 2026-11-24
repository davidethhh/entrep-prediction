"""Survey frame vs respondents (undergraduates), from the alumni-office
registry tables: response rate, chi-square goodness of fit of respondents
against the registry distribution, Cramér's V, per-category response rate.

Outputs (results/): representativeness.csv, representativeness_summary.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2

from entrep import config as C
from entrep.academic import load_registry_tables


def table(reg: dict, res: dict, dim: str):
    p = pd.Series(reg, dtype=float); r = pd.Series(res, dtype=float)
    idx = sorted(set(p.index) | set(r.index)); p = p.reindex(idx).fillna(0); r = r.reindex(idx).fillna(0)
    t = pd.DataFrame({"dimension": dim, "category": idx, "registry_n": p.values, "registry_pct": 100 * p.values / p.sum(),
                      "respondents_n": r.values, "respondents_pct": 100 * r.values / r.sum()})
    t["diff_pp"] = t.respondents_pct - t.registry_pct
    t["response_rate_pct"] = 100 * t.respondents_n / t.registry_n.replace(0, np.nan)
    exp = p / p.sum() * r.sum(); m = exp > 0
    stat = float(((r[m] - exp[m]) ** 2 / exp[m]).sum()); dof = int(m.sum() - 1)
    summ = {"dimension": dim, "chi2": round(stat, 2), "dof": dof, "p_value": chi2.sf(stat, dof),
            "cramers_v": round(float(np.sqrt(stat / (r.sum() * dof))), 4) if dof > 0 else np.nan,
            "max_abs_diff_pp": round(t.diff_pp.abs().max(), 2), "category_max_abs_diff": t.loc[t.diff_pp.abs().idxmax(), "category"]}
    return t, summ


def main():
    R = load_registry_tables(C.DATA_ACADEMIC)
    yrs = R["years"]
    yrs["bucket"] = np.where(yrs.year < 1980, "1950s-1970s", np.where(yrs.year >= 2020, "2020-2022", (yrs.year // 10 * 10).astype(int).astype(str) + "s"))
    dec = yrs.groupby("bucket")[["registry", "respondents"]].sum()
    tabs, summ = [], []
    for dim, (reg, res) in {"gender": (R["gender"]["registry"], R["gender"]["respondents"]),
                            "school": (R["school"]["registry"], R["school"]["respondents"]),
                            "campus": (R["campus"]["registry"], R["campus"]["respondents"]),
                            "graduation_decade": (dec.registry.to_dict(), dec.respondents.to_dict())}.items():
        t, s = table(reg, res, dim); tabs.append(t); summ.append(s)
    T = pd.concat(tabs); S = pd.DataFrame(summ)
    tot = R["totals"]
    S.loc[len(S)] = {"dimension": "overall response rate (undergraduates)", "chi2": np.nan, "dof": np.nan, "p_value": np.nan,
                     "cramers_v": np.nan, "max_abs_diff_pp": np.nan,
                     "category_max_abs_diff": f"{tot['respondents_undergrad']:,} / {tot['registry_undergrad']:,} = {100 * tot['respondents_undergrad'] / tot['registry_undergrad']:.2f}%"}
    S.loc[len(S)] = {"dimension": "overall response rate (all levels)", "chi2": np.nan, "dof": np.nan, "p_value": np.nan,
                     "cramers_v": np.nan, "max_abs_diff_pp": np.nan,
                     "category_max_abs_diff": f"{tot['respondents_all']:,} / {tot['registry_all']:,} = {100 * tot['respondents_all'] / tot['registry_all']:.2f}%"}
    T.round(3).to_csv(C.RESULTS / "representativeness.csv", index=False); S.to_csv(C.RESULTS / "representativeness_summary.csv", index=False)
    print(T.round(1).to_string(index=False)); print(S.to_string(index=False))


if __name__ == "__main__":
    main()
