"""Build the earnings analysis datasets for both waves + income cleaning log + sample flow."""
import pandas as pd, numpy as np, json
D = "/home/claude/paper2/data"; O = "/home/claude/paper2/earnings/results"
import os; os.makedirs(O, exist_ok=True)
th = json.load(open(f"{D}/tiers_h.json"))
T0 = th["T0"]; T1 = ["GPA", "Failed_Units"]
T3 = ["FJ_position", "FJ_sector", "FJ_size", "FJ_start_year", "FJ_years_after_grad", "FJ_salary_pct", "FJ_abroad"]
log = []
for s in ["80", "75"]:
    h = pd.read_parquet(f"{D}/h{s}.parquet"); f = pd.read_parquet(f"{D}/f{s}.parquet"); f = f[f.level == "Profesional"].reset_index(drop=True)
    assert (h.ResponseId.values == f.ResponseId.values).all()
    if s == "80":
        raw = pd.read_parquet(f"{D}/b80.parquet").set_index("ResponseId").loc[h.ResponseId, "Q12#1_2_1"]
        h["GPA"] = f.GPA.values; h["Failed_Units"] = f.Failed_Units.values
    else:
        d = pd.read_parquet(f"{D}/b75.parquet"); d = d[d.Nivel == "Profesional"].reset_index(drop=True); raw = d[list(d.columns)[233]]
    r = pd.to_numeric(raw.astype(str).str.replace(",", "").str.extract(r"(-?\d+\.?\d*)")[0], errors="coerce").values
    n0 = len(h); blank = int(np.isnan(r).sum()); bad = int(((r <= 0) | (r > 1e7)).sum())
    inc = np.where((r > 0) & (r <= 1e7), r, np.nan)
    h["income"] = inc; h["owner_now"] = f.y_owner_now.values; h["y_f5"] = f.y_f5.values
    ok = h.income.notna() & h.Graduation_Year.notna()
    h["lustro"] = (h.Graduation_Year // 5 * 5).clip(lower=1970)
    for q, nm in [(0.75, "y_rel25"), (0.90, "y_rel10")]:
        thr = h[ok].groupby("lustro").income.transform(lambda x: x.quantile(q)); h[nm] = np.nan; h.loc[ok, nm] = (h.loc[ok, "income"] >= thr).astype(float)
    # small lustra: merge into neighbours if < 100 reporters
    cnt = h[ok].groupby("lustro").size(); small = cnt[cnt < 100].index.tolist()
    log.append(dict(wave=s, respondents=n0, income_blank=blank, income_out_of_range=bad, income_usable=int(ok.sum()), lustra_under_100=str(small),
                    p01=np.nanpercentile(inc, 1), p10=np.nanpercentile(inc, 10), p25=np.nanpercentile(inc, 25), p50=np.nanpercentile(inc, 50), p75=np.nanpercentile(inc, 75), p90=np.nanpercentile(inc, 90), p99=np.nanpercentile(inc, 99),
                    base_rel25=float(h.y_rel25.mean()), base_rel10=float(h.y_rel10.mean()), owners_among_reporters=float(h.loc[ok, "owner_now"].mean())))
    keep = ["ResponseId", "survey", "survey_year", "lustro", "income", "owner_now", "y_rel25", "y_rel10", "y_f5"] + T0 + (T1 if s == "80" else []) + T3
    h[keep].to_parquet(f"{O}/earn{s}.parquet")
    # non-reporters vs reporters on pre-grad characteristics
    comp = pd.DataFrame({"reporters": h[ok][["Graduation_Year", "Age", "Scholarship_Pct"]].mean(), "non_reporters": h[~ok][["Graduation_Year", "Age", "Scholarship_Pct"]].mean()})
    comp.loc["share_female"] = [(h[ok].Gender == "F").mean(), (h[~ok].Gender == "F").mean()]
    comp.loc["share_owner_now"] = [h[ok].owner_now.mean(), h[~ok].owner_now.mean()]
    comp.to_csv(f"{O}/reporters_vs_nonreporters_{s}.csv"); print(s); print(comp.round(3))
pd.DataFrame(log).to_csv(f"{O}/income_cleaning_log.csv", index=False); print(pd.DataFrame(log).T)
json.dump({"T0": T0, "T1": T1, "T3": T3}, open(f"{O}/tiers.json", "w"), indent=1)
