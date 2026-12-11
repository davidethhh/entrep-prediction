"""Build analysis frames for the 80 and 75 surveys with explicit feature tiers and targets.

Tiers (80):
  T0  pre-graduation registry + recalled background (audited 15 + degree level)
  T1  + administrative GPA / failed units (undergrad only)
  T2  + recalled at-graduation self-reports (Q21 competencies at graduation, Q22_2-4, Q46 a/c/d)
  T3  + early-career (first job: position, sector, size, start year, salary, country; postgrad; abroad)
  T4a + survey-time psychosocial (competencies today Q21.1, wellbeing Q42, Tec evaluations Q43-45, env Q47-48, civic Q36-41)
  T4b + survey-time career status (Q9, Q10, current job, salary now, leadership Q18/19, boards Q29/30, nonprofit Q31)
  F   firm-at-founding (founders only): sector c1, founding year c1, country c1, incubator Q26, n_companies founded? (no - outcome)
"""
import pandas as pd, numpy as np, json, re
D = "/home/claude/paper2/data"
SURVEY_YEAR_80, SURVEY_YEAR_75 = 2023, 2018

def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.extract(r"(-?\d+\.?\d*)")[0], errors="coerce")

def clean(s):
    s = s.astype(str).str.strip()
    return s.where(~s.isin(["-", "", "nan", "None", "NaT"]), None)

# ------------------------------------------------------------------ 80
b = pd.read_parquet(f"{D}/b80.parquet")
au = pd.read_parquet(f"{D}/b80_audited.parquet")
ac = pd.read_parquet(f"{D}/b80_academic.parquet")
for c in b.columns: b[c] = clean(b[c])

f = au.copy()
f = f.merge(b, on="ResponseId", how="left", suffixes=("", "_raw"))
f["level"] = f["Degree_Level"]
f["survey_year"] = SURVEY_YEAR_80
# academic
acm = ac[["Response ID", "Promedio", "Total Unidades Reprobadas"]].rename(columns={"Response ID": "ResponseId"})
acm["GPA"] = pd.to_numeric(acm["Promedio"], errors="coerce"); acm.loc[acm["GPA"] == 0, "GPA"] = np.nan
acm["Failed_Units"] = pd.to_numeric(acm["Total Unidades Reprobadas"], errors="coerce")
acm.loc[acm["GPA"].isna(), "Failed_Units"] = np.nan
f = f.merge(acm[["ResponseId", "GPA", "Failed_Units"]], on="ResponseId", how="left")

T0 = ["Gender", "Campus", "Program", "School", "Graduation_Year", "Age", "Nationality", "Country_Before_Studies",
      "State_Before_Studies", "Father_Education", "Mother_Education", "Father_Occupation_At_Enrollment",
      "Mother_Occupation_At_Enrollment", "Scholarship", "Scholarship_Pct"]
T0_all = T0 + ["Degree_Level"]
T1 = ["GPA", "Failed_Units"]
T2 = [f"Q21_{i}" for i in range(1, 8)] + ["Q22_2", "Q22_3", "Q22_4", "Q46#1_1", "Q46#1_3", "Q46#1_4"]
for c in [f"Q21_{i}" for i in range(1, 8)]: f[c] = num(f[c])
for c in ["Q22_2", "Q22_3", "Q22_4"]: f[c] = f[c].notna().astype(int)
# first job
f["FJ_position"] = f["Q11#1_1"]; f["FJ_sector"] = f["Q11#2_1"]; f["FJ_size"] = f["Q11.1#1_1"]
f["FJ_start_year"] = num(f["Q11.1#2_1"]); f.loc[~f["FJ_start_year"].between(1950, 2023), "FJ_start_year"] = np.nan
f["FJ_salary"] = num(f["Q12#1_1_1"]); f.loc[(f["FJ_salary"] <= 0) | (f["FJ_salary"] > 1e6), "FJ_salary"] = np.nan
f["FJ_log_salary"] = np.log1p(f["FJ_salary"])
f["FJ_country"] = f["Q13#1_1"]
f["FJ_years_after_grad"] = f["FJ_start_year"] - f["Graduation_Year"]
f["Postgrad"] = f["Q7"]; f["Postgrad_level1"] = f["Q8#1_1"]; f["Worked_abroad"] = f["Q16"]
T3 = ["FJ_position", "FJ_sector", "FJ_size", "FJ_start_year", "FJ_log_salary", "FJ_country", "FJ_years_after_grad",
      "Postgrad", "Postgrad_level1", "Worked_abroad"]
# survey-time psychosocial
T4a = [f"Q21.1_{i}" for i in range(1, 8)] + [f"Q42_{i}" for i in range(1, 13)] + ["Q43", "Q44_1"] + \
      [f"Q45_{i}" for i in range(1, 6)] + ["Q47_1", "Q47_2", "Q47_3", "Q48", "Q36", "Q38", "Q41", "Q40_1", "Q40_3", "Q40_6", "Q40_7", "Q3"]
for c in [f"Q21.1_{i}" for i in range(1, 8)] + [f"Q42_{i}" for i in range(1, 13)] + ["Q44_1"] + [f"Q45_{i}" for i in range(1, 6)] + ["Q47_1", "Q47_2", "Q47_3"]:
    f[c] = num(f[c])
for c in ["Q40_1", "Q40_3", "Q40_6", "Q40_7"]: f[c] = f[c].notna().astype(int)
# survey-time career status
f["CJ_position"] = f["Q11#1_2"]; f["CJ_sector"] = f["Q11#2_2"]; f["CJ_size"] = f["Q11.1#1_2"]
f["CJ_salary"] = num(f["Q12#1_2_1"]); f.loc[(f["CJ_salary"] <= 0) | (f["CJ_salary"] > 1e7), "CJ_salary"] = np.nan
f["CJ_log_salary"] = np.log1p(f["CJ_salary"])
f["Hours_week"] = num(f["Q10_1"]); f["Reports"] = f["Q19"]; f["Q14"] = num(f["Q14"]); f["Q15"] = num(f["Q15"])
T4b = ["Q9", "Hours_week", "CJ_position", "CJ_sector", "CJ_size", "CJ_log_salary", "Q14", "Q15", "Q20",
       "Q18_1_1", "Q18_2_1", "Q18_3_1", "Q18_4_1", "Q18_5_1", "Reports", "Q29", "Q31"]

# ---- targets
f["yes23"] = (f["Q23"] == "Yes").astype(int)
fy = pd.concat([num(f[f"Q27#2_{i}"]) for i in range(1, 6)], axis=1)
fy = fy.where((fy >= 1940) & (fy <= 2023))
f["first_found_year"] = fy.min(axis=1)
f["n_companies"] = num(f["Q24"]).fillna(f["Q24"].map({"More than 10": 11}))
f["n_active"] = num(f["Q25"]).fillna(f["Q25"].map({"More than 10": 11}))
f["years_to_found"] = f["first_found_year"] - f["Graduation_Year"]
def window(k):
    y = pd.Series(np.nan, index=f.index)
    y[f.yes23 == 0] = 0
    y[(f.yes23 == 1) & (f.years_to_found <= k)] = 1
    y[(f.yes23 == 1) & (f.years_to_found > k)] = 0
    # exposure: need at least k years since graduation
    y[(f.survey_year - f.Graduation_Year) < k] = np.nan
    return y
f["y_ever"] = f["yes23"]
f["y_f5"] = window(5); f["y_f10"] = window(10); f["y_f3"] = window(3)
f["y_strict5"] = f["y_f5"]; f.loc[(f.yes23 == 1) & (f.years_to_found <= 0), "y_strict5"] = np.nan
# founded after first job started (time-ordered target for the early-career tier)
f["y_after_fj"] = np.nan
f.loc[f.yes23 == 0, "y_after_fj"] = 0
f.loc[(f.yes23 == 1) & (f.first_found_year > f.FJ_start_year), "y_after_fj"] = 1
f.loc[f.FJ_start_year.isna(), "y_after_fj"] = np.nan
f.loc[f.FJ_position.isin(["Owner", "Independent Professional"]), "y_after_fj"] = np.nan  # first job = own business
f["y_nonprofit"] = (f["Q31"] == "Yes").astype(int)
f["y_owner_now"] = (f["Q9"] == "Partner or owner of a company").astype(int)
f["y_ceo_ever"] = (f["Q18_2_1"] == "Yes").astype(int)
# founder-level
fd = f.yes23 == 1
f["y_serial"] = np.where(fd, (f.n_companies >= 2).astype(float), np.nan)
f["y_any_active"] = np.where(fd & f.n_active.notna(), (f.n_active >= 1).astype(float), np.nan)
f["y_all_active"] = np.where(fd & f.n_active.notna() & f.n_companies.notna(), (f.n_active >= f.n_companies).astype(float), np.nan)
emp_map = {"self employment": 0, "From 1 to 10 employees": 1, "From 11 to 50 employees": 2, "From 51 to 100 employees": 3,
           "More than 100 employees": 4, "From 500 to 999 employees": 5, "From 1,000 to 2,499 employees": 6, "2,500 or more employees": 7}
f["c1_emp"] = f["Q27.1#2_1"].map(emp_map)
f["y_employer11"] = np.where(fd & f.c1_emp.notna(), (f.c1_emp >= 2).astype(float), np.nan)
f["y_employer51"] = np.where(fd & f.c1_emp.notna(), (f.c1_emp >= 3).astype(float), np.nan)
f["c1_sales"] = num(f["Q28#1_1_1"])
f["y_sales1M"] = np.where(fd & f.c1_sales.notna(), (f.c1_sales >= 1e6).astype(float), np.nan)
f["y_incubated"] = np.where(fd & f.Q26.notna(), (f.Q26 == "Yes").astype(float), np.nan)
f["c1_sector"] = f["Q27#1_1"]; f["c1_found_year"] = num(f["Q27#2_1"]); f.loc[~f.c1_found_year.between(1940, 2023), "c1_found_year"] = np.nan
f["c1_country"] = f["Q27.1#3_1"].str.upper().replace({"MÉXICO": "MEXICO"})
f["c1_age_at_found"] = f.c1_found_year - f.Graduation_Year
f["c1_years_since_found"] = f.survey_year - f.c1_found_year
F = ["c1_sector", "c1_found_year", "c1_country", "c1_age_at_found", "c1_years_since_found", "Q26"]
f["c1_years_oper"] = num(f["Q27.1#1_1"])
f["y_c1_survived5"] = np.where(fd & f.c1_years_oper.notna() & (f.c1_years_since_found >= 5), (f.c1_years_oper >= 5).astype(float), np.nan)

keep = ["ResponseId", "level", "survey_year"] + T0_all + T1 + T2 + T3 + T4a + T4b + F + \
       [c for c in f.columns if c.startswith("y_")] + ["yes23", "first_found_year", "years_to_found", "n_companies", "n_active", "c1_emp", "c1_sales", "FJ_position"]
keep = list(dict.fromkeys(keep))
out = f[keep].copy()
out.to_parquet(f"{D}/f80.parquet")
json.dump({"T0": T0, "T0_all": T0_all, "T1": T1, "T2": T2, "T3": T3, "T4a": T4a, "T4b": T4b, "F": F}, open(f"{D}/tiers80.json", "w"), indent=1)
print("f80", out.shape)
print(out[[c for c in out.columns if c.startswith("y_")]].describe().T[["count", "mean"]])
u = out[out.level == "Profesional"]
print("undergrad", len(u)); print(u[[c for c in u.columns if c.startswith("y_")]].describe().T[["count", "mean"]])

# ------------------------------------------------------------------ 75
d = pd.read_parquet(f"{D}/b75.parquet"); cols = list(d.columns)
for c in d.columns: d[c] = clean(d[c])
g = pd.DataFrame(index=d.index)
g["ResponseId"] = d["External Data Reference"]; g["level"] = d["Nivel"]; g["survey_year"] = SURVEY_YEAR_75
g["Gender"] = d["Usted es:"]; g["Campus"] = d["Campus"]; g["Program"] = d["Nombre programa"]; g["School"] = d["Escuela"]
g["Degree_Level"] = d["Nivel"]
g["Graduation_Year"] = num(d[cols[7]]); g.loc[~g.Graduation_Year.between(1940, 2018), "Graduation_Year"] = np.nan
g["Age"] = num(d[cols[12]]); g.loc[~g.Age.between(15, 100), "Age"] = np.nan
g["Nationality"] = d[cols[13]]; g["Place_Before_Studies"] = d[cols[18]]
g["Father_Education"] = d[cols[19]]; g["Mother_Education"] = d[cols[22]]
g["Father_Occupation_At_Enrollment"] = d[cols[20]]; g["Mother_Occupation_At_Enrollment"] = d[cols[23]]
g["Scholarship"] = d[cols[25]]; g["Scholarship_Pct"] = num(d[cols[26]]); g.loc[g.Scholarship.str.lower().str.startswith("no", na=False), "Scholarship_Pct"] = 0
g["Scholarship_Pct"] = g["Scholarship_Pct"].clip(0, 100)
T0_75 = ["Gender", "Campus", "Program", "School", "Graduation_Year", "Age", "Nationality", "Place_Before_Studies",
         "Father_Education", "Mother_Education", "Father_Occupation_At_Enrollment", "Mother_Occupation_At_Enrollment", "Scholarship", "Scholarship_Pct"]
g["FJ_position"] = d[cols[52]]; g["FJ_sector"] = d[cols[54]]; g["FJ_size"] = d[cols[58]]
g["FJ_start_year"] = num(d[cols[62]]); g.loc[~g.FJ_start_year.between(1950, 2018), "FJ_start_year"] = np.nan
g["FJ_salary"] = num(d[cols[232]]); g.loc[(g.FJ_salary <= 0) | (g.FJ_salary > 1e6), "FJ_salary"] = np.nan; g["FJ_log_salary"] = np.log1p(g.FJ_salary)
g["FJ_country"] = d[cols[64]]; g["FJ_years_after_grad"] = g.FJ_start_year - g.Graduation_Year
g["Postgrad"] = d[cols[27]]; g["Postgrad_level1"] = d[cols[28]]; g["Worked_abroad"] = d[cols[70]]
T3_75 = ["FJ_position", "FJ_sector", "FJ_size", "FJ_start_year", "FJ_log_salary", "FJ_country", "FJ_years_after_grad", "Postgrad", "Postgrad_level1", "Worked_abroad"]
# survey-time
for i, c in enumerate(cols[215:220]): g[f"A7_{i+1}"] = num(d[c])
for i, c in enumerate(cols[222:227]): g[f"Tec_{i+1}"] = num(d[c])
g["Tec_prep"] = d[cols[220]]; g["Tec_rating"] = num(d[cols[221]]); g["Donates"] = d[cols[175]]; g["Volunteers"] = d[cols[177]]
g["Pub_books"] = d[cols[179]].notna().astype(int); g["Pub_articles"] = d[cols[181]].notna().astype(int)
g["Inv_process"] = d[cols[189]].notna().astype(int); g["Inv_product"] = d[cols[190]].notna().astype(int); g["Prod_software"] = d[cols[197]].notna().astype(int)
g["Lives_now"] = d[cols[15]]
T4a_75 = [f"A7_{i}" for i in range(1, 6)] + [f"Tec_{i}" for i in range(1, 6)] + ["Tec_prep", "Tec_rating", "Donates", "Volunteers", "Pub_books", "Pub_articles", "Inv_process", "Inv_product", "Prod_software", "Lives_now"]
g["Q9"] = d[cols[49]]; g["Hours_week"] = num(d[cols[51]]); g["CJ_position"] = d[cols[53]]; g["CJ_sector"] = d[cols[55]]; g["CJ_size"] = d[cols[59]]
g["CJ_salary"] = num(d[cols[233]]); g.loc[(g.CJ_salary <= 0) | (g.CJ_salary > 1e7), "CJ_salary"] = np.nan; g["CJ_log_salary"] = np.log1p(g.CJ_salary)
g["Q20"] = d[cols[90]]
for i, c in enumerate(cols[72:77]): g[f"Q18_{i+1}_1"] = d[c]
g["Reports"] = d[cols[82]]; g["Q29"] = d[cols[140]]; g["Q31"] = d[cols[142]]
T4b_75 = ["Q9", "Hours_week", "CJ_position", "CJ_sector", "CJ_size", "CJ_log_salary", "Q20"] + [f"Q18_{i}_1" for i in range(1, 6)] + ["Reports", "Q29", "Q31"]
# targets
g["yes23"] = d[cols[91]].str.lower().str.startswith("s", na=False).astype(int)
fy = pd.concat([num(d[cols[100 + i]]) for i in range(5)], axis=1); fy = fy.where((fy >= 1940) & (fy <= 2018))
g["first_found_year"] = fy.min(axis=1)
g["n_companies"] = num(d[cols[92]]).fillna(d[cols[92]].map({"Más de 10": 11, "More than 10": 11}))
g["n_active"] = num(d[cols[93]]).fillna(d[cols[93]].map({"Más de 10": 11, "More than 10": 11}))
g["years_to_found"] = g.first_found_year - g.Graduation_Year
def window75(k):
    y = pd.Series(np.nan, index=g.index)
    y[g.yes23 == 0] = 0; y[(g.yes23 == 1) & (g.years_to_found <= k)] = 1; y[(g.yes23 == 1) & (g.years_to_found > k)] = 0
    y[(g.survey_year - g.Graduation_Year) < k] = np.nan
    return y
g["y_ever"] = g.yes23; g["y_f5"] = window75(5); g["y_f10"] = window75(10); g["y_f3"] = window75(3)
g["y_strict5"] = g.y_f5; g.loc[(g.yes23 == 1) & (g.years_to_found <= 0), "y_strict5"] = np.nan
g["y_after_fj"] = np.nan; g.loc[g.yes23 == 0, "y_after_fj"] = 0
g.loc[(g.yes23 == 1) & (g.first_found_year > g.FJ_start_year), "y_after_fj"] = 1
g.loc[g.FJ_start_year.isna(), "y_after_fj"] = np.nan
g["y_nonprofit"] = d[cols[142]].str.lower().str.startswith("s", na=False).astype(int)
g["y_owner_now"] = g.Q9.str.contains("due|socio|propietar", case=False, na=False).astype(int)
g["y_ceo_ever"] = g["Q18_2_1"].str.lower().str.startswith("s", na=False).astype(int)
fd = g.yes23 == 1
g["y_serial"] = np.where(fd & g.n_companies.notna(), (g.n_companies >= 2).astype(float), np.nan)
g["y_any_active"] = np.where(fd & g.n_active.notna(), (g.n_active >= 1).astype(float), np.nan)
g["y_all_active"] = np.where(fd & g.n_active.notna() & g.n_companies.notna(), (g.n_active >= g.n_companies).astype(float), np.nan)
g["c1_emp_raw"] = d[cols[110]]
g["c1_sector"] = d[cols[95]]; g["c1_found_year"] = num(d[cols[100]]); g.loc[~g.c1_found_year.between(1940, 2018), "c1_found_year"] = np.nan
g["c1_close_year"] = num(d[cols[105]]); g["c1_country"] = d[cols[125]].str.upper()
g["c1_age_at_found"] = g.c1_found_year - g.Graduation_Year; g["c1_years_since_found"] = g.survey_year - g.c1_found_year
g["Q26"] = d[cols[94]]
g["y_incubated"] = np.where(fd & g.Q26.notna(), g.Q26.str.lower().str.startswith("s", na=False).astype(float), np.nan)
# closed company 1 (explicit closing year in 75)
g["y_c1_closed"] = np.where(fd & g.c1_found_year.notna(), g.c1_close_year.notna().astype(float), np.nan)
g["y_c1_survived5"] = np.nan
m = fd & g.c1_found_year.notna() & (g.c1_years_since_found >= 5)
g.loc[m, "y_c1_survived5"] = ((g.c1_close_year.isna()) | (g.c1_close_year - g.c1_found_year >= 5)).astype(float)[m]
g["c1_sales"] = num(d[cols[239]]); g["y_sales1M"] = np.where(fd & g.c1_sales.notna() & (g.c1_sales > 0), (g.c1_sales >= 1e6).astype(float), np.nan)
F_75 = ["c1_sector", "c1_found_year", "c1_country", "c1_age_at_found", "c1_years_since_found", "Q26"]
g.to_parquet(f"{D}/f75.parquet")
json.dump({"T0": T0_75, "T0_all": T0_75 + ["Degree_Level"], "T3": T3_75, "T4a": T4a_75, "T4b": T4b_75, "F": F_75}, open(f"{D}/tiers75.json", "w"), indent=1)
print("f75", g.shape); print(g.level.value_counts())
u = g[g.level == "Profesional"]
print(u[[c for c in u.columns if c.startswith("y_")]].describe().T[["count", "mean"]])
print(g.c1_emp_raw.value_counts().head(10))
