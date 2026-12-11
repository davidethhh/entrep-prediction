"""Load the three sources once, save as parquet + codebooks."""
import pandas as pd, json, re
D = "/home/claude/paper2/data"

# --- 80 raw (Qualtrics: row0 codes as header, row1 question text, row2 importid)
raw = pd.read_excel(f"{D}/base80_raw.xlsx", sheet_name="Respuestas qs", header=None)
codes = raw.iloc[0].astype(str).tolist()
qtext = raw.iloc[1].astype(str).tolist()
codes[13] = "Campus_dup"
b80 = raw.iloc[3:].copy(); b80.columns = codes; b80 = b80.reset_index(drop=True)
b80 = b80.astype(str).replace({"nan": None})
b80.to_parquet(f"{D}/b80.parquet")
pd.DataFrame({"code": codes, "text": qtext}).to_csv(f"{D}/codebook80.csv", index=False)
print("b80", b80.shape)

# --- 80 academic (office reply)
ac = pd.read_excel(f"{D}/base80_academic.xlsx", sheet_name="Respuestas Profesional")
ac = ac.astype(str).replace({"nan": None, "NaT": None}); ac.to_parquet(f"{D}/b80_academic.parquet")
pd.DataFrame({"col": ac.columns}).to_csv(f"{D}/codebook80_academic.csv", index=False)
print("academic", ac.shape)

# --- 75
d75 = pd.read_excel(f"{D}/db75.xlsx")
d75 = d75.astype(str).replace({"nan": None, "NaT": None}); d75.to_parquet(f"{D}/b75.parquet")
pd.DataFrame({"col": d75.columns}).to_csv(f"{D}/codebook75.csv", index=False)
print("b75", d75.shape)

# --- audited
au = pd.read_excel(f"{D}/base80_audited.xlsx")
au.to_parquet(f"{D}/b80_audited.parquet"); print("audited", au.shape, list(au.columns))

# --- ESA
x = pd.ExcelFile(f"{D}/esa_results.xlsx")
for s in x.sheet_names:
    print("ESA sheet", s, x.parse(s).shape)
