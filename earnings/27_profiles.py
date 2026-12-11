"""Alumni profiles. (A) K-prototypes on pre-graduation + first-job variables (unsupervised typology), k chosen by silhouette
(Gower-like proxy: silhouette on one-hot/standardized space) + bootstrap stability (ARI). (B) Clustering in SHAP space (pathways to
high earnings), k-means on per-variable SHAP contributions. Profiles are described by earnings rate, founding rate, gender share,
dominant programs; (A) is replicated in the 2018 wave by assigning its rows to the 2023 prototypes."""
import sys, json, pandas as pd, numpy as np
sys.path.insert(0, "/home/claude/paper2/scripts"); from lib import SEED
from kmodes.kprototypes import KPrototypes
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import silhouette_score, adjusted_rand_score
O = "/home/claude/paper2/earnings/results"; tiers = json.load(open(f"{O}/tiers.json")); rng = np.random.RandomState(SEED)
d80 = pd.read_parquet(f"{O}/earn80.parquet"); d80 = d80[d80.y_rel25.notna()].reset_index(drop=True)
d75 = pd.read_parquet(f"{O}/earn75.parquet"); d75 = d75[d75.y_rel25.notna()].reset_index(drop=True)
f80 = pd.read_parquet("/home/claude/paper2/data/f80.parquet").set_index("ResponseId"); f75 = pd.read_parquet("/home/claude/paper2/data/f75.parquet").set_index("ResponseId")
d80["ever"] = f80.loc[d80.ResponseId, "y_ever"].values; d75["ever"] = f75.loc[d75.ResponseId, "y_ever"].values
CAT = ["Gender", "School", "Campus", "Father_Occ", "Mother_Education", "Scholarship", "FJ_size", "FJ_sector", "FJ_position"]
NUM = ["Graduation_Year", "FJ_salary_pct", "FJ_years_after_grad", "Scholarship_Pct"]
def prep(d):
    X = d[CAT + NUM].copy()
    for c in CAT: X[c] = X[c].fillna("MISSING").astype(str)
    for c in NUM: X[c] = X[c].fillna(X[c].median())
    return X
X80, X75 = prep(d80), prep(d75)
# --- choose k for k-prototypes: silhouette on an encoded space (one-hot scaled by 1/sqrt(levels)) + bootstrap ARI stability
def encode(X, fit=None):
    oh = fit or OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X[CAT]); A = oh.transform(X[CAT]); A = A / np.sqrt(len(CAT))
    sc = StandardScaler().fit(X80[NUM]); B = sc.transform(X[NUM]) / np.sqrt(len(NUM)); return np.hstack([A, B]), oh
E80, oh = encode(X80); E75, _ = encode(X75, oh)
Xm80 = X80.values; cat_idx = list(range(len(CAT)))
sub = rng.choice(len(X80), 6000, replace=False)
sel = []
for k in [3, 4, 5, 6, 7, 8]:
    kp = KPrototypes(n_clusters=k, init="Huang", n_init=3, random_state=SEED, gamma=0.5, verbose=0).fit(Xm80[sub], categorical=cat_idx)
    lab = kp.labels_; sil = silhouette_score(E80[sub], lab)
    aris = []
    for b in range(3):
        i = rng.choice(len(sub), len(sub), replace=True); kb = KPrototypes(n_clusters=k, init="Huang", n_init=2, random_state=SEED + b + 1, gamma=0.5, verbose=0).fit(Xm80[sub][i], categorical=cat_idx)
        aris.append(adjusted_rand_score(lab[i], kb.labels_))
    sel.append(dict(k=k, silhouette=sil, stability_ari=np.mean(aris))); print(sel[-1], flush=True)
sel = pd.DataFrame(sel); sel.to_csv(f"{O}/profiles_k_selection.csv", index=False)
k = int(sel.sort_values(["stability_ari", "silhouette"], ascending=False).k.iloc[0]); print("chosen k", k)
kp = KPrototypes(n_clusters=k, init="Huang", n_init=5, random_state=SEED, gamma=0.5, verbose=0).fit(Xm80, categorical=cat_idx)
d80["profile"] = kp.labels_; d75["profile"] = kp.predict(X75.values, categorical=cat_idx)
def describe(d, tag):
    g = d.groupby("profile"); out = pd.DataFrame({"n": g.size(), "share": g.size() / len(d), "top25_rate": g.y_rel25.mean(), "top10_rate": g.y_rel10.mean(),
        "founded_le5y_rate": g.y_f5.mean(), "ever_founded_rate": g.ever.mean(), "female_share": g.Gender.apply(lambda s: (s == "F").mean()),
        "median_income": g.income.median(), "mean_grad_year": g.Graduation_Year.mean(), "mean_fj_salary_pct": g.FJ_salary_pct.mean(),
        "top_school": g.School.agg(lambda s: s.mode().iloc[0]), "top_campus": g.Campus.agg(lambda s: s.mode().iloc[0]), "top_fj_size": g.FJ_size.agg(lambda s: s.mode().iloc[0] if s.notna().any() else None),
        "top_programs": g.Program.agg(lambda s: ", ".join(s.value_counts().head(3).index))}); out["wave"] = tag; return out
P = pd.concat([describe(d80, "2023"), describe(d75, "2018")]); P.to_csv(f"{O}/profiles_kprototypes.csv"); print(P.round(3).to_string())
# --- (B) SHAP-space clustering (2023 only): pathways to high earnings
sr = pd.read_csv(f"{O}/shap_rows.csv")
# reconstruct full per-variable SHAP from 23_shap_fairness run is not saved; use the five saved variable contributions + recompute others quickly
S = sr[["shap_Program", "shap_School", "shap_Gender", "shap_GPA", "shap_FJsal"]].values
sel2 = []
for kk in [3, 4, 5, 6]:
    km = KMeans(kk, n_init=10, random_state=SEED).fit(S); sel2.append(dict(k=kk, silhouette=silhouette_score(S[rng.choice(len(S), 8000, replace=False)], km.labels_[rng.choice(len(S), 8000, replace=False)]) if False else silhouette_score(S, km.labels_, sample_size=8000, random_state=SEED)))
    print(sel2[-1], flush=True)
k2 = int(pd.DataFrame(sel2).sort_values("silhouette", ascending=False).k.iloc[0]); km = KMeans(k2, n_init=10, random_state=SEED).fit(S); d80["pathway"] = km.labels_
g = d80.groupby("pathway"); Q = pd.DataFrame({"n": g.size(), "top25_rate": g.y_rel25.mean(), "founded_le5y_rate": g.y_f5.mean(), "female_share": g.Gender.apply(lambda s: (s == "F").mean()), "mean_fj_salary_pct": g.FJ_salary_pct.mean(), "mean_GPA": g.GPA.mean(), "top_programs": g.Program.agg(lambda s: ", ".join(s.value_counts().head(3).index))})
for c in ["shap_Program", "shap_School", "shap_Gender", "shap_GPA", "shap_FJsal"]: Q[c] = sr.groupby(d80.pathway)[c].mean()
Q.to_csv(f"{O}/profiles_shap_pathways.csv"); print(Q.round(3).to_string())
d80[["ResponseId", "profile", "pathway"]].to_csv(f"{O}/profile_assignments_80.csv", index=False); d75[["ResponseId", "profile"]].to_csv(f"{O}/profile_assignments_75.csv", index=False)
