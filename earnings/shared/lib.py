import numpy as np, pandas as pd, json, time, warnings
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.cluster import KMeans
from sklearn.base import BaseEstimator, ClassifierMixin, clone
warnings.filterwarnings("ignore")
SEED = 20260923
D = "/home/claude/paper2/data"; R = "/home/claude/paper2/results"


def load(survey="80", level="Profesional"):
    f = pd.read_parquet(f"{D}/f{survey}.parquet"); tiers = json.load(open(f"{D}/tiers{survey}.json"))
    if level: f = f[f.level == level]
    return f.reset_index(drop=True), tiers


def tier_sets(tiers, with_F=False):
    """Cumulative tiers."""
    s = {}
    cum = list(tiers["T0"]); s["T0"] = list(cum)
    if "T1" in tiers: cum = cum + tiers["T1"]; s["T0-1"] = list(cum)
    if "T2" in tiers: cum = cum + tiers["T2"]; s["T0-2"] = list(cum)
    cum = cum + tiers["T3"]; s["T0-3"] = list(cum)
    cum = cum + tiers["T4a"]; s["T0-4a"] = list(cum)
    cum = cum + tiers["T4b"]; s["T0-4b"] = list(cum)
    if with_F:
        s["T0+F"] = tiers["T0"] + tiers["F"]
        s["T0-4b+F"] = s["T0-4b"] + tiers["F"]
    return s


def preprocessor(X, scale=True, min_freq=30):
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    num_pipe = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale: num_pipe.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_pipe), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq, sparse_output=False), cat)],
        sparse_threshold=0)


class KMeansClassifier(BaseEstimator, ClassifierMixin):
    """Unsupervised clustering used as a scorer: score = training class rate of the assigned cluster."""
    def __init__(self, k=20, seed=SEED): self.k = k; self.seed = seed
    def fit(self, X, y):
        self.km_ = KMeans(self.k, n_init=3, random_state=self.seed).fit(X)
        lab = self.km_.labels_; y = np.asarray(y)
        self.rate_ = np.array([y[lab == j].mean() if (lab == j).any() else y.mean() for j in range(self.k)])
        self.classes_ = np.array([0, 1]); return self
    def predict_proba(self, X):
        p = self.rate_[self.km_.predict(X)]; return np.c_[1 - p, p]


class SubsampleSVC(BaseEstimator, ClassifierMixin):
    """RBF-SVM trained on at most n_max rows (compute budget), scored on all."""
    def __init__(self, n_max=5000, C=1.0, seed=SEED): self.n_max = n_max; self.C = C; self.seed = seed
    def fit(self, X, y):
        rng = np.random.RandomState(self.seed); y = np.asarray(y)
        idx = rng.choice(len(y), min(self.n_max, len(y)), replace=False) if len(y) > self.n_max else np.arange(len(y))
        self.svc_ = SVC(C=self.C, kernel="rbf", gamma="scale", class_weight="balanced").fit(X[idx], y[idx])
        self.classes_ = np.array([0, 1]); return self
    def predict_proba(self, X):
        d = self.svc_.decision_function(X); p = 1 / (1 + np.exp(-d)); return np.c_[1 - p, p]


def models(which="fast"):
    import xgboost as xgb, lightgbm as lgb
    fast = {
        "LR": (LogisticRegression(C=1.0, max_iter=3000), True),
        "HGB": (HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, early_stopping=True, validation_fraction=0.15, random_state=SEED), False),
        "LGBM": (lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=30, random_state=SEED, verbose=-1, n_jobs=2), False),
    }
    full = dict(fast)
    full.update({
        "LR_L1": (LogisticRegression(C=0.3, penalty="l1", solver="liblinear", max_iter=3000), True),
        "RF": (RandomForestClassifier(n_estimators=400, min_samples_leaf=5, max_features="sqrt", n_jobs=2, random_state=SEED), False),
        "ET": (ExtraTreesClassifier(n_estimators=400, min_samples_leaf=5, max_features="sqrt", n_jobs=2, random_state=SEED), False),
        "XGB": (xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, n_jobs=2, random_state=SEED, eval_metric="logloss"), False),
        "SVM_RBF": (SubsampleSVC(n_max=5000), True),
        "MLP": (MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True, max_iter=300, random_state=SEED), True),
        "kNN": (KNeighborsClassifier(n_neighbors=75, weights="distance", n_jobs=2), True),
        "NB": (GaussianNB(), True),
        "LDA": (LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), True),
        "KMeans": (KMeansClassifier(k=25), True),
    })
    return fast if which == "fast" else full


def cv_eval(X, y, model, scale, n_splits=5, seed=SEED, return_oof=False):
    y = np.asarray(y).astype(int)
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y)); fold_auc = []
    for tr, te in skf.split(X, y):
        pre = preprocessor(X.iloc[tr], scale=scale)
        Xtr = pre.fit_transform(X.iloc[tr]); Xte = pre.transform(X.iloc[te])
        m = clone(model).fit(Xtr, y[tr])
        p = m.predict_proba(Xte)[:, 1]; oof[te] = p; fold_auc.append(roc_auc_score(y[te], p))
    res = {"auc": roc_auc_score(y, oof), "auc_fold_sd": float(np.std(fold_auc)), "ap": average_precision_score(y, oof),
           "n": len(y), "pos": int(y.sum()), "base": float(y.mean()), "p": X.shape[1]}
    return (res, oof) if return_oof else res


def bootstrap_auc_ci(y, p, B=1000, seed=SEED):
    rng = np.random.RandomState(seed); y = np.asarray(y); p = np.asarray(p); a = []
    for _ in range(B):
        i = rng.randint(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        a.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
