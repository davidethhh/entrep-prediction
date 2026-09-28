"""Fold-internal preprocessing. Nothing here is ever fitted on the full data."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import RARE_MIN_COUNT


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Collapse categories with < min_count TRAINING rows into 'OTHER'.
    Fitted per fold, so the test fold never influences the vocabulary."""

    def __init__(self, min_count=RARE_MIN_COUNT):
        self.min_count = min_count

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.keep_ = {}
        for col in X.columns:
            counts = X[col].astype("object").value_counts(dropna=True)
            self.keep_[col] = set(counts[counts >= self.min_count].index)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for col in X.columns:
            mask = X[col].isin(self.keep_.get(col, set())) | X[col].isna()
            X.loc[~mask, col] = "OTHER"
        return X.astype("object")

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor(numeric, categorical, scale_numeric):
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("rare", RareCategoryGrouper()),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=1, sparse_output=False)),
    ]
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline(num_steps), list(numeric)))
    if categorical:
        transformers.append(("cat", Pipeline(cat_steps), list(categorical)))
    return ColumnTransformer(transformers, remainder="drop")
