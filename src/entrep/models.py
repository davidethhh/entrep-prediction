"""Model zoo and baselines. `scale` = whether numeric inputs need standardising."""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .config import N_TREES, SEED


def build_models(n_trees=N_TREES):
    return {
        "logistic_regression": (LogisticRegression(max_iter=3000, random_state=SEED), True),
        "random_forest": (RandomForestClassifier(
            n_estimators=n_trees, min_samples_leaf=5, max_features="sqrt",
            n_jobs=-1, random_state=SEED), False),
        "hist_gradient_boosting": (HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.1, random_state=SEED), False),
    }


def build_baselines():
    """majority = floor. exposure_only = Graduation_Year alone (time at risk).
    The full model must clear exposure_only for pre-graduation info to matter."""
    return {
        "majority": (DummyClassifier(strategy="most_frequent"), [], False),
        "exposure_only": (LogisticRegression(max_iter=3000, random_state=SEED),
                          ["Graduation_Year"], True),
        "exposure_plus_age": (LogisticRegression(max_iter=3000, random_state=SEED),
                              ["Graduation_Year", "Age"], True),
    }
