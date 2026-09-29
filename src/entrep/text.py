"""Fold-internal text scoring for the free-text tier (Q50).

A TF-IDF + logistic model is fitted on the TRAINING rows of each outer fold.
Its score for the training rows themselves comes from an inner cross-fit, so
the downstream model never sees in-sample text predictions (which would
overstate the text's value)."""
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

# Vocabulary that restates the outcome in prose; removable for the stripped variant.
OUTCOME_WORDS = re.compile(
    r"\b(empres\w*|emprend\w*|negoci\w*|compan[iy]\w*|fund[aeo]\w*|start-?ups?|socios?|"
    r"duen[oa]s?|propi[oa]s?|independ\w*|autoemple\w*)\b")


def normalise(s) -> str:
    s = unicodedata.normalize("NFKD", str(s).lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def strip_outcome_words(s: str) -> str:
    return OUTCOME_WORDS.sub(" ", s)


def _model():
    return (TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=30000, sublinear_tf=True),
            LogisticRegression(C=1.0, max_iter=3000))


def text_scores(train_text, train_y, test_text, seed, inner_folds=5):
    """Return (score_train, score_test). score_train is inner out-of-fold."""
    train_text = np.asarray(train_text, dtype=object)
    train_y = np.asarray(train_y)
    inner = np.zeros(len(train_text))
    for itr, ite in StratifiedKFold(inner_folds, shuffle=True, random_state=seed + 1).split(train_text, train_y):
        v, m = _model()
        m.fit(v.fit_transform(train_text[itr]), train_y[itr])
        inner[ite] = m.predict_proba(v.transform(train_text[ite]))[:, 1]
    v, m = _model()
    m.fit(v.fit_transform(train_text), train_y)
    outer = m.predict_proba(v.transform(np.asarray(test_text, dtype=object)))[:, 1]
    return inner, outer
