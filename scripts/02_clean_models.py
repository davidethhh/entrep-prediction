"""Baselines and default-setting models on the audited predictors, all
respondents, 'ever founded' outcome. This is the original all-levels check;
the paper's primary analysis is script 04 (undergraduates, 10-year outcome)."""
import argparse
import json
import warnings

import pandas as pd

from entrep import config as C
from entrep.data import load_audited
from entrep.evaluation import evaluate, summarise
from entrep.models import build_baselines, build_models
from entrep.preprocessing import build_preprocessor

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audited", default=C.DATA_AUDITED)
    ap.add_argument("--repeats", type=int, default=C.N_REPEATS)
    ap.add_argument("--trees", type=int, default=C.N_TREES)
    a = ap.parse_args()

    df = load_audited(a.audited)
    X, y = df[C.NUMERIC + C.CATEGORICAL], df[C.TARGET]
    print(f"{len(df):,} rows | base rate {y.mean():.4f}")

    results, folds_all = [], []
    for name, (est, num, sc) in build_baselines().items():
        prep = build_preprocessor(num or C.NUMERIC, [] if num else C.CATEGORICAL, sc)
        f = evaluate(est, prep, X, y, n_repeats=a.repeats)
        results.append(summarise(f, name)); folds_all.append(f.assign(model=name))
        print(f"{name:24s} AUC {results[-1]['roc_auc_mean']:.4f} (sd {results[-1]['roc_auc_sd']:.4f})")

    for name, (est, sc) in build_models(a.trees).items():
        prep = build_preprocessor(C.NUMERIC, C.CATEGORICAL, sc)
        f = evaluate(est, prep, X, y, n_repeats=a.repeats)
        results.append(summarise(f, name)); folds_all.append(f.assign(model=name))
        print(f"{name:24s} AUC {results[-1]['roc_auc_mean']:.4f} (sd {results[-1]['roc_auc_sd']:.4f})")

    C.RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(C.RESULTS / "clean_models_summary.csv", index=False)
    pd.concat(folds_all).to_csv(C.RESULTS / "clean_models_per_fold.csv", index=False)
    json.dump({"seed": C.SEED, "folds": C.N_FOLDS, "repeats": a.repeats, "trees": a.trees,
               "rare_min_count": C.RARE_MIN_COUNT},
              open(C.RESULTS / "clean_models_config.json", "w"), indent=2)


if __name__ == "__main__":
    main()
