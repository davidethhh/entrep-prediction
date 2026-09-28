# Predicting Realized Entrepreneurship from Pre-Graduation Academic Trajectories

PhD manuscript repository — Tecnológico de Monterrey.
Target venue: *Cogent Education* (Taylor & Francis).

## Data policy

**Survey data are never committed.** The 80th Anniversary Alumni Survey is covered
by institutional ethics approval and a restricted-access data availability statement.
`.gitignore` excludes all spreadsheet and pickle formats, and a pre-commit hook
(`.githooks/pre-commit`, enabled by `setup.sh`) blocks any commit that stages them.
Only aggregate result tables (`results/*.csv`) are tracked.

Place the data locally at:

    data/raw/Base_de_respuestas_80_aniversario_QS.xlsx
    data/processed/Base80_Clean_PreGrad_Audited.xlsx

## Setup (macOS, Python 3.12)

    bash setup.sh
    source .venv/bin/activate

## Reproducing the analyses

    python scripts/01_column_probe.py           # single-feature AUC, all 226 columns
    python scripts/02_clean_models.py           # RQ1: audited predictors, baselines + models
    python scripts/03_contamination_gradient.py # RQ3: clean-vs-contaminated tiers
    python scripts/04_nested_cv.py --model lr   # RQ1: per-model nested CV (lr, svm, mlp, rf, hgb, exposure_only)
    python scripts/04_nested_cv.py --summarise  # per-model table -> results/nested_cv_summary.csv

Primary outcome (script 04 default): undergraduates, founded within 10 years of
graduation (`--population undergrad --horizon 10`). Use `--horizon 0` for "ever founded".
SVM is slow (~80 s per fold); run it fold by fold with `--fold 0` ... `--fold 4` if needed.

Quick check (1 repeat, 100 trees): `python scripts/02_clean_models.py --repeats 1 --trees 100`

All splits and estimators are seeded (`src/entrep/config.py`); reruns reproduce exactly.

## Leakage safeguards

Every data-dependent step — imputation, rare-category grouping, one-hot encoding,
scaling — is fitted inside each CV fold via `sklearn.pipeline.Pipeline`.
The rare-category rule (n < 30 → OTHER) is learned from training rows only.

## Layout

    src/entrep/        config, data loading, preprocessing, models, evaluation, tiers
    scripts/           numbered analysis entry points
    results/           aggregate outputs (tracked)
    figures/           plots for the manuscript
    paper/             LaTeX manuscript (interact class, apacite)
    data/              local only — never committed
