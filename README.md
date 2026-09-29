# Predicting Realized Entrepreneurship from Pre-Graduation Academic Trajectories

PhD manuscript repository — Tecnológico de Monterrey.
Target venue: *Cogent Education* (Taylor & Francis).

## Data policy

**Survey data are never committed.** The 80th Anniversary Alumni Survey is covered
by institutional ethics approval and a restricted-access data availability statement.
`.gitignore` excludes all spreadsheet and pickle formats, and a pre-commit hook
(`.githooks/pre-commit`, enabled by `setup.sh`) blocks any commit that stages them.
Only aggregate result tables (`results/`) and figures are tracked.

Place the data locally at:

    data/raw/Base_de_respuestas_80_aniversario_QS.xlsx
    data/processed/Base80_Clean_PreGrad_Audited.xlsx

(The first read of the raw workbook writes a pickle cache next to it; it is gitignored.)

## Setup (macOS, Python 3.12)

    bash setup.sh
    source .venv/bin/activate

## Reproducing everything

    bash run_all.sh          # ~45-60 min; writes results/ and figures/

or script by script:

| Script | Question | Output |
|---|---|---|
| `01_column_probe.py` | single-feature AUC of all 226 columns by audit class | `results/column_probe.csv` |
| `02_clean_models.py` | all levels, ever founded, default settings (original check) | `results/clean_models_*.csv` |
| `03_contamination_gradient.py` | **RQ3** clean vs contaminated tiers, incl. free-text tier | `results/contamination_gradient_<tag>.csv` |
| `04_nested_cv.py` | **RQ1** per-model nested CV; `--horizon 0/5`, `--population all` for secondary outcomes | `results/nested_cv_summary_<tag>.csv`, `results/nested/<tag>/` |
| `05_shap.py` | **RQ2** SHAP importance and direction, LR and HGB | `results/shap/` |
| `06_robustness.py` | within-decade AUC, pre-graduation founders, missing-year bounds, no-exposure model | `results/robustness_*.csv` |
| `07_feature_search.py` | 255 block combinations + engineered features + interactions on a holdout | `results/feature_search/` |
| `08_figures.py` | manuscript figures | `figures/fig1..fig5` |
| `09_results_summary.py` | compiles all tables into a fact sheet | `results/RESULTS.md` |

Primary analysis: undergraduates (`--population undergrad`), founded within 10 years of
graduation (`--horizon 10`). Both are the defaults. Tags: `undergrad_h10`, `undergrad_h5`,
`undergrad_hever`, `all_h10`.

All splits and estimators are seeded (`src/entrep/config.py`); reruns reproduce exactly
(tree ensembles can differ in the 4th decimal across machines).

## Leakage safeguards

Every data-dependent step — imputation, rare-category grouping, one-hot encoding, scaling,
text scoring — is fitted inside each CV fold. Hyperparameters are tuned inside the outer
training fold (nested CV). Founding years (Q27) define the outcome and never enter the
predictors. The rare-category rule (n < 30 → OTHER) is learned from training rows only.

## Layout

    src/entrep/        config, data, outcomes, preprocessing, models, evaluation, tiers, text
    scripts/           numbered analysis entry points (01-09)
    results/           aggregate outputs (tracked) — start with results/RESULTS.md
    figures/           manuscript figures (tracked)
    paper/             LaTeX manuscript (interact class, apacite)
    data/              local only — never committed
