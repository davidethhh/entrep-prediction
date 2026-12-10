# Predicting Realized Entrepreneurship from Pre-Graduation Academic Trajectories

PhD manuscript repository — Tecnológico de Monterrey.
Target venue: *Cogent Education* (Taylor & Francis).
Submitted version: release [`v1.0-submission`](https://github.com/davidethhh/entrep-prediction/releases/tag/v1.0-submission).

## Data policy

**Survey data are never committed.** The 80th Anniversary Alumni Survey is covered
by the institution's data-use arrangement for institutional research (the alumni office released the de-identified responses to the authors; no ethics-committee review was required for this secondary analysis) and by a restricted-access data availability statement.
`.gitignore` excludes all spreadsheet and pickle formats, and a pre-commit hook
(`.githooks/pre-commit`, enabled by `setup.sh`) blocks any commit that stages them.
Only aggregate result tables (`results/`) and figures are tracked.

Place the data locally at:

    data/raw/Base_de_respuestas_80_aniversario_QS.xlsx
    data/processed/Base80_Clean_PreGrad_Audited.xlsx
    data/raw/Peticion_Base80_academico.xlsx     # alumni-office reply (Nov 2026): GPA, failed units, registry tables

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
| `03_contamination_gradient.py` | **RQ3** clean vs contaminated tiers (v2 tiers T1a-d, T2a/b, T2, T2+T1b, T3), pooled bootstrap, free-text tier | `results/contamination_gradient_<tag>.csv` |
| `04_nested_cv.py` | **RQ1** per-model nested CV; `--strict`, `--horizon 10/0`, `--population all` for secondary outcomes | `results/nested_cv_summary_<tag>.csv`, `results/nested/<tag>/` |
| `15_rq1_postprocess.py` | pooled AUC with paired bootstrap vs LR, Brier skill, calibration slope/intercept, subgroup AUCs | `results/rq1_table_<tag>.csv`, `calibration_<tag>.csv`, `subgroup_auc_<tag>.csv` |
| `05_shap.py` | **RQ2** cross-fitted SHAP importance and direction (LR, HGB); grouped permutation importance (LR) | `results/shap/` |
| `06_robustness.py` | within-decade AUC (ever founded), no-exposure model | `results/robustness_within_decade.csv`, `robustness_no_exposure.csv` |
| `11_strict_target.py` | strict post-graduation target; within-decade AUC for primary and strict | `results/robustness_strict_*.csv` |
| `13_windows.py` | 3/5/7/10-year and ever windows on own sample and common cohorts; cohort baselines | `results/robustness_windows.csv` |
| `14_outcome_variants.py` | seriousness variants (a)-(c), pre-graduation founders, strict; missing-year bounds, covariate comparison, multiple imputation (m = 20); interaction contrasts | `results/robustness_outcome_variants.csv`, `robustness_missing_year_*.csv`, `robustness_multiple_imputation.csv`, `robustness_interactions.csv` |
| `16_time_to_event.py` | discrete-time hazard and Cox models (lifelines), empirical hazard by year | `results/robustness_tte.csv`, `hazard_by_year*.csv` |
| `07_feature_search.py` | 255 block combinations + engineered features on a holdout | `results/feature_search/` |
| `10_academic_records.py` | **extension** administrative GPA and failed credits added to the audited set | `results/academic/` |
| `12_representativeness.py` | registry vs respondents: response rate, χ², Cramér's V | `results/representativeness*.csv` |
| `17_descriptives.py` | descriptive statistics quoted in the text | `results/descriptives.csv` |
| `08_figures.py` | manuscript figures | `figures/fig1..fig7, figS3` |
| `09_results_summary.py` | compiles all tables into a fact sheet | `results/RESULTS.md` |
| `18_update_manuscript.py` | rewrites the numeric table bodies of `paper/main.tex` from `results/` | `paper/main.tex` |
| `19_supplement.py` | builds the Supplementary Material (objects numbered S1… and grouped by the article section they support; static tables in `paper/supp_static/`; S1 audit dictionary and tiers, S2 founder-only item, S3 calibration, robustness tables, S13 interactions, S14 academic records) | `paper/supplement.tex`, `figures/figS2_*` |
| `22_reviewer_checks.py` | operating points, calibration by group, tier variants, predictor subsets, window truncation, recall-error shift, raking, no-gender operating points, skip patterns, over-response (Tables 11-12, S21-S30) | `results/fairness_operating_point.csv`, `results/robustness_*.csv` |
| `23_audit_log_and_characteristics.py` | leakage audit log with class and reason per column, participant characteristics (Table S3), numeric scalers, sample size / EPV | `results/leakage_audit_log.csv`, `results/participant_characteristics.csv`, `results/numeric_scalers.csv`, `results/sample_size.csv` |
| `24_seed_sensitivity.py` | nested cross-validation of the primary logistic regression under five other fold seeds (Table S39) | `results/seed_sensitivity_lr.csv` |
| `20_class_version.py` | builds the class version of the manuscript (historical) | `paper/main_class.tex` |

Primary analysis (manuscript v2): undergraduates (`--population undergrad`), founded within 5 years of
graduation (`--horizon 5`), cohorts graduating in 2018 or earlier, age at graduation as predictor.
Both are the defaults (`src/entrep/config.py`: `PRIMARY_HORIZON`, `NUMERIC`). Tags: `undergrad_h5`,
`undergrad_h5strict`, `undergrad_h10`, `undergrad_hever`, `all_h5`.

All splits and estimators are seeded (`src/entrep/config.py`); reruns reproduce exactly
(tree ensembles can differ in the 4th decimal across machines).

## Leakage safeguards

Every data-dependent step — imputation, rare-category grouping, one-hot encoding, scaling,
text scoring — is fitted inside each CV fold. Hyperparameters are tuned inside the outer
training fold (nested CV). Founding years (Q27) define the outcome and never enter the
predictors. The rare-category rule (n < 30 → OTHER) is learned from training rows only.

## Layout

    src/entrep/        config, data, outcomes, preprocessing, models, evaluation, tiers, text
    scripts/           numbered analysis entry points (01-24)
    results/           aggregate outputs (tracked) — start with results/RESULTS.md
    figures/           manuscript figures (tracked)
    paper/             LaTeX manuscript (interact class, apacite)
    data/              local only — never committed


## Number check (added 3 Dec 2026)

`scripts/21_check_manuscript.py` is the last step of `run_all.sh`. It reads `paper/main.tex` and
`paper/number_sources.tsv` (one row per number quoted in the Abstract, Public Interest Statement,
Discussion, Limitations and Conclusion: file, row query, column, rounding rule), recomputes each
value from `results/` and fails if the text and the file disagree, if a quoted context is no longer
found exactly once, or if a number appears in those sections without a manifest row. Numbers in the
Methods and Results prose must exist in a summary CSV up to rounding. Run it alone with
`python scripts/21_check_manuscript.py`; when you add a number to the text, add its row to the manifest.
