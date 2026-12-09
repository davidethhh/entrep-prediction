#!/usr/bin/env bash
# Reproduce every result in results/, every figure in figures/ and every numeric
# table of paper/main.tex (manuscript v2 + administrative-records extension).
# Run from the repo root with the environment active:  bash run_all.sh
# Wall time on 2 cores: roughly 8-10 hours (nested CV of HGB and SVM dominate).
set -e
export PYTHONPATH="$PWD/src"

echo "== 01 single-column probe (all 226 columns)"
python scripts/01_column_probe.py
echo "== 02 all-levels 'ever founded' check (default settings)"
python scripts/02_clean_models.py
echo "== 03 contamination gradient, primary outcome (incl. text tiers)"
python scripts/03_contamination_gradient.py
echo "== 04 nested CV, primary outcome (undergraduates, founded within 5 years), all models"
for m in exposure_only lr rf hgb mlp svm; do python scripts/04_nested_cv.py --model $m; done
python scripts/04_nested_cv.py --summarise
echo "== 04 nested CV, secondary outcomes (graduation-year baseline, LR, HGB)"
for m in exposure_only lr hgb; do python scripts/04_nested_cv.py --model $m --strict; done
python scripts/04_nested_cv.py --strict --summarise
for m in exposure_only lr hgb; do python scripts/04_nested_cv.py --model $m --horizon 10; done
python scripts/04_nested_cv.py --horizon 10 --summarise
for m in exposure_only lr hgb; do python scripts/04_nested_cv.py --model $m --horizon 0; done
python scripts/04_nested_cv.py --horizon 0 --summarise
for m in exposure_only lr hgb; do python scripts/04_nested_cv.py --model $m --population all; done
python scripts/04_nested_cv.py --population all --summarise
echo "== 15 RQ1 post-processing: pooled AUC, paired bootstrap, calibration, subgroups"
for t in undergrad_h5 undergrad_h5strict undergrad_h10 undergrad_hever all_h5; do python scripts/15_rq1_postprocess.py --tag $t; done
echo "== 05 SHAP (cross-fitted) and grouped permutation importance"
python scripts/05_shap.py --model lr
python scripts/05_shap.py --model hgb
echo "== 06 robustness: within-decade (ever founded), no-exposure model"
python scripts/06_robustness.py --part all
echo "== 11 strict post-graduation target, within-decade AUC"
python scripts/11_strict_target.py
echo "== 13 outcome windows and cohort composition"
python scripts/13_windows.py
echo "== 14 outcome variants, missing-year bounds/covariates, multiple imputation, interactions"
python scripts/14_outcome_variants.py --part all
echo "== 16 time-to-event models and empirical hazard"
python scripts/16_time_to_event.py
echo "== 07 feature search (255 block combinations, holdout)"
python scripts/07_feature_search.py --stage all
echo "== 10 administrative academic records (GPA, failed units) added to the audited set"
python scripts/10_academic_records.py
echo "== 12 registry vs respondents (response rate, representativeness)"
python scripts/12_representativeness.py
echo "== 17 descriptive statistics quoted in the text"
python scripts/17_descriptives.py
echo "== 08 figures"
python scripts/08_figures.py
echo "== 09 fact sheet"
python scripts/09_results_summary.py
echo "== 22 checks added after the simulated review (cohort-forward validation, operating points, calibration by group, gradient variants, predictor subsets, 4-year window, father occupation)"
python scripts/22_reviewer_checks.py
echo "== 18 regenerate the numeric tables of paper/main.tex from results/"
python scripts/18_update_manuscript.py
echo "== 19 supplementary material (paper/supplement.tex, figure S2)"
python scripts/19_supplement.py
echo "== 21 check that every number in the manuscript prose traces to results/ (fails the build otherwise)"
python scripts/21_check_manuscript.py
echo "All done. See results/RESULTS.md, figures/ and paper/main.tex"
