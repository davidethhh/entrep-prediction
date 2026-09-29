#!/usr/bin/env bash
# Reproduce every result in results/ and every figure in figures/.
# Run from the repo root with the environment active:  bash run_all.sh
# Total time on an Apple Silicon Mac: roughly 45-60 minutes (SVM and the
# secondary-outcome nested CVs dominate).
set -e
export PYTHONPATH="$PWD/src"

echo "== 01 single-column probe (all 226 columns)"
python scripts/01_column_probe.py
echo "== 02 all-levels 'ever founded' check (default settings)"
python scripts/02_clean_models.py
echo "== 03 contamination gradient, primary outcome (incl. text tier)"
python scripts/03_contamination_gradient.py
echo "== 04 nested CV, primary outcome, all models"
for m in exposure_only lr mlp rf hgb svm; do python scripts/04_nested_cv.py --model $m; done
python scripts/04_nested_cv.py --summarise
echo "== 04 nested CV, secondary outcomes (SVM omitted)"
for m in exposure_only lr mlp rf hgb; do python scripts/04_nested_cv.py --model $m --horizon 5; done
python scripts/04_nested_cv.py --horizon 5 --summarise
for m in exposure_only lr mlp rf hgb; do python scripts/04_nested_cv.py --model $m --horizon 0; done
python scripts/04_nested_cv.py --horizon 0 --summarise
for m in exposure_only lr mlp rf hgb; do python scripts/04_nested_cv.py --model $m --population all; done
python scripts/04_nested_cv.py --population all --summarise
echo "== 05 SHAP"
python scripts/05_shap.py --model lr
python scripts/05_shap.py --model hgb
echo "== 06 robustness"
python scripts/06_robustness.py --part all
echo "== 07 feature search"
python scripts/07_feature_search.py --stage all
echo "== 08 figures"
python scripts/08_figures.py
echo "== 09 fact sheet"
python scripts/09_results_summary.py
echo "All done. See results/RESULTS.md"
