#!/bin/bash
cd /home/claude/paper2
until ! pgrep -f 21_nested_cv.py >/dev/null; do sleep 20; done
python3 earnings/22_transfer_sensitivity.py > earnings/results/transfer_sensitivity.log 2>&1
python3 earnings/23_shap_fairness.py > earnings/results/shap_fairness.log 2>&1
echo DONE > earnings/results/done.txt
