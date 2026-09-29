#!/usr/bin/env bash
# One-time environment setup. Run from the repo root:  bash setup.sh
set -e
PY=${PYTHON:-python3.12}
command -v "$PY" >/dev/null || { echo "python3.12 not found. Install with: brew install python@3.12"; exit 1; }

"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pip freeze > requirements-lock.txt

# Make the package importable even if editable-install registration is skipped (macOS quirk)
echo 'export PYTHONPATH="$VIRTUAL_ENV/../src"' >> .venv/bin/activate

git config core.hooksPath .githooks 2>/dev/null || true
python -m ipykernel install --user --name entrep --display-name "Python (entrep)"

echo
echo "Done. Exact versions recorded in requirements-lock.txt (commit it)."
echo "Now place the data files:"
echo "  data/raw/Base_de_respuestas_80_aniversario_QS.xlsx"
echo "  data/processed/Base80_Clean_PreGrad_Audited.xlsx"
