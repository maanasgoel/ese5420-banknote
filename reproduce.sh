#!/usr/bin/env bash
# Rerun every number, table, figure and the paper from scratch (about 25 minutes on 8 cores).
# Seeds are fixed (SEED = 5420 in src/common.py), so a rerun must give identical numbers.
# Usage:  bash reproduce.sh            then   git diff --stat results/   (expect no changes)
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; }
PY=.venv/bin/python
cd src
$PY baseline.py > /dev/null
$PY learning_curves.py
$PY neighbour_check.py > /dev/null
$PY analyse.py > ../results/analyse_log.txt
# test_eval.py is deliberately NOT rerun: the test set is scored once. To confirm the
# stored test results, run it by hand and check that results/test_eval.json is unchanged
# apart from its timestamp.
$PY make_figure.py
$PY make_paper_figures.py
$PY make_slide_figures.py
$PY make_tables.py
cd ../paper && tectonic -X compile main.tex
cd ../video && tectonic -X compile slides.tex
echo "Done. Check: git diff --stat results/ paper/tables/"
