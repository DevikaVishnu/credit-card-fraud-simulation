#!/usr/bin/env bash
# Runs the whole pipeline: generate data -> classify -> experiments -> plots.
# Uses .venv if it exists, otherwise python3/jupyter on your PATH.
set -e
cd "$(dirname "$0")"
BIN=""; PY=python3
[ -d .venv ] && BIN="$PWD/.venv/bin/" && PY="${BIN}python"
NB="${BIN}jupyter nbconvert --to notebook --execute --inplace --log-level=ERROR"

cd simulation
$PY generate_data.py
$PY classifier.py
$PY experiments.py
$NB input_data.ipynb
$NB experiment_plots.ipynb
echo "Done: results in simulation/data/, figures in graphics/"
