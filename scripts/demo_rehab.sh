#!/usr/bin/env bash
set -euo pipefail

# NeuroMotion Rehab Movement Quality Assessment — Live Demo Script
PYTHON="/Users/mayank/miniconda3/envs/neuro/bin/python"

# 1. Run per-exercise LOPO evaluation (cached features) and save demo models
PYTHONPATH=. "$PYTHON" -m src.models.baseline --demo

# 2. Assess a random repetition from REHAB24-6 with quality score & joint explanations
PYTHONPATH=. "$PYTHON" -m src.models.rehab_predict_demo --random

# 3. Side-by-side comparison of one known-correct vs. one known-incorrect repetition
PYTHONPATH=. "$PYTHON" -m src.models.rehab_predict_demo --compare
