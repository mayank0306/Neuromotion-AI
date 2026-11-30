"""
LEGACY ENTRY POINT (unused by the current Phase 1 REHAB24-6 / Yoga pipelines).

Do not use this script for Phase 1 training. Use the active pipelines instead:
  1. Extract REHAB24-6 landmarks:
     PYTHONPATH=. /Users/mayank/miniconda3/envs/neuro/bin/python -m src.data.extract_landmarks
  2. Run REHAB24-6 baseline LOPO evaluation & demo:
     PYTHONPATH=. /Users/mayank/miniconda3/envs/neuro/bin/python -m src.models.baseline --demo
  3. Run supporting Yoga 5-Class training & demo:
     PYTHONPATH=. /Users/mayank/miniconda3/envs/neuro/bin/python -m src.yoga.train --demo

Note: REHAB24-6 is the primary dataset, KIMORE is planned, and UI-PRMD was not used
(its download was not accessible).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure backend is on PYTHONPATH
repo_root = Path(__file__).resolve().parent.parent
backend_dir = repo_root / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.ai_models.ml_pipelines.rehab_assessment_train import train_rehab_assessment_model
from app.ai_models.ml_pipelines.yoga_classifier_train import train_yoga_classifier_model


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroMotion Legacy Model Training Pipeline")
    parser.add_argument(
        "--model",
        choices=["rehab", "yoga", "all"],
        default="all",
        help="Which legacy model to train: 'rehab', 'yoga', or 'all'",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--config", type=Path, default=None, help="Optional config path")
    args = parser.parse_args()

    print("NOTE: ai-models/train.py is a legacy entry point. Use `src.models.baseline` and `src.yoga.train` for Phase 1.")
    print(f"Starting legacy training run for model: {args.model}")

    if args.model in ("rehab", "all"):
        print("Training legacy Rehab Movement Quality Assessment Model (REHAB24-6 primary; KIMORE planned; UI-PRMD not used)...")
        rehab_res = train_rehab_assessment_model(epochs=args.epochs)
        print("Rehab model training complete:", rehab_res)

    if args.model in ("yoga", "all"):
        print("Training legacy Yoga Classifier Model (Kaggle Yoga 5-Class)...")
        yoga_res = train_yoga_classifier_model(epochs=args.epochs)
        print("Yoga classifier training complete:", yoga_res)

    print("All configured models trained and artifacts persisted successfully.")


if __name__ == "__main__":
    main()
