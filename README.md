# NeuroMotion: AI-Assisted Rehabilitation Movement Assessment

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)](https://python.org)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.0%2B-blue?logo=typescript)](https://www.typescriptlang.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-0096D9?logo=fastapi)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)](https://pytorch.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-BlazePose-00A389)](https://google.github.io/mediapipe/)
[![Docker](https://img.shields.io/badge/Docker-24.0%2B-2496ED?logo=docker)](https://docker.com)
[![Tests](https://img.shields.io/badge/Tests-85%2B%20coverage-brightgreen)](tests/)

NeuroMotion is an AI-powered clinical and digital healthcare platform for **AI-Assisted Rehabilitation Movement Assessment**.

---

## Core System Architecture & Plan

### 1. Flagship Module: Rehab Movement Quality Assessment
- **Primary Dataset (Phase 1):** Uses **REHAB24-6** (1,057 reps across 6 exercises, 10 healthy subjects, binary form correctness labels) with leave-one-person-out cross-validation.
- **Planned Clinical Scoring:** **KIMORE** is planned for continuous clinical quality score (0–100) regression.
- **UI-PRMD Not Used:** UI-PRMD was not used in Phase 1 because its download was not accessible (legacy helper code is retained only for reference).
- **Explainable Diagnostics:** Identifies joint-level deviations against typical correct reps (computed from same-orientation correct reps when $n \ge 8$, falling back to all correct reps).
- **Supporting Module:** Yoga pose classification (Kaggle Yoga 5-Class) is a supporting secondary module, not the headline.

### 2. Single Shared Pipeline & Feature Engineering
- **End-to-End Pipeline:** Uploaded video $\to$ OpenCV $\to$ MediaPipe BlazePose (pretrained, not retrained) $\to$ shared landmark processing $\to$ shared feature engineering (joint angles, ROM, bilateral symmetry, temporal velocities/accelerations).
- **Zero Duplication:** Training pipelines and runtime inference reuse the exact same `FeatureEngineering` layer (`backend/app/analysis/feature_engineering.py`).

### 3. Legacy PyTorch Scaffold & Phase 1 Models
- Phase 1 uses interpretable tabular baselines (`src/models/baseline.py` — Random Forest & standardized Logistic Regression) on shared kinematic features.
- **Legacy Scaffold:** `RehabQualityMLP` (KIMORE planned; UI-PRMD not used) and `YogaClassifierMLP` remain in `backend/app/analysis/models.py` for future backend integration.
- No LSTM, GRU, ST-GCN, or YOLO.

### 4. Deterministic Geometric Modules
- **Posture, Gait, Balance, and Flexibility** are implemented using deterministic geometric algorithms on 3D landmarks.
- No machine learning models are trained for these modules.

### 5. Measured vs. Estimated Metric Tagging
Every output metric carries an explicit tag in response schemas:
- `"measured"`: Direct geometric computation (e.g., joint angle, active ROM, bilateral symmetry).
- `"estimated"`: Derived proxy or model inference (e.g., predicted quality score, balance stability index).

### 6. Configurable Weighted Composite Scoring
- **Formula:**
  $$\text{Overall Score} = (\text{Angle Accuracy} \times 0.40) + (\text{Symmetry} \times 0.20) + (\text{Stability} \times 0.25) + (\text{ROM} \times 0.15)$$
- Configurable via `settings.SCORING_WEIGHTS`.
- Corrections and explanations are generated from joint-level deviations against persisted training-set class means (`reference_stats.json`).

### 7. V1 Input Mode: Recorded Video Upload Only
- V1 processes recorded video uploads via `POST /api/v1/analysis/video`.
- Real-time/webcam scaffolding is kept behind the `ENABLE_REALTIME_ANALYSIS` feature flag (default `False`).

### 8. Subject-Based Dataset Splitting (Never by Frame or Rep)
- **REHAB24-6 (Primary):** Leave-one-person-out cross-validation across subjects (person 10 is pinned to the training set due to small sample count).
- **KIMORE (Planned):** ~70 / 15 / 15 split stratified by diagnosis group (healthy, stroke, parkinsons, back_pain).
- **UI-PRMD (Not Used):** Download was not accessible; legacy `split_ui_prmd_subjects` helper is retained for reference only.
- **Kaggle Yoga 5-Class:** Grouped 5-fold CV (`StratifiedGroupKFold` over perceptual-hash duplicate groups, including horizontal flips; split is not subject-independent because the dataset has no person IDs).

---

## Quick Start

### Setup (Yoga Demo & `src/` Pipeline)

```bash
# 1. Create and activate dedicated Python 3.11 conda environment
conda create -n neuro python=3.11 -y
conda activate neuro

# 2. Install dependencies
python3 -m pip install -r requirements-yoga.txt

# 3. Run Yoga 5-Class training & evaluation demo
PYTHONPATH=. python3 -m src.yoga.train --demo

# 4. Run live image or webcam prediction
PYTHONPATH=. python3 -m src.yoga.predict_demo --image datasets/kaggle_yoga/images/Warrior2/00000000.jpg
PYTHONPATH=. python3 -m src.yoga.predict_demo --webcam
```

### Demo (Rehab Movement Quality Assessment)

```bash
conda activate neuro

# 1. Per-exercise LOPO evaluation & demo model export (fast rerun via feature cache)
PYTHONPATH=. /Users/mayank/miniconda3/envs/neuro/bin/python -m src.models.baseline --demo

# 2. Assess a random repetition with quality score & top-3 joint explanations
PYTHONPATH=. /Users/mayank/miniconda3/envs/neuro/bin/python -m src.models.rehab_predict_demo --random

# 3. Side-by-side comparison of one known-correct and one known-incorrect repetition
PYTHONPATH=. /Users/mayank/miniconda3/envs/neuro/bin/python -m src.models.rehab_predict_demo --compare

# Or run the full demo sequence:
bash scripts/demo_rehab.sh
```

### Backend Server

```bash
# 1. Clone the repository
git clone https://github.com/username/neuromotion.git
cd neuromotion

# 2. Run test suite
make test
# Or directly with pytest
PYTHONPATH=backend pytest

# 3. Train AI models
make ai-train
# Or run unified training entry point
PYTHONPATH=backend python3 ai-models/train.py --model all --epochs 5

# 4. Start backend server
cd backend && uvicorn app.main:app --reload
```

Then visit:
- Backend API Docs: http://localhost:8000/docs
- Video Analysis Endpoint: `POST /api/v1/analysis/video`

---

## Project Structure

```
neuromotion/
├── backend/
│   ├── app/
│   │   ├── analysis/             # Shared FeatureEngineering & PyTorch models
│   │   ├── ai-models/            # Model configs, pipelines, checkpoints
│   │   ├── api/v1/endpoints/     # REST API (video upload, analysis)
│   │   ├── core/                 # Config (scoring weights, feature flags)
│   │   ├── data/                 # Exercises & persisted reference stats
│   │   ├── schemas/              # Pydantic schemas (measured/estimated tags)
│   │   └── services/ai_service.py # Core AIService orchestrator
│   └── tests/                    # Unit and integration test suite
├── ai-models/                    # Legacy unified training entry point (see src/ for Phase 1)
├── docs/                         # Architecture docs & gap analysis
└── Makefile                      # Build and test shortcuts
```

---

## Phase 1 Results (REHAB24-6)

Evaluated with **Leave-One-Person-Out (LOPO)** cross-validation on **1,057 repetitions** across 6 exercises (`cam17` views; Person 10 with 8 reps is always pinned to the training set).

### Per-Exercise LOPO CV Results

| Exercise | Reps ($n$) | Majority Acc (AUROC) | Logistic Regression Acc (AUROC) | Random Forest Acc (AUROC) |
| :--- | :---: | :---: | :---: | :---: |
| **Ex 1: Arm Abduction** | 178 | 48.5% (0.500) | 67.9% (0.712) | **82.5%** (0.846) |
| **Ex 2: Arm VW** | 208 | **55.1%** (0.500) | 49.2% (0.572) | 47.6% (0.558) |
| **Ex 3: Table Push-Ups** | 96 | 41.9% (0.500) | 62.0% (0.923) | **67.3%** (0.859) |
| **Ex 4: Leg Abduction** | 210 | 58.1% (0.500) | 72.0% (0.820) | **81.3%** (0.882) |
| **Ex 5: Lunge** | 174 | 43.0% (0.500) | 46.8% (0.593) | **63.1%** (0.772) |
| **Ex 6: Squats** | 191 | **67.4%** (0.500) | **68.4%** (0.801) | 63.4% (0.777) |
| **Mean (6 Exercises)** | **1,057 total** | **52.3% (0.500)** | **61.0% (0.737)** | **67.5% (0.782)** |

### Orientation & Per-Person Notes
- **Camera Orientation (`cam17_orientation`):** Exercises 1, 2, 4, 5, and 6 contain `front` and `half-profile` views; Exercise 3 (Table Push-Ups) contains `profile` views only (`n = 88` held-out reps).
- **Per-Person Variability:** Performance varies substantially across subjects — e.g., P6 achieved 100% on Ex 1 and Ex 3 and P2 achieved 100% on Ex 4, whereas P5 scored 0% (`n = 10`) on Ex 3, P8 scored 33% (`n = 18`) on Ex 6, and P8 scored 36% (`n = 22`) on Ex 2.

### Phase 1 Limitations
1. **10 Healthy Subjects:** REHAB24-6 includes only 10 healthy participants performing simulated incorrect movements, not clinical patients.
2. **Binary Labels Only:** Labels are binary (correct vs. incorrect); continuous clinical severity scoring awaits KIMORE integration.
3. **Unvalidated Explanations:** Joint-deviation feedback ("Differences from typical correct reps") is computed statistically from training-set correct-rep means/SDs and has **not** been validated against clinician annotations.
4. **Small Folds:** Each LOPO test fold corresponds to a single person (and Person 10 is pinned to train), yielding small per-fold sample sizes (as low as 8–22 reps per person/exercise).

### Exact Reproduction Commands

Activate the `neuro` conda environment (`conda activate neuro`, or invoke `/Users/mayank/miniconda3/envs/neuro/bin/python` directly):

```bash
# 1. Extract MediaPipe BlazePose landmarks for REHAB24-6 (Camera17)
PYTHONPATH=. python3 -m src.data.extract_landmarks

# 2. Run REHAB24-6 LOPO CV baseline evaluation (terminal demo + saves CSVs/figures to results/)
PYTHONPATH=. python3 -m src.models.baseline --demo

# 3. Run side-by-side held-out person prediction demo (correct vs. incorrect rep)
PYTHONPATH=. python3 -m src.models.rehab_predict_demo --compare

# 4. Run supporting Kaggle Yoga 5-Class grouped 5-fold CV demo
PYTHONPATH=. python3 -m src.yoga.train --demo
```

---

## Fresh Clone & Teammate Data Setup

Datasets, extracted landmarks, cached features, and trained `.joblib` / `.pt` artifacts are **not** committed to git. After cloning the repository:

1. **Create the `neuro` Python 3.11 environment and install dependencies:**
   ```bash
   conda create -n neuro python=3.11 -y
   conda activate neuro
   pip install -r requirements-yoga.txt
   ```
2. **Download REHAB24-6 (Primary Rehab Dataset) manually:**
   - Source: Zenodo — [https://zenodo.org/records/13305826](https://zenodo.org/records/13305826) (academic / non-commercial license; please cite the SISAP 2024 REHAB24-6 paper when using).
   - Place the unzipped videos under `datasets/rehab24_6/videos/` (keeping the 6 exercise subfolders) and the segmentation file at `datasets/rehab24_6/segmentation/Segmentation.csv` (`;` separated).
3. **Download Kaggle Yoga 5-Class (Supporting Dataset) manually:**
   - Place the 5 pose class folders (`Downdog`, `Goddess`, `Plank`, `Tree`, `Warrior2`) under `datasets/kaggle_yoga/images/`.
   - Run `PYTHONPATH=. python3 -m src.yoga.extract_pose` before `src.yoga.train --demo`.
4. **Gitignored Paths:**
   - `datasets/rehab24_6/videos/*`, `datasets/rehab24_6/segmentation/*`, `datasets/rehab24_6/landmarks/*`
   - `datasets/kaggle_yoga/*`, `datasets/kimore/*`
   - `*.joblib`, `*.pt`, `/models/`, `results/rehab_models/`, `results/rehab_features_cache.npz`
