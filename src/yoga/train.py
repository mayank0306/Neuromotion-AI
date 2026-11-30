"""
Train and evaluate Random Forest, standardized Logistic Regression, and
Majority-Class baseline on Kaggle Yoga 5-Class joint-angle features.

Prints a complete, demo-ready report to the terminal, saves metrics to
results/yoga_metrics.csv, and saves a confusion matrix plot to
results/yoga_confusion_matrix.png.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.yoga.extract_pose import IMAGE_EXTENSIONS
from src.yoga.features import compute_yoga_angles


DISPLAY_NAMES: Dict[str, str] = {
    "majority": "Majority baseline",
    "logreg": "Logistic Regression",
    "random_forest": "Random Forest",
}


def _section_header(title: str, demo: bool = False) -> None:
    """Print a clean aligned section header, with an optional short pause in demo mode."""
    if demo:
        time.sleep(0.8)
    bar = "=" * 72
    print(f"\n{bar}\n  {title}\n{bar}")


def _find_source_image(images_dir: Path, label: str, stem: str) -> Optional[Path]:
    """Locate the original image file matching a cached .npz stem."""
    class_dir = images_dir / label
    if not class_dir.exists():
        return None
    for ext in IMAGE_EXTENSIONS:
        candidate = class_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
        candidate_upper = class_dir / f"{stem}{ext.upper()}"
        if candidate_upper.exists():
            return candidate_upper
    return None


def find_duplicate_groups(
    image_paths: Sequence[Optional[Path]],
    hamming_threshold: int = 6,
) -> Tuple[np.ndarray, int, int]:
    """
    Detect near-duplicate images (including horizontal flips) using pHash.

    Args:
        image_paths: Sequence of paths to original images.
        hamming_threshold: Max Hamming distance between 64-bit pHashes to treat
            two images as near-duplicates.

    Returns:
        Tuple of (group_ids, num_dup_groups, num_dup_images).
    """
    n = len(image_paths)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    hashes: List[Optional[Tuple[int, int]]] = []
    for p in image_paths:
        if p is None or not p.exists():
            hashes.append(None)
            continue
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            h_orig = int(str(imagehash.phash(rgb)), 16)
            h_flip = int(str(imagehash.phash(ImageOps.mirror(rgb))), 16)
            hashes.append((h_orig, h_flip))

    for i in range(n):
        hi = hashes[i]
        if hi is None:
            continue
        for j in range(i + 1, n):
            hj = hashes[j]
            if hj is None:
                continue
            d_orig = (hi[0] ^ hj[0]).bit_count()
            d_flip = (hi[0] ^ hj[1]).bit_count()
            if min(d_orig, d_flip) <= hamming_threshold:
                union(i, j)

    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    counts = Counter(roots.tolist())
    dup_roots = {r for r, c in counts.items() if c >= 2}
    num_dup_groups = len(dup_roots)
    num_dup_images = sum(counts[r] for r in dup_roots)

    return roots, num_dup_groups, num_dup_images


def load_yoga_dataset(
    landmarks_dir: Path,
    images_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[Optional[Path]], Dict[str, int], Dict[str, int]]:
    """
    Load detected yoga .npz samples and compute shared joint-angle features.

    Returns:
        Tuple of (X, y, angle_names, image_paths, kept_per_class, dropped_per_class).
    """
    features: List[np.ndarray] = []
    labels: List[str] = []
    image_paths: List[Optional[Path]] = []
    dropped_per_class: Dict[str, int] = defaultdict(int)
    kept_per_class: Dict[str, int] = defaultdict(int)
    angle_names: List[str] = []

    for npz_path in sorted(landmarks_dir.rglob("*.npz")):
        with np.load(npz_path) as data:
            label = str(data["label"])
            detected = bool(data["detected"])
            if not detected:
                dropped_per_class[label] += 1
                continue

            world_lms = data["world_landmarks"].astype(np.float32)
            if not np.any(np.isfinite(world_lms)):
                dropped_per_class[label] += 1
                continue

        ang_vec, angle_names = compute_yoga_angles(world_lms)
        features.append(ang_vec)
        labels.append(label)
        image_paths.append(_find_source_image(images_dir, label, npz_path.stem))
        kept_per_class[label] += 1

    if not features:
        raise RuntimeError(f"No detected yoga samples found in {landmarks_dir}")

    X = np.stack(features, axis=0).astype(np.float32)
    y = np.array(labels)
    return X, y, angle_names, image_paths, dict(kept_per_class), dict(dropped_per_class)


def _make_model(name: str, seed: int) -> Any:
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    if name == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(f"Unknown model: {name}")


def _print_confusion_matrix_grid(cm: np.ndarray, classes: Sequence[str]) -> None:
    """Print a labeled text confusion matrix grid (rows=true, cols=predicted)."""
    col_w = max(10, max(len(c) for c in classes) + 2)
    corner = "True \\ Pred"
    header = f"{corner:<{col_w}}" + "".join(f"{c:>{col_w}}" for c in classes)
    print(header)
    print("-" * len(header))
    for i, cls in enumerate(classes):
        row_str = f"{cls:<{col_w}}" + "".join(f"{int(cm[i, j]):>{col_w}d}" for j in range(len(classes)))
        print(row_str)


def _save_confusion_matrix_png(
    cm: np.ndarray,
    classes: Sequence[str],
    model_title: str,
    out_path: Path,
) -> None:
    """Save confusion matrix heatmap PNG for presentation slides."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True Pose",
        xlabel="Predicted Pose",
        title=f"Yoga 5-Class Confusion Matrix ({model_title})",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def evaluate_yoga_models(
    landmarks_dir: Path = Path("datasets/kaggle_yoga/landmarks"),
    images_dir: Path = Path("datasets/kaggle_yoga/images"),
    output_dir: Path = Path("results"),
    n_splits: int = 5,
    phash_threshold: int = 6,
    seed: int = 42,
    demo: bool = False,
) -> pd.DataFrame:
    """
    Evaluate Random Forest, standardized Logistic Regression, and Majority-Class
    baseline using 5-fold StratifiedGroupKFold (or StratifiedKFold if no duplicates).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    X, y, angle_names, image_paths, kept_per_class, dropped_per_class = load_yoga_dataset(
        landmarks_dir, images_dir
    )
    classes = sorted(set(y.tolist()))

    # 1. Dataset Summary
    _section_header("1. DATASET SUMMARY", demo=demo)
    print(f"{'Class':<12} {'Total':>8} {'Dropped (No Pose)':>19} {'Final Kept':>12}")
    print("-" * 55)
    total_all = 0
    dropped_all = 0
    kept_all = 0
    for cls in classes:
        k = kept_per_class.get(cls, 0)
        d = dropped_per_class.get(cls, 0)
        t = k + d
        total_all += t
        dropped_all += d
        kept_all += k
        print(f"{cls:<12} {t:>8d} {d:>19d} {k:>12d}")
    print("-" * 55)
    print(f"{'TOTAL':<12} {total_all:>8d} {dropped_all:>19d} {kept_all:>12d}")

    # 2. Duplicate Check
    _section_header("2. NEAR-DUPLICATE CHECK (pHash + Horizontal Flip)", demo=demo)
    group_ids, num_dup_groups, num_dup_images = find_duplicate_groups(
        image_paths, hamming_threshold=phash_threshold
    )
    print(f"pHash Hamming threshold : <= {phash_threshold} bits")
    print(f"Duplicate groups found  : {num_dup_groups} (groups with >= 2 images)")
    print(f"Images in dup groups    : {num_dup_images} / {len(y)}")

    # 3. Cross-Validation Setup
    _section_header("3. CROSS-VALIDATION SETUP", demo=demo)
    if num_dup_groups > 0:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y, groups=group_ids))
        cv_type = "StratifiedGroupKFold (duplicate groups kept together)"
    else:
        print("No near-duplicates found; falling back to StratifiedKFold.")
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y))
        cv_type = "StratifiedKFold"

    print(f"CV Type                 : {cv_type}")
    print(f"Number of Folds         : {n_splits} (random seed = {seed})")
    print("Subject Independence    : Split is NOT subject-independent (dataset has no person IDs)")

    # Run models (exact same logic and order)
    metric_rows: List[Dict[str, Any]] = []
    model_details: Dict[str, Dict[str, Any]] = {}
    rf_fold_importances: List[np.ndarray] = []

    for model_name in ("majority", "logreg", "random_forest"):
        fold_accs: List[float] = []
        fold_f1s: List[float] = []
        all_true: List[str] = []
        all_pred: List[str] = []

        for train_idx, test_idx in splits:
            clf = _make_model(model_name, seed=seed)
            clf.fit(X[train_idx], y[train_idx])
            preds = clf.predict(X[test_idx])

            fold_accs.append(float(accuracy_score(y[test_idx], preds)))
            fold_f1s.append(float(f1_score(y[test_idx], preds, average="macro", zero_division=0)))
            all_true.extend(y[test_idx].tolist())
            all_pred.extend(preds.tolist())

            if model_name == "random_forest":
                rf_fold_importances.append(clf.feature_importances_)

        cm = confusion_matrix(all_true, all_pred, labels=classes)
        report = classification_report(
            all_true, all_pred, labels=classes, output_dict=True, zero_division=0
        )

        row: Dict[str, Any] = {
            "model": model_name,
            "split_strategy": f"{cv_type} ({n_splits} folds)",
            "n_samples": len(y),
            "n_folds": n_splits,
            "accuracy_mean": float(np.mean(fold_accs)),
            "accuracy_std": float(np.std(fold_accs)),
            "macro_f1_mean": float(np.mean(fold_f1s)),
            "macro_f1_std": float(np.std(fold_f1s)),
        }
        for cls in classes:
            row[f"{cls}_f1"] = float(report[cls]["f1-score"])
            row[f"{cls}_precision"] = float(report[cls]["precision"])
            row[f"{cls}_recall"] = float(report[cls]["recall"])
        metric_rows.append(row)
        model_details[model_name] = {
            "row": row,
            "fold_accs": fold_accs,
            "cm": cm,
        }

    # Determine best model by mean accuracy
    best_model_key = max(
        ("majority", "logreg", "random_forest"),
        key=lambda m: model_details[m]["row"]["accuracy_mean"],
    )
    best_info = model_details[best_model_key]
    best_row = best_info["row"]
    best_display = DISPLAY_NAMES[best_model_key]

    # 4. Results Table
    _section_header("4. MODEL COMPARISON RESULTS (5-FOLD CV)", demo=demo)
    print(f"{'Model':<22} {'Accuracy (Mean ± Std)':>24} {'Macro F1 (Mean ± Std)':>24}")
    print("-" * 72)
    for model_name in ("majority", "logreg", "random_forest"):
        r = model_details[model_name]["row"]
        acc_str = f"{r['accuracy_mean'] * 100:5.1f}% ± {r['accuracy_std'] * 100:4.1f}%"
        f1_str = f"{r['macro_f1_mean'] * 100:5.1f}% ± {r['macro_f1_std'] * 100:4.1f}%"
        print(f"{DISPLAY_NAMES[model_name]:<22} {acc_str:>24} {f1_str:>24}")

    # 5. Per-Fold Accuracy for Best Model
    _section_header(f"5. PER-FOLD ACCURACY ({best_display})", demo=demo)
    for fold_idx, acc in enumerate(best_info["fold_accs"], start=1):
        print(f"  Fold {fold_idx}: {acc * 100:5.1f}%")

    # 6. Confusion Matrix (Text Grid + PNG)
    _section_header(f"6. CONFUSION MATRIX ({best_display}, Pooled 5-Fold)", demo=demo)
    _print_confusion_matrix_grid(best_info["cm"], classes)
    cm_png_path = output_dir / "yoga_confusion_matrix.png"
    _save_confusion_matrix_png(best_info["cm"], classes, best_display, cm_png_path)
    print(f"\nSaved confusion matrix plot -> {cm_png_path}")

    # 7. Per-Class Precision, Recall, F1
    _section_header(f"7. PER-CLASS METRICS ({best_display})", demo=demo)
    print(f"{'Class':<12} {'Precision':>12} {'Recall':>12} {'F1-Score':>12} {'Support':>10}")
    print("-" * 60)
    for cls in classes:
        p = best_row[f"{cls}_precision"]
        rec = best_row[f"{cls}_recall"]
        f1 = best_row[f"{cls}_f1"]
        sup = kept_per_class.get(cls, 0)
        print(f"{cls:<12} {p:>12.3f} {rec:>12.3f} {f1:>12.3f} {sup:>10d}")

    # 8. Top 10 Feature Importances (Text Bar Chart)
    _section_header("8. TOP 10 FEATURE IMPORTANCES (Random Forest Mean)", demo=demo)
    mean_imp = np.mean(np.stack(rf_fold_importances, axis=0), axis=0)
    top_idx = np.argsort(mean_imp)[::-1][:10]
    max_imp = float(mean_imp[top_idx[0]]) if len(top_idx) > 0 else 1.0
    bar_width = 30
    for rank, idx in enumerate(top_idx, start=1):
        imp_val = float(mean_imp[idx])
        filled = int(round((imp_val / max_imp) * bar_width)) if max_imp > 0 else 0
        bar = "█" * filled + "░" * (bar_width - filled)
        print(f"  {rank:2d}. {angle_names[idx]:<18} {bar} {imp_val:.4f}")

    # Save CSV
    metrics_df = pd.DataFrame(metric_rows)
    out_csv = output_dir / "yoga_metrics.csv"
    metrics_df.to_csv(out_csv, index=False)
    print(f"\nSaved CSV metrics -> {out_csv}")

    if demo:
        time.sleep(0.8)
        print(
            f"\n>>> Best model: {best_display}, "
            f"accuracy {best_row['accuracy_mean'] * 100:.1f}% ± {best_row['accuracy_std'] * 100:.1f}%"
        )

    return metrics_df


def main() -> None:
    """CLI entry point for Kaggle Yoga 5-Class training and evaluation."""
    parser = argparse.ArgumentParser(description="Train and evaluate Yoga 5-Class models.")
    parser.add_argument(
        "--landmarks-dir",
        type=Path,
        default=Path("datasets/kaggle_yoga/landmarks"),
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("datasets/kaggle_yoga/images"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--phash-threshold", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Add short pauses between sections and print a final one-line summary.",
    )
    args = parser.parse_args()

    evaluate_yoga_models(
        landmarks_dir=args.landmarks_dir,
        images_dir=args.images_dir,
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        phash_threshold=args.phash_threshold,
        seed=args.seed,
        demo=args.demo,
    )


if __name__ == "__main__":
    main()
