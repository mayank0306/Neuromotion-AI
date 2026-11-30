"""
Baseline per-exercise correctness classifiers for REHAB24-6.

Trains Random Forest, Standardized Logistic Regression, and a Majority-Class
baseline separately for each exercise_id using Leave-One-Person-Out (LOPO)
cross-validation (with Person 10 pinned to the training set).

Prints:
- Dataset & feature cache summary
- LOPO cross-validation setup
- Per-exercise metrics table + overall means
- Random Forest accuracy by cam17_orientation (with rep counts)
- Random Forest per-person accuracy per exercise
- Pooled confusion matrix per exercise (terminal text grid + PNGs in results/)
- Top feature importances per exercise
- Final per-exercise comparison vs. majority baseline (accuracy & AUROC)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.rehab24_dataset import Rehab24Dataset
from src.data.splits import get_person_splits
from src.features.summary import build_feature_matrix


EXERCISE_NAMES: Dict[int, str] = {
    1: "Arm Abduction",
    2: "Arm VW",
    3: "Table Push-Ups",
    4: "Leg Abduction",
    5: "Lunge",
    6: "Squats",
}


def format_exercise_label(ex_id: int) -> str:
    """Return '<id> (<name>)' for known REHAB24-6 exercises."""
    name = EXERCISE_NAMES.get(ex_id, f"Exercise {ex_id}")
    return f"{ex_id} ({name})"


def _section_header(title: str, demo: bool = False) -> None:
    """Print an aligned section header, with a short pause in --demo mode."""
    if demo:
        time.sleep(0.7)
    bar = "=" * 78
    print(f"\n{bar}\n  {title}\n{bar}")


def _make_estimator(model_name: str, seed: int) -> Any:
    """Instantiate a scikit-learn classifier by name."""
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "logreg":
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
    if model_name == "majority":
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(f"Unknown model name: {model_name}")


def _extract_feature_importances(estimator: Any) -> Optional[np.ndarray]:
    """Extract normalized feature importances from RF or absolute coefficients from LogReg."""
    if isinstance(estimator, RandomForestClassifier):
        return estimator.feature_importances_
    if isinstance(estimator, Pipeline) and "clf" in estimator.named_steps:
        clf = estimator.named_steps["clf"]
        if hasattr(clf, "coef_"):
            coef = np.abs(clf.coef_[0])
            total = float(np.sum(coef))
            return coef / total if total > 0 else coef
    return None


def load_or_extract_features(
    segmentation_csv: Path,
    landmarks_dir: Path,
    cache_path: Optional[Path] = None,
    use_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Load Rehab24Dataset and extract summary features, using a disk cache if valid.

    Returns:
        Tuple of (X, y, exercise_ids, person_ids, orientations, feature_names).
    """
    npz_count = len(list(landmarks_dir.glob("*.npz")))
    if use_cache and cache_path is not None and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if (
                "orientations" in cached
                and int(cached["npz_count"]) == npz_count
                and len(cached["X"]) > 0
            ):
                return (
                    cached["X"].astype(np.float32),
                    cached["y"].astype(np.int64),
                    cached["exercise_ids"].astype(np.int64),
                    cached["person_ids"].astype(np.int64),
                    cached["orientations"].astype(str),
                    [str(n) for n in cached["feature_names"].tolist()],
                )

    dataset = Rehab24Dataset(
        segmentation_csv=segmentation_csv,
        landmarks_dir=landmarks_dir,
    )
    if len(dataset) == 0:
        raise RuntimeError(
            f"No samples loaded from {landmarks_dir}. "
            "Extract landmarks first before running baseline training."
        )

    X, feature_names = build_feature_matrix(dataset.samples, include_subtype=True)
    y = np.array([int(s["correctness"]) for s in dataset.samples], dtype=np.int64)
    ex_ids = np.array([int(s["exercise_id"]) for s in dataset.samples], dtype=np.int64)
    p_ids = np.array([int(s["person_id"]) for s in dataset.samples], dtype=np.int64)
    orientations = np.array(
        [str(s.get("cam17_orientation", "unknown")) for s in dataset.samples],
        dtype=str,
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            X=X,
            y=y,
            exercise_ids=ex_ids,
            person_ids=p_ids,
            orientations=orientations,
            feature_names=np.array(feature_names),
            npz_count=np.int64(npz_count),
        )

    return X, y, ex_ids, p_ids, orientations, feature_names


def _save_confusion_matrices_figures(
    rf_cms: Dict[int, np.ndarray],
    output_dir: Path,
) -> None:
    """Save per-exercise confusion matrix PNGs and a combined grid figure."""
    if not rf_cms:
        return

    labels = ["Incorrect (0)", "Correct (1)"]
    ex_ids = sorted(rf_cms.keys())

    # Individual PNG per exercise
    for ex_id in ex_ids:
        cm = rf_cms[ex_id]
        fig, ax = plt.subplots(figsize=(4.5, 4.0))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=labels,
            yticklabels=labels,
            ylabel="True Label",
            xlabel="Predicted Label",
            title=f"RF Confusion Matrix — Ex {format_exercise_label(ex_id)}",
        )
        thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{int(cm[i, j])}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12,
                    fontweight="bold",
                )
        fig.tight_layout()
        fig.savefig(output_dir / f"rehab_cm_ex{ex_id}.png", dpi=180)
        plt.close(fig)

    # Combined 2x3 grid figure
    n_ex = len(ex_ids)
    cols = min(3, n_ex)
    rows = (n_ex + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.0 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, ex_id in enumerate(ex_ids):
        ax = axes_flat[idx]
        cm = rf_cms[ex_id]
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
            title=f"Ex {format_exercise_label(ex_id)}",
        )
        thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{int(cm[i, j])}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )
    for idx in range(n_ex, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Random Forest Pooled LOPO Confusion Matrices", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "rehab_confusion_matrices.png", dpi=200)
    plt.close(fig)


def _save_per_person_accuracy_figure(
    per_person_long_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save per-person RF accuracy bar chart (one panel per exercise, n on bars, majority dashed line)."""
    if per_person_long_df.empty:
        return

    ex_ids = sorted(per_person_long_df["exercise_id"].unique())
    n_ex = len(ex_ids)
    cols = min(3, n_ex)
    rows = (n_ex + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.0 * rows), sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ex_id in enumerate(ex_ids):
        ax = axes_flat[idx]
        sub = per_person_long_df[per_person_long_df["exercise_id"] == ex_id].sort_values("person_id")
        labels = [f"P{int(p)}" for p in sub["person_id"]]
        accs = sub["accuracy"].to_numpy() * 100.0
        ns = sub["n_reps"].to_numpy()

        bars = ax.bar(labels, accs, color="#3b82f6", alpha=0.88, edgecolor="#1d4ed8")
        for bar, n_val in zip(bars, ns):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(104.0, h + 2.0),
                f"n={int(n_val)}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        maj_row = metrics_df[(metrics_df["exercise_id"] == ex_id) & (metrics_df["model"] == "majority")]
        if not maj_row.empty:
            maj_pct = float(maj_row["accuracy"].iloc[0]) * 100.0
            ax.axhline(maj_pct, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Majority ({maj_pct:.1f}%)")
            ax.legend(loc="lower right", fontsize=8)

        ax.set_ylim(0, 114)
        ax.set_title(f"Ex {format_exercise_label(int(ex_id))}", fontsize=10, fontweight="bold")
        if idx % cols == 0:
            ax.set_ylabel("Accuracy (%)")
        ax.grid(axis="y", alpha=0.25)

    for idx in range(n_ex, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Random Forest Per-Person LOPO Accuracy", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "rehab_per_person_accuracy.png", dpi=200)
    plt.close(fig)


def evaluate_baseline_from_arrays(
    X_all: np.ndarray,
    y_all: np.ndarray,
    ex_ids_all: np.ndarray,
    p_ids_all: np.ndarray,
    orientations_all: np.ndarray,
    feature_names: Sequence[str],
    output_dir: Path = Path("results"),
    models: Sequence[str] = ("random_forest", "logreg", "majority"),
    seed: int = 42,
    demo: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Run per-exercise LOPO cross-validation on pre-extracted feature arrays.
    Collects orientation breakdown, per-person accuracy, and pooled RF confusion matrices.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    exercise_ids = sorted(set(ex_ids_all.tolist()))
    metric_rows: List[Dict[str, Any]] = []
    importance_rows: List[Dict[str, Any]] = []

    rf_cms: Dict[int, np.ndarray] = {}
    rf_orientation_rows: List[Dict[str, Any]] = []
    rf_person_rows: List[Dict[str, Any]] = []
    rf_person_long_rows: List[Dict[str, Any]] = []

    _section_header("2. CROSS-VALIDATION SETUP", demo=demo)
    print(f"Exercises found         : {[format_exercise_label(e) for e in exercise_ids]}")
    print(
        f"Total repetitions       : {len(y_all)} "
        f"(correct={int(np.sum(y_all == 1))}, incorrect={int(np.sum(y_all == 0))})"
    )
    print(f"CV Strategy             : Leave-One-Person-Out (grouped by person_id, seed={seed})")
    print("Subject Pinning         : Person 10 always kept in training set (never a test fold)")

    for ex_id in exercise_ids:
        mask = ex_ids_all == ex_id
        X = X_all[mask]
        y = y_all[mask]
        p_ids = p_ids_all[mask]
        orients = orientations_all[mask]

        folds = get_person_splits(p_ids.tolist(), n_folds=None, always_train_persons=(10,))

        for model_name in models:
            fold_accs: List[float] = []
            fold_f1s: List[float] = []
            fold_aurocs: List[float] = []
            fold_importances: List[np.ndarray] = []

            all_y_true: List[int] = []
            all_y_pred: List[int] = []
            all_y_prob: List[float] = []
            all_test_orients: List[str] = []
            all_test_pids: List[int] = []

            for fold in folds:
                X_train, y_train = X[fold.train_indices], y[fold.train_indices]
                X_test, y_test = X[fold.test_indices], y[fold.test_indices]

                if len(np.unique(y_train)) < 2:
                    est = DummyClassifier(strategy="most_frequent")
                else:
                    est = _make_estimator(model_name, seed=seed)

                est.fit(X_train, y_train)
                y_pred = est.predict(X_test)

                if hasattr(est, "predict_proba"):
                    probs = est.predict_proba(X_test)
                    if probs.shape[1] == 2:
                        y_prob = probs[:, 1]
                    else:
                        pos_val = int(est.classes_[0])
                        y_prob = np.full(len(X_test), float(pos_val), dtype=np.float64)
                else:
                    y_prob = y_pred.astype(np.float64)

                fold_accs.append(float(accuracy_score(y_test, y_pred)))
                fold_f1s.append(float(f1_score(y_test, y_pred, zero_division=0)))
                if len(np.unique(y_test)) == 2:
                    fold_aurocs.append(float(roc_auc_score(y_test, y_prob)))

                imp = _extract_feature_importances(est)
                if imp is not None:
                    fold_importances.append(imp)

                all_y_true.extend(y_test.tolist())
                all_y_pred.extend(y_pred.tolist())
                all_y_prob.extend(y_prob.tolist())
                all_test_orients.extend(orients[fold.test_indices].tolist())
                all_test_pids.extend(p_ids[fold.test_indices].tolist())

            cm = confusion_matrix(all_y_true, all_y_pred, labels=[0, 1])
            tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
            pooled_auroc = (
                float(roc_auc_score(all_y_true, all_y_prob))
                if len(set(all_y_true)) == 2
                else float("nan")
            )

            metric_rows.append(
                {
                    "exercise_id": ex_id,
                    "exercise_name": EXERCISE_NAMES.get(ex_id, f"Exercise {ex_id}"),
                    "model": model_name,
                    "n_reps": len(y),
                    "n_folds": len(folds),
                    "accuracy": float(np.mean(fold_accs)),
                    "accuracy_std": float(np.std(fold_accs)),
                    "f1": float(np.mean(fold_f1s)),
                    "f1_std": float(np.std(fold_f1s)),
                    "auroc": float(np.mean(fold_aurocs)) if fold_aurocs else pooled_auroc,
                    "auroc_std": float(np.std(fold_aurocs)) if fold_aurocs else 0.0,
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                }
            )

            if model_name == "random_forest":
                rf_cms[ex_id] = cm

                # Orientation breakdown
                yt_arr = np.array(all_y_true)
                yp_arr = np.array(all_y_pred)
                or_arr = np.array(all_test_orients)
                pid_arr = np.array(all_test_pids)

                orient_row: Dict[str, Any] = {
                    "exercise_id": ex_id,
                    "exercise_name": EXERCISE_NAMES.get(ex_id, f"Exercise {ex_id}"),
                }
                for orient in ("front", "half-profile", "profile"):
                    omask = or_arr == orient
                    cnt = int(np.sum(omask))
                    acc = float(np.mean(yt_arr[omask] == yp_arr[omask])) if cnt > 0 else float("nan")
                    orient_row[f"{orient}_acc"] = acc
                    orient_row[f"{orient}_n"] = cnt
                rf_orientation_rows.append(orient_row)

                # Per-person accuracy
                p_row: Dict[str, Any] = {"exercise_id": ex_id}
                for pid in sorted(set(pid_arr.tolist())):
                    pmask = pid_arr == pid
                    cnt_p = int(np.sum(pmask))
                    p_acc = float(np.mean(yt_arr[pmask] == yp_arr[pmask]))
                    p_row[f"P{pid}"] = f"{p_acc * 100:4.0f}%({cnt_p})"
                    rf_person_long_rows.append(
                        {
                            "exercise_id": ex_id,
                            "exercise_name": EXERCISE_NAMES.get(ex_id, f"Exercise {ex_id}"),
                            "person_id": int(pid),
                            "accuracy": p_acc,
                            "n_reps": cnt_p,
                        }
                    )
                rf_person_rows.append(p_row)

                if fold_importances:
                    mean_imp = np.mean(np.stack(fold_importances, axis=0), axis=0)
                    top_idx = np.argsort(mean_imp)[::-1][:10]
                    for rank, idx in enumerate(top_idx, start=1):
                        importance_rows.append(
                            {
                                "exercise_id": ex_id,
                                "model": model_name,
                                "rank": rank,
                                "feature": feature_names[idx],
                                "importance": float(mean_imp[idx]),
                            }
                        )

    metrics_df = pd.DataFrame(metric_rows)
    importance_df = pd.DataFrame(importance_rows)
    orient_df = pd.DataFrame(rf_orientation_rows)
    person_long_df = pd.DataFrame(rf_person_long_rows)

    metrics_df.to_csv(output_dir / "baseline_metrics.csv", index=False)
    importance_df.to_csv(output_dir / "feature_importance.csv", index=False)
    orient_df.to_csv(output_dir / "rehab_orientation_accuracy.csv", index=False)
    person_long_df.to_csv(output_dir / "rehab_per_person_accuracy.csv", index=False)
    _save_confusion_matrices_figures(rf_cms, output_dir)
    _save_per_person_accuracy_figure(person_long_df, metrics_df, output_dir)

    diagnostics = {
        "rf_cms": rf_cms,
        "rf_orientation_df": orient_df,
        "rf_person_df": pd.DataFrame(rf_person_rows),
    }
    return metrics_df, importance_df, diagnostics


def evaluate_baseline_on_samples(
    samples: Sequence[Dict[str, Any]],
    output_dir: Path = Path("results"),
    models: Sequence[str] = ("random_forest", "logreg", "majority"),
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run per-exercise LOPO cross-validation on preloaded Rehab24Dataset samples."""
    X, feature_names = build_feature_matrix(samples, include_subtype=True)
    y = np.array([int(s["correctness"]) for s in samples], dtype=np.int64)
    ex_ids = np.array([int(s["exercise_id"]) for s in samples], dtype=np.int64)
    p_ids = np.array([int(s["person_id"]) for s in samples], dtype=np.int64)
    orients = np.array(
        [str(s.get("cam17_orientation", "unknown")) for s in samples],
        dtype=str,
    )

    metrics_df, imp_df, _ = evaluate_baseline_from_arrays(
        X_all=X,
        y_all=y,
        ex_ids_all=ex_ids,
        p_ids_all=p_ids,
        orientations_all=orients,
        feature_names=feature_names,
        output_dir=output_dir,
        models=models,
        seed=seed,
        demo=False,
    )
    return metrics_df, imp_df


def _print_cm_grid(cm: np.ndarray) -> None:
    print("                 Pred 0 (Incorr)   Pred 1 (Corr)")
    print(f"  True 0 (Incorr)    {int(cm[0, 0]):>10d}     {int(cm[0, 1]):>12d}")
    print(f"  True 1 (Corr)      {int(cm[1, 0]):>10d}     {int(cm[1, 1]):>12d}")


def print_metrics_summary(
    metrics_df: pd.DataFrame,
    importance_df: Optional[pd.DataFrame] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
    demo: bool = False,
    elapsed_sec: Optional[float] = None,
) -> None:
    """Print complete LOPO metrics, orientation/person breakdowns, CMs, and summary block."""
    _section_header("3. PER-EXERCISE RESULTS (LOPO CROSS-VALIDATION)", demo=demo)
    display_cols = [
        "exercise_id",
        "exercise_name",
        "model",
        "n_reps",
        "accuracy",
        "accuracy_std",
        "f1",
        "f1_std",
        "auroc",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    print(metrics_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    _section_header("4. OVERALL MEAN ACROSS EXERCISES", demo=demo)
    summary = (
        metrics_df.groupby("model")[["accuracy", "f1", "auroc"]]
        .mean()
        .reset_index()
    )
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if diagnostics:
        orient_df = diagnostics.get("rf_orientation_df")
        if orient_df is not None and not orient_df.empty:
            _section_header("5. RANDOM FOREST ACCURACY BY CAMERA17 ORIENTATION", demo=demo)
            for _, r in orient_df.iterrows():
                ex_id = int(r["exercise_id"])
                parts = []
                for o in ("front", "half-profile", "profile"):
                    cnt = int(r[f"{o}_n"])
                    acc = r[f"{o}_acc"]
                    acc_s = f"{acc * 100:5.1f}%" if pd.notna(acc) else "  N/A "
                    parts.append(f"{o}: {acc_s} (n={cnt})")
                print(f"  Ex {format_exercise_label(ex_id):<20} | " + " | ".join(parts))

        person_df = diagnostics.get("rf_person_df")
        if person_df is not None and not person_df.empty:
            _section_header("6. RANDOM FOREST PER-PERSON ACCURACY (HELD-OUT TEST FOLDS)", demo=demo)
            print("  (Person 10 is always pinned to training and never evaluated as a test fold)")
            print(person_df.fillna("  -  ").to_string(index=False))

        rf_cms = diagnostics.get("rf_cms", {})
        if rf_cms:
            _section_header("7. RANDOM FOREST POOLED CONFUSION MATRICES (PER EXERCISE)", demo=demo)
            for ex_id in sorted(rf_cms):
                print(f"\nExercise {format_exercise_label(ex_id)}:")
                _print_cm_grid(rf_cms[ex_id])
            print(
                "\nSaved confusion matrix figures -> "
                "results/rehab_confusion_matrices.png and results/rehab_cm_ex1..6.png"
            )

    if importance_df is not None and not importance_df.empty:
        _section_header("8. TOP FEATURE IMPORTANCES (RANDOM FOREST, TOP 3 PER EXERCISE)", demo=demo)
        for ex_id in sorted(importance_df["exercise_id"].unique()):
            sub = importance_df[importance_df["exercise_id"] == ex_id].head(3)
            items = ", ".join(f"{r['feature']} ({r['importance']:.3f})" for _, r in sub.iterrows())
            print(f"  Ex {format_exercise_label(int(ex_id)):<20}: {items}")

    _section_header("9. FINAL SUMMARY: RANDOM FOREST VS. MAJORITY BASELINE", demo=demo)
    for ex_id in sorted(metrics_df["exercise_id"].unique()):
        rf_row = metrics_df[(metrics_df["exercise_id"] == ex_id) & (metrics_df["model"] == "random_forest")]
        maj_row = metrics_df[(metrics_df["exercise_id"] == ex_id) & (metrics_df["model"] == "majority")]
        if rf_row.empty or maj_row.empty:
            continue
        rf_acc = float(rf_row["accuracy"].iloc[0])
        maj_acc = float(maj_row["accuracy"].iloc[0])
        rf_auc = float(rf_row["auroc"].iloc[0])
        maj_auc = float(maj_row["auroc"].iloc[0])

        beat_acc = rf_acc > maj_acc
        auc_status = "MISS" if rf_auc <= maj_auc else ("MARGINAL" if rf_auc < 0.60 else "BEAT")
        print(
            f"  Ex {format_exercise_label(int(ex_id)):<20} | "
            f"Accuracy: {'BEAT' if beat_acc else 'MISS'} ({rf_acc * 100:5.1f}% vs {maj_acc * 100:5.1f}%) | "
            f"AUROC: {auc_status:<8} ({rf_auc:.3f} vs {maj_auc:.3f})"
        )
        if not beat_acc:
            print("    Note: RF did not beat the majority baseline on accuracy; cause not established.")

    if elapsed_sec is not None:
        print(f"\nCompleted in {elapsed_sec:.2f}s")

    if demo:
        time.sleep(0.7)
        rf_acc = float(
            summary.loc[summary["model"] == "random_forest", "accuracy"].iloc[0]
        ) if "random_forest" in set(summary["model"]) else 0.0
        maj_acc = float(
            summary.loc[summary["model"] == "majority", "accuracy"].iloc[0]
        ) if "majority" in set(summary["model"]) else 0.0
        n_ex = int(metrics_df["exercise_id"].nunique())
        print(
            f"\n>>> Mean accuracy across {n_ex} exercises: "
            f"{rf_acc * 100:.1f}% (majority baseline: {maj_acc * 100:.1f}%)"
        )


def main() -> None:
    """CLI entry point for baseline training and LOPO evaluation."""
    t_start = time.perf_counter()
    parser = argparse.ArgumentParser(description="Train and evaluate REHAB24-6 baseline classifiers.")
    parser.add_argument(
        "--segmentation-csv",
        type=Path,
        default=Path("datasets/rehab24_6/segmentation/Segmentation.csv"),
        help="Path to Segmentation.csv.",
    )
    parser.add_argument(
        "--landmarks-dir",
        type=Path,
        default=Path("datasets/rehab24_6/landmarks"),
        help="Directory containing extracted .npz files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory to write baseline_metrics.csv and feature_importance.csv.",
    )
    parser.add_argument(
        "--model",
        choices=["rf", "logreg", "both"],
        default="both",
        help="Which classifier(s) to run alongside the majority-class baseline.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Pause briefly between sections and print a final one-line summary.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Recompute features from .npz files instead of reading results/rehab_features_cache.npz.",
    )
    args = parser.parse_args()

    _section_header("1. DATASET & FEATURE CACHE SUMMARY", demo=args.demo)
    cache_path = args.output_dir / "rehab_features_cache.npz"
    X, y, ex_ids, p_ids, orients, feature_names = load_or_extract_features(
        segmentation_csv=args.segmentation_csv,
        landmarks_dir=args.landmarks_dir,
        cache_path=cache_path,
        use_cache=not args.no_cache,
    )
    print(f"Loaded {len(y)} repetitions x {X.shape[1]} features (cache: {cache_path})")

    models_to_run: List[str] = []
    if args.model in ("rf", "both"):
        models_to_run.append("random_forest")
    if args.model in ("logreg", "both"):
        models_to_run.append("logreg")
    models_to_run.append("majority")

    metrics_df, imp_df, diagnostics = evaluate_baseline_from_arrays(
        X_all=X,
        y_all=y,
        ex_ids_all=ex_ids,
        p_ids_all=p_ids,
        orientations_all=orients,
        feature_names=feature_names,
        output_dir=args.output_dir,
        models=models_to_run,
        seed=args.seed,
        demo=args.demo,
    )
    elapsed = time.perf_counter() - t_start
    print_metrics_summary(
        metrics_df,
        importance_df=imp_df,
        diagnostics=diagnostics,
        demo=args.demo,
        elapsed_sec=elapsed,
    )


if __name__ == "__main__":
    main()
