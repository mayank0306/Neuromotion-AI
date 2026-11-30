"""
Live Yoga pose prediction demo script.

Supports:
1. Single image prediction:
   PYTHONPATH=. python3 -m src.yoga.predict_demo --image path/to/pose.jpg
2. Live webcam prediction (predicts every N frames, overlays label, quit with 'q'):
   PYTHONPATH=. python3 -m src.yoga.predict_demo --webcam
"""

from __future__ import annotations

import os
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.yoga.extract_pose import StaticBlazePoseExtractor
from src.yoga.features import compute_yoga_angles
from src.yoga.train import load_yoga_dataset


def load_or_train_classifier(
    model_cache_path: Path = Path("results/yoga_rf_demo.joblib"),
    landmarks_dir: Path = Path("datasets/kaggle_yoga/landmarks"),
    images_dir: Path = Path("datasets/kaggle_yoga/images"),
    seed: int = 42,
) -> RandomForestClassifier:
    """Load cached Random Forest classifier or train it on detected yoga landmarks."""
    if model_cache_path.exists():
        return joblib.load(model_cache_path)

    print(f"Training Random Forest on {landmarks_dir} for live demo...")
    X, y, _, _, _, _ = load_yoga_dataset(landmarks_dir, images_dir)
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X, y)
    model_cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_cache_path)
    print(f"Cached demo classifier to {model_cache_path}")
    return clf


def predict_from_bgr(
    image_bgr: np.ndarray,
    extractor: StaticBlazePoseExtractor,
    clf: RandomForestClassifier,
) -> Tuple[bool, str, List[Tuple[str, float]]]:
    """
    Run MediaPipe BlazePose + shared joint angles + Random Forest on one BGR image.

    Returns:
        Tuple of (detected, top_label, sorted_class_probabilities).
    """
    _, world_lms, detected = extractor.process_image(image_bgr)
    if not detected or not np.any(np.isfinite(world_lms)):
        return False, "No pose detected", []

    angles_vec, _ = compute_yoga_angles(world_lms)
    probs = clf.predict_proba(angles_vec.reshape(1, -1))[0]
    classes = list(clf.classes_)
    ranked = sorted(
        zip(classes, [float(p) for p in probs]),
        key=lambda item: item[1],
        reverse=True,
    )
    return True, ranked[0][0], ranked


def run_image_demo(
    image_path: Path,
    clf: RandomForestClassifier,
    model_path: Path,
) -> None:
    """Predict yoga pose on a single image and print probabilities."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise ValueError(f"Could not decode image: {image_path}")

    extractor = StaticBlazePoseExtractor(model_path=model_path)
    try:
        detected, top_pose, ranked = predict_from_bgr(img_bgr, extractor, clf)
    finally:
        extractor.close()

    print(f"\nImage: {image_path}")
    if not detected:
        print("Result: No pose detected by MediaPipe BlazePose.")
        return

    print(f"Predicted Pose: {top_pose} ({ranked[0][1] * 100:.1f}% confidence)")
    print("Class Probabilities:")
    for cls, prob in ranked:
        bar = "█" * int(round(prob * 25))
        print(f"  {cls:<10} {prob * 100:5.1f}%  {bar}")


def run_webcam_demo(
    clf: RandomForestClassifier,
    model_path: Path,
    predict_every: int = 5,
    camera_index: int = 0,
) -> None:
    """Open webcam, predict yoga pose every N frames, and overlay label. Quit with 'q'."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam (index {camera_index}).")

    extractor = StaticBlazePoseExtractor(model_path=model_path)
    frame_idx = 0
    current_label = "Detecting..."
    current_conf = 0.0

    print("Webcam started. Press 'q' in the video window to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % predict_every == 0:
                detected, top_pose, ranked = predict_from_bgr(frame, extractor, clf)
                if detected and ranked:
                    current_label = top_pose
                    current_conf = ranked[0][1] * 100.0
                else:
                    current_label = "No pose detected"
                    current_conf = 0.0

            overlay = (
                f"{current_label} ({current_conf:.1f}%)"
                if current_conf > 0
                else current_label
            )
            cv2.rectangle(frame, (10, 10), (420, 58), (0, 0, 0), -1)
            cv2.putText(
                frame,
                overlay,
                (20, 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.95,
                (0, 255, 120),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("NeuroMotion Yoga Pose Demo (Press 'q' to quit)", frame)

            frame_idx += 1
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        extractor.close()


def main() -> None:
    """CLI entry point for live yoga pose prediction demo."""
    parser = argparse.ArgumentParser(description="Live Yoga pose prediction demo.")
    parser.add_argument("--image", type=Path, default=None, help="Path to a yoga image.")
    parser.add_argument("--webcam", action="store_true", help="Run live webcam prediction.")
    parser.add_argument(
        "--predict-every",
        type=int,
        default=5,
        help="Run pose inference every N frames in webcam mode.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/pose_landmarker_full.task"),
        help="Path to MediaPipe PoseLandmarker .task bundle.",
    )
    parser.add_argument(
        "--classifier-cache",
        type=Path,
        default=Path("results/yoga_rf_demo.joblib"),
        help="Path to cached Random Forest demo model.",
    )
    args = parser.parse_args()

    if not args.webcam and args.image is None:
        parser.error("Provide either `--image <path>` or `--webcam`.")

    clf = load_or_train_classifier(model_cache_path=args.classifier_cache)
    if args.webcam:
        run_webcam_demo(clf=clf, model_path=args.model_path, predict_every=args.predict_every)
    else:
        run_image_demo(image_path=args.image, clf=clf, model_path=args.model_path)


if __name__ == "__main__":
    main()
