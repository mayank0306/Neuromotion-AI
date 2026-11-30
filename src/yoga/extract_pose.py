"""
Extract MediaPipe BlazePose landmarks in static_image_mode for Kaggle Yoga 5-Class.

Saves one compressed .npz per image in datasets/kaggle_yoga/landmarks/<class>/ with:
- landmarks: float32 (33, 4) -> (x, y, z, visibility)
- world_landmarks: float32 (33, 3) -> 3D coordinates in meters
- label: str (class folder name)
- detected: bool

Skips images that already have an .npz file (resumable).
Logs and counts images with no pose detection per class.
"""

from __future__ import annotations

import os
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class StaticBlazePoseExtractor:
    """MediaPipe BlazePose extractor configured for static images."""

    def __init__(
        self,
        model_path: Path = Path("models/pose_landmarker_full.task"),
        min_detection_confidence: float = 0.5,
    ) -> None:
        """
        Initialize static-image BlazePose extractor.

        Args:
            model_path: Path to MediaPipe PoseLandmarker .task bundle (used by mediapipe>=1.2).
            min_detection_confidence: Minimum detection confidence threshold.
        """
        import mediapipe as mp

        self._mode: str
        self._pose = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            self._mode = "solutions"
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=2,
                enable_segmentation=False,
                min_detection_confidence=min_detection_confidence,
            )
        elif hasattr(mp, "tasks"):
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            if not model_path.exists():
                raise FileNotFoundError(
                    f"MediaPipe PoseLandmarker .task bundle not found at {model_path}. "
                    "Pass --model-path to a valid pose_landmarker_*.task file."
                )

            self._mode = "tasks"
            base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                min_pose_detection_confidence=min_detection_confidence,
            )
            self._pose = vision.PoseLandmarker.create_from_options(options)
            self._mp = mp
        else:
            raise RuntimeError("No supported MediaPipe Pose API found.")

    def process_image(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
        """
        Run BlazePose on a single BGR image.

        Returns:
            Tuple of (landmarks (33, 4), world_landmarks (33, 3), detected).
        """
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        lms_arr = np.zeros((33, 4), dtype=np.float32)
        world_arr = np.full((33, 3), np.nan, dtype=np.float32)

        if self._mode == "solutions":
            results = self._pose.process(image_rgb)
            if results and results.pose_landmarks:
                for idx, lm in enumerate(results.pose_landmarks.landmark[:33]):
                    lms_arr[idx] = (lm.x, lm.y, lm.z, lm.visibility)
                if getattr(results, "pose_world_landmarks", None):
                    for idx, wlm in enumerate(results.pose_world_landmarks.landmark[:33]):
                        world_arr[idx] = (wlm.x, wlm.y, wlm.z)
                return lms_arr, world_arr, True
            return lms_arr, world_arr, False

        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=image_rgb,
        )
        results = self._pose.detect(mp_image)
        if results and results.pose_landmarks:
            pose_lms = results.pose_landmarks[0]
            for idx, lm in enumerate(pose_lms[:33]):
                vis = getattr(lm, "visibility", 1.0)
                lms_arr[idx] = (lm.x, lm.y, lm.z, float(vis if vis is not None else 1.0))
            if getattr(results, "pose_world_landmarks", None):
                world_lms = results.pose_world_landmarks[0]
                for idx, wlm in enumerate(world_lms[:33]):
                    world_arr[idx] = (wlm.x, wlm.y, wlm.z)
            return lms_arr, world_arr, True
        return lms_arr, world_arr, False

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._pose is not None:
            self._pose.close()
            self._pose = None


def collect_yoga_images(images_dir: Path) -> List[Tuple[str, Path]]:
    """Collect (class_label, image_path) pairs from class subfolders."""
    items: List[Tuple[str, Path]] = []
    for class_dir in sorted(d for d in images_dir.iterdir() if d.is_dir()):
        label = class_dir.name
        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                items.append((label, img_path))
    return items


def run_extraction(
    images_dir: Path = Path("datasets/kaggle_yoga/images"),
    output_dir: Path = Path("datasets/kaggle_yoga/landmarks"),
    model_path: Path = Path("models/pose_landmarker_full.task"),
    min_detection_confidence: float = 0.5,
) -> Dict[str, Dict[str, int]]:
    """
    Extract BlazePose landmarks for all yoga images and save per-image .npz caches.

    Returns:
        Per-class counts of {'total', 'detected', 'undetected', 'skipped', 'unreadable'}.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    items = collect_yoga_images(images_dir)
    if not items:
        raise RuntimeError(f"No images found under {images_dir}")

    per_class: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "detected": 0, "undetected": 0, "skipped": 0, "unreadable": 0}
    )

    extractor: Optional[StaticBlazePoseExtractor] = None
    try:
        for label, img_path in tqdm(items, desc="Extracting Yoga poses", unit="img"):
            per_class[label]["total"] += 1
            out_class_dir = output_dir / label
            out_class_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_class_dir / f"{img_path.stem}.npz"

            if out_path.exists():
                per_class[label]["skipped"] += 1
                with np.load(out_path) as data:
                    if bool(data["detected"]):
                        per_class[label]["detected"] += 1
                    else:
                        per_class[label]["undetected"] += 1
                continue

            if extractor is None:
                extractor = StaticBlazePoseExtractor(
                    model_path=model_path,
                    min_detection_confidence=min_detection_confidence,
                )

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                per_class[label]["unreadable"] += 1
                per_class[label]["undetected"] += 1
                np.savez_compressed(
                    out_path,
                    landmarks=np.zeros((33, 4), dtype=np.float32),
                    world_landmarks=np.full((33, 3), np.nan, dtype=np.float32),
                    label=label,
                    detected=np.bool_(False),
                )
                continue

            lms, world_lms, detected = extractor.process_image(img_bgr)
            if detected:
                per_class[label]["detected"] += 1
            else:
                per_class[label]["undetected"] += 1

            np.savez_compressed(
                out_path,
                landmarks=lms,
                world_landmarks=world_lms,
                label=label,
                detected=np.bool_(detected),
            )
    finally:
        if extractor is not None:
            extractor.close()

    print("\n=== Yoga Pose Extraction Summary ===")
    total_all = sum(v["total"] for v in per_class.values())
    det_all = sum(v["detected"] for v in per_class.values())
    undet_all = sum(v["undetected"] for v in per_class.values())
    skip_all = sum(v["skipped"] for v in per_class.values())

    for label in sorted(per_class):
        c = per_class[label]
        print(
            f"  {label:<10} total={c['total']:3d}  detected={c['detected']:3d}  "
            f"no_detection={c['undetected']:2d}  skipped_cached={c['skipped']:3d}"
        )
    print(
        f"  {'TOTAL':<10} total={total_all:3d}  detected={det_all:3d}  "
        f"no_detection={undet_all:2d}  skipped_cached={skip_all:3d}"
    )
    return dict(per_class)


def main() -> None:
    """CLI entry point for Kaggle Yoga pose extraction."""
    parser = argparse.ArgumentParser(
        description="Extract MediaPipe BlazePose landmarks for Kaggle Yoga 5-Class."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("datasets/kaggle_yoga/images"),
        help="Directory containing yoga class folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/kaggle_yoga/landmarks"),
        help="Directory to save per-image .npz landmark files.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/pose_landmarker_full.task"),
        help="Path to MediaPipe PoseLandmarker .task bundle (for mediapipe>=1.2).",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.5,
        help="Minimum BlazePose detection confidence.",
    )
    args = parser.parse_args()

    run_extraction(
        images_dir=args.images_dir,
        output_dir=args.output_dir,
        model_path=args.model_path,
        min_detection_confidence=args.min_detection_confidence,
    )


if __name__ == "__main__":
    main()
