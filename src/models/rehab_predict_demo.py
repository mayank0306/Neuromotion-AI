"""
Honest Leave-One-Person-Out (LOPO) live repetition assessment demo for REHAB24-6.

For any chosen repetition, trains the Random Forest for that exercise WITHOUT
that person's data (and computes correct-rep reference statistics without that
person), so the test repetition is genuinely unseen by the model.

Supports:
1. --video <path> --first_frame N --last_frame M --exercise_id K
2. --random (never picks Person 10; only picks persons where LOPO training is valid)
3. --compare (one known-correct and one known-incorrect rep of the same exercise)
"""

from __future__ import annotations

import os
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.data.extract_landmarks import BlazePoseExtractor
from src.data.rehab24_dataset import (
    interpolate_undetected_frames,
    load_segmentation_rows,
    resample_sequence,
)
from src.features.angles import compute_joint_angles
from src.features.summary import extract_rep_summary
from src.models.baseline import (
    EXERCISE_NAMES,
    format_exercise_label,
    load_or_extract_features,
)


POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]


def _train_lopo_model_for_person(
    X_all: np.ndarray,
    y_all: np.ndarray,
    ex_ids_all: np.ndarray,
    p_ids_all: np.ndarray,
    orients_all: np.ndarray,
    exercise_id: int,
    held_out_person_id: Optional[int],
    target_orientation: Optional[str],
    seed: int = 42,
) -> Tuple[RandomForestClassifier, np.ndarray, np.ndarray, bool, bool]:
    """
    Train a Random Forest for exercise_id excluding held_out_person_id.
    Uses correct reps with the same cam17_orientation if >= 8 exist; otherwise falls back to all orientations.

    Returns:
        Tuple of (fitted_rf, correct_mean, correct_std, is_held_out, used_all_orientations).
    """
    ex_mask = ex_ids_all == exercise_id
    if held_out_person_id is not None:
        train_mask = ex_mask & (p_ids_all != held_out_person_id)
        is_held_out = True
    else:
        train_mask = ex_mask
        is_held_out = False

    X_train = X_all[train_mask]
    y_train = y_all[train_mask]
    orients_train = orients_all[train_mask]
    if len(X_train) == 0 or len(np.unique(y_train)) < 2:
        raise RuntimeError(
            f"Insufficient training data for Exercise {exercise_id} after holding out person {held_out_person_id}."
        )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    correct_mask = y_train == 1
    same_orient_mask = correct_mask & (orients_train == target_orientation) if target_orientation else np.zeros_like(correct_mask)
    if int(np.sum(same_orient_mask)) >= 8:
        correct_X = X_train[same_orient_mask]
        used_all_orientations = False
    else:
        correct_X = X_train[correct_mask]
        used_all_orientations = True

    ref_mean = np.mean(correct_X, axis=0)
    ref_std = np.maximum(np.std(correct_X, axis=0), 1e-3)
    return clf, ref_mean, ref_std, is_held_out, used_all_orientations


def _explain_top_3_joints(
    feat_vec: np.ndarray,
    feature_names: List[str],
    ref_mean: np.ndarray,
    ref_std: np.ndarray,
    min_sd: float = 1.5,
) -> List[str]:
    """
    Return up to 3 joint deviations that are at least `min_sd` (1.5 SD) from
    the correct-rep mean. If none reach 1.5 SD, returns a single message.
    """
    joint_best: Dict[str, Tuple[float, str]] = {}
    for idx, fname in enumerate(feature_names):
        for suffix, label in (
            ("_min", "minimum angle"),
            ("_max", "maximum angle"),
            ("_mean", "mean angle"),
            ("_rom", "range of motion"),
        ):
            if fname.endswith(suffix):
                joint_key = fname[: -len(suffix)]
                diff_deg = float(feat_vec[idx] - ref_mean[idx])
                z_score = abs(diff_deg) / max(float(ref_std[idx]), 1e-3)
                if z_score < min_sd:
                    break
                direction = "higher" if diff_deg > 0 else "lower"
                readable_joint = joint_key.replace("_", " ")
                sentence = (
                    f"{readable_joint}: {label} {abs(diff_deg):.0f} degrees {direction} "
                    f"than in correct reps ({z_score:.1f} SD)"
                )
                prev = joint_best.get(joint_key)
                if prev is None or z_score > prev[0]:
                    joint_best[joint_key] = (z_score, sentence)
                break

    if not joint_best:
        return ["No joint deviates strongly from the correct-rep range"]

    top_3 = sorted(joint_best.values(), key=lambda x: x[0], reverse=True)[:3]
    return [item[1] for item in top_3]


def _assess_rep(
    world_lms: np.ndarray,
    landmarks: np.ndarray,
    duration_sec: float,
    exercise_id: int,
    exercise_subtype: str,
    target_orientation: Optional[str],
    held_out_person_id: Optional[int],
    X_all: np.ndarray,
    y_all: np.ndarray,
    ex_ids_all: np.ndarray,
    p_ids_all: np.ndarray,
    orients_all: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Assess one rep using a LOPO Random Forest trained without held_out_person_id."""
    clf, ref_mean, ref_std, is_held_out, used_all_orientations = _train_lopo_model_for_person(
        X_all=X_all,
        y_all=y_all,
        ex_ids_all=ex_ids_all,
        p_ids_all=p_ids_all,
        orients_all=orients_all,
        exercise_id=exercise_id,
        held_out_person_id=held_out_person_id,
        target_orientation=target_orientation,
        seed=seed,
    )

    angles, angle_names = compute_joint_angles(world_lms)
    feat_vec, feat_names = extract_rep_summary(
        angles=angles,
        angle_names=angle_names,
        duration_sec=duration_sec,
        exercise_subtype=exercise_subtype,
        include_subtype=True,
    )

    probs = clf.predict_proba(feat_vec.reshape(1, -1))[0]
    prob_correct = float(probs[1]) if len(probs) == 2 else (1.0 if int(clf.classes_[0]) == 1 else 0.0)
    pred_label = 1 if prob_correct >= 0.5 else 0
    quality_score = prob_correct * 100.0
    explanations = _explain_top_3_joints(feat_vec, feat_names, ref_mean, ref_std, min_sd=1.5)

    measured_roms = {
        name: float(np.max(angles[:, i]) - np.min(angles[:, i]))
        for i, name in enumerate(angle_names)
    }

    return {
        "pred_label": pred_label,
        "quality_score": quality_score,
        "duration_sec": duration_sec,
        "measured_roms": measured_roms,
        "explanations": explanations,
        "is_held_out": is_held_out,
        "used_all_orientations": used_all_orientations,
        "landmarks_seq": landmarks,
    }


def _save_preview_image(
    video_path: Optional[Path],
    frame_idx_0based: int,
    landmarks: np.ndarray,
    pred_label: int,
    quality_score: float,
    exercise_id: int,
    out_path: Path,
) -> None:
    """Save an annotated preview image showing skeleton landmarks and predicted label."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = None
    if video_path is not None and video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx_0based))
        ret, f = cap.read()
        cap.release()
        if ret:
            frame = f

    if frame is None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    h, w = frame.shape[:2]
    for a, b in POSE_CONNECTIONS:
        xa, ya = int(landmarks[a, 0] * w), int(landmarks[a, 1] * h)
        xb, yb = int(landmarks[b, 0] * w), int(landmarks[b, 1] * h)
        cv2.line(frame, (xa, ya), (xb, yb), (0, 255, 255), 2)
    for i in range(33):
        x, y = int(landmarks[i, 0] * w), int(landmarks[i, 1] * h)
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

    label_text = "CORRECT" if pred_label == 1 else "INCORRECT"
    color = (0, 220, 80) if pred_label == 1 else (0, 80, 255)
    ex_label = format_exercise_label(exercise_id)
    cv2.rectangle(frame, (15, 15), (760, 75), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"Ex {ex_label} | Pred: {label_text} | Quality: {quality_score:.1f}/100",
        (25, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_path), frame)


def _print_assessment(
    title: str,
    exercise_id: int,
    person_id: Optional[int],
    true_label: Optional[int],
    result: Dict[str, Any],
) -> None:
    """Print formatted repetition assessment with honest held-out tag and MEASURED/ESTIMATED."""
    print(f"\n--- {title} ---")
    true_str = (
        ("correct (1)" if true_label == 1 else "incorrect (0)")
        if true_label is not None
        else "unknown"
    )
    honest_tag = (
        " [held-out person: model never saw this person]"
        if result["is_held_out"]
        else " [external video: no person ID to hold out]"
    )
    ex_label = format_exercise_label(exercise_id)

    print(f"Exercise / Person   : Ex {ex_label}, Person {person_id}{honest_tag}")
    print(f"True Label (CSV)    : {true_str}")

    pred_str = "CORRECT (1)" if result["pred_label"] == 1 else "INCORRECT (0)"
    q = result["quality_score"]
    filled = int(round((q / 100.0) * 25))
    bar = "█" * filled + "░" * (25 - filled)

    print(f"Predicted Label     : {pred_str}                                   [ESTIMATED]")
    print(f"Quality Score       : {q:5.1f} / 100  [{bar}]          [ESTIMATED]")
    print(f"Repetition Duration : {result['duration_sec']:.2f} s                                         [MEASURED]")

    top_roms = sorted(result["measured_roms"].items(), key=lambda kv: kv[1], reverse=True)[:3]
    rom_str = ", ".join(f"{k}={v:.1f}°" for k, v in top_roms)
    print(f"Top Joint ROMs      : {rom_str}          [MEASURED]")

    orient_note = " (all orientations)" if result.get("used_all_orientations") else ""
    print(f"Differences from typical correct reps (not validated against clinician annotation){orient_note} [ESTIMATED]:")
    if result["pred_label"] == 0 or result["quality_score"] < 50.0:
        for idx, sentence in enumerate(result["explanations"], start=1):
            print(f"  {idx}. {sentence}")
    else:
        print("  Rep is consistent with correct reps; no deviation list shown")


def _load_rep_from_npz(
    row: Dict[str, str],
    landmarks_dir: Path,
    target_frames: int = 60,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Load, interpolate, and resample one rep from a cached .npz file."""
    vid = row["video_id"].strip()
    first_f = int(row["first_frame"])
    last_f = int(row["last_frame"])
    with np.load(landmarks_dir / f"{vid}.npz") as data:
        lms_full = data["landmarks"].astype(np.float32)
        world_full = data["world_landmarks"].astype(np.float32)
        det_full = data["detected"].astype(bool)
        fps = float(data["fps"]) if "fps" in data and float(data["fps"]) > 0 else 30.0

    start = max(0, first_f - 1)
    end = min(len(lms_full), last_f)
    orig_len = max(1, end - start)
    lms_rep = resample_sequence(interpolate_undetected_frames(lms_full[start:end], det_full[start:end]), target_frames)
    world_rep = resample_sequence(interpolate_undetected_frames(world_full[start:end], det_full[start:end]), target_frames)
    mid_frame_idx = (start + end) // 2
    return lms_rep, world_rep, float(orig_len / fps), mid_frame_idx


def _find_video_file(videos_dir: Path, video_id: str) -> Optional[Path]:
    for p in videos_dir.rglob(f"{video_id}*Camera17*.mp4"):
        return p
    return None


def main() -> None:
    """CLI entry point for honest LOPO REHAB24-6 repetition prediction demo."""
    parser = argparse.ArgumentParser(description="Honest LOPO REHAB24-6 repetition assessment demo.")
    parser.add_argument("--video", type=Path, default=None, help="Path to a video file.")
    parser.add_argument("--first_frame", type=int, default=None, help="1-based start frame.")
    parser.add_argument("--last_frame", type=int, default=None, help="1-based end frame.")
    parser.add_argument("--exercise_id", type=int, default=None, help="Exercise ID (1-6).")
    parser.add_argument("--random", action="store_true", help="Pick a random held-out repetition.")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare one known-correct and one known-incorrect rep side by side.",
    )
    parser.add_argument(
        "--segmentation-csv",
        type=Path,
        default=Path("datasets/rehab24_6/segmentation/Segmentation.csv"),
    )
    parser.add_argument(
        "--landmarks-dir",
        type=Path,
        default=Path("datasets/rehab24_6/landmarks"),
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=Path("datasets/rehab24_6/videos"),
    )
    parser.add_argument("--cache-path", type=Path, default=Path("results/rehab_features_cache.npz"))
    parser.add_argument("--model-path", type=Path, default=Path("models/pose_landmarker_full.task"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X_all, y_all, ex_ids_all, p_ids_all, orients_all, _ = load_or_extract_features(
        segmentation_csv=args.segmentation_csv,
        landmarks_dir=args.landmarks_dir,
        cache_path=args.cache_path,
        use_cache=True,
    )

    if args.video is not None:
        if args.first_frame is None or args.last_frame is None or args.exercise_id is None:
            parser.error("--video requires --first_frame, --last_frame, and --exercise_id.")

        # Detect if video belongs to a known person_id in Segmentation.csv so we hold them out!
        rows = load_segmentation_rows(args.segmentation_csv)
        video_stem_prefix = args.video.name.split("-")[0]
        matching_rows = [r for r in rows if r["video_id"].strip() == video_stem_prefix]
        held_out_pid = int(matching_rows[0]["person_id"]) if matching_rows else None
        subtype = matching_rows[0].get("exercise_subtype", "") if matching_rows else ""
        orient = matching_rows[0].get("cam17_orientation", "") if matching_rows else None

        cap = cv2.VideoCapture(str(args.video))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {args.video}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        extractor = BlazePoseExtractor(model_path=args.model_path)
        lms_list, world_list, det_list = [], [], []
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, args.first_frame - 1))
            for idx in range(args.first_frame - 1, args.last_frame):
                ret, frame = cap.read()
                if not ret:
                    break
                l, w, d = extractor.process_frame(frame, int((idx / fps) * 1000.0))
                lms_list.append(l)
                world_list.append(w)
                det_list.append(d)
        finally:
            cap.release()
            extractor.close()

        lms_arr = resample_sequence(interpolate_undetected_frames(np.stack(lms_list), np.array(det_list, dtype=bool)), 60)
        world_arr = resample_sequence(interpolate_undetected_frames(np.stack(world_list), np.array(det_list, dtype=bool)), 60)
        dur = len(lms_list) / fps
        res = _assess_rep(
            world_arr, lms_arr, dur, args.exercise_id, subtype, orient,
            held_out_pid, X_all, y_all, ex_ids_all, p_ids_all, orients_all, seed=args.seed,
        )
        _print_assessment("VIDEO REPETITION ASSESSMENT", args.exercise_id, held_out_pid, None, res)
        preview = Path("results/rehab_preview.png")
        _save_preview_image(
            args.video,
            (args.first_frame + args.last_frame) // 2,
            lms_arr[len(lms_arr) // 2],
            res["pred_label"],
            res["quality_score"],
            args.exercise_id,
            preview,
        )
        print(f"\nSaved annotated preview -> {preview}")
        return

    rows = load_segmentation_rows(args.segmentation_csv)
    available_vids = {p.stem for p in args.landmarks_dir.glob("*.npz")}

    # Never pick Person 10; only pick reps where holding out person_id leaves both classes in train
    eligible = []
    for r in rows:
        if int(r["mocap_erroneous"]) != 0 or r["video_id"].strip() not in available_vids:
            continue
        pid = int(r["person_id"])
        ex_id = int(r["exercise_id"])
        if pid == 10:
            continue
        tr_y = y_all[(ex_ids_all == ex_id) & (p_ids_all != pid)]
        if len(np.unique(tr_y)) == 2:
            eligible.append(r)

    if not eligible:
        raise RuntimeError("No eligible held-out repetitions found.")

    if args.compare:
        ex_id = args.exercise_id or int(eligible[0]["exercise_id"])
        ex_rows = [r for r in eligible if int(r["exercise_id"]) == ex_id]
        correct_rows = [r for r in ex_rows if int(r["correctness"]) == 1]
        incorrect_rows = [r for r in ex_rows if int(r["correctness"]) == 0]
        if not correct_rows or not incorrect_rows:
            raise RuntimeError(f"Exercise {ex_id} needs both correct and incorrect reps for --compare.")

        rng = random.Random(args.seed)
        c_row = rng.choice(correct_rows)
        i_row = rng.choice(incorrect_rows)

        for label_title, row in (("KNOWN CORRECT REPETITION", c_row), ("KNOWN INCORRECT REPETITION", i_row)):
            pid = int(row["person_id"])
            lms, world, dur, mid_idx = _load_rep_from_npz(row, args.landmarks_dir)
            res = _assess_rep(
                world, lms, dur, ex_id, row.get("exercise_subtype", ""), row.get("cam17_orientation", ""),
                pid, X_all, y_all, ex_ids_all, p_ids_all, orients_all, seed=args.seed,
            )
            _print_assessment(label_title, ex_id, pid, int(row["correctness"]), res)
            tag = "correct" if int(row["correctness"]) == 1 else "incorrect"
            _save_preview_image(
                _find_video_file(args.videos_dir, row["video_id"].strip()),
                mid_idx,
                lms[len(lms) // 2],
                res["pred_label"],
                res["quality_score"],
                ex_id,
                Path(f"results/rehab_preview_{tag}.png"),
            )
        print("\nSaved side-by-side previews -> results/rehab_preview_correct.png, results/rehab_preview_incorrect.png")
        return

    if args.random:
        rng = random.Random(args.seed)
        row = rng.choice(eligible)
        ex_id = int(row["exercise_id"])
        pid = int(row["person_id"])
        lms, world, dur, mid_idx = _load_rep_from_npz(row, args.landmarks_dir)
        res = _assess_rep(
            world, lms, dur, ex_id, row.get("exercise_subtype", ""), row.get("cam17_orientation", ""),
            pid, X_all, y_all, ex_ids_all, p_ids_all, orients_all, seed=args.seed,
        )
        _print_assessment("RANDOM REPETITION ASSESSMENT", ex_id, pid, int(row["correctness"]), res)
        preview = Path("results/rehab_preview.png")
        _save_preview_image(
            _find_video_file(args.videos_dir, row["video_id"].strip()),
            mid_idx,
            lms[len(lms) // 2],
            res["pred_label"],
            res["quality_score"],
            ex_id,
            preview,
        )
        print(f"\nSaved annotated preview -> {preview}")
        return

    parser.error("Provide --video ..., --random, or --compare.")


if __name__ == "__main__":
    main()
