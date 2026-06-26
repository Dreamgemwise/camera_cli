#!/usr/bin/env python3

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


METHODS = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def quat_xyzw_to_rot(quat: List[float]) -> np.ndarray:
    x, y, z, w = quat
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rot_to_quat_xyzw(rotation: np.ndarray) -> List[float]:
    m = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    else:
        axis = int(np.argmax(np.diag(m)))
        if axis == 0:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            qw = (m[2, 1] - m[1, 2]) / s
            qx = 0.25 * s
            qy = (m[0, 1] + m[1, 0]) / s
            qz = (m[0, 2] + m[2, 0]) / s
        elif axis == 1:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            qw = (m[0, 2] - m[2, 0]) / s
            qx = (m[0, 1] + m[1, 0]) / s
            qy = 0.25 * s
            qz = (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            qw = (m[1, 0] - m[0, 1]) / s
            qx = (m[0, 2] + m[2, 0]) / s
            qy = (m[1, 2] + m[2, 1]) / s
            qz = 0.25 * s
    quat = np.array([qx, qy, qz, qw], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    if quat[3] < 0.0:
        quat = -quat
    return quat.astype(float).tolist()


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -transform[:3, :3].T @ transform[:3, 3]
    return inverse


def rotation_to_rpy_deg(rotation: np.ndarray) -> List[float]:
    sy = math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
    if sy > 1e-6:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        pitch = math.atan2(-rotation[2, 0], sy)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = math.atan2(-rotation[1, 2], rotation[1, 1])
        pitch = math.atan2(-rotation[2, 0], sy)
        yaw = 0.0
    return np.degrees([roll, pitch, yaw]).astype(float).tolist()


def rotation_error_deg(rotation: np.ndarray) -> float:
    value = float((np.trace(rotation) - 1.0) / 2.0)
    return float(np.degrees(np.arccos(np.clip(value, -1.0, 1.0))))


def sample_transforms(samples: List[dict]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    gripper_to_base = []
    target_to_camera = []
    for sample in samples:
        r_base_hand = quat_xyzw_to_rot(sample["base_to_hand_quaternion"])
        t_base_hand = np.array(sample["base_to_hand_translation"], dtype=np.float64)
        gripper_to_base.append(make_transform(r_base_hand, t_base_hand))

        rvec = np.array(sample["board_rvec"], dtype=np.float64).reshape(3, 1)
        r_target_camera, _ = cv2.Rodrigues(rvec)
        t_target_camera = np.array(sample["board_tvec"], dtype=np.float64)
        target_to_camera.append(make_transform(r_target_camera, t_target_camera))
    return gripper_to_base, target_to_camera


def solve_method(samples: List[dict], method: str) -> Tuple[np.ndarray, np.ndarray]:
    gripper_to_base, target_to_camera = sample_transforms(samples)
    rotation, translation = cv2.calibrateHandEye(
        [t[:3, :3] for t in gripper_to_base],
        [t[:3, 3].reshape(3, 1) for t in gripper_to_base],
        [t[:3, :3] for t in target_to_camera],
        [t[:3, 3].reshape(3, 1) for t in target_to_camera],
        method=METHODS[method],
    )
    return rotation, np.asarray(translation, dtype=np.float64).reshape(3)


def consistency_metrics(samples: List[dict], camera_in_hand_rotation: np.ndarray, camera_in_hand_translation: np.ndarray) -> Dict[str, object]:
    gripper_to_base, target_to_camera = sample_transforms(samples)
    camera_in_hand = make_transform(camera_in_hand_rotation, camera_in_hand_translation)
    target_in_base = [base_hand @ camera_in_hand @ board_camera for base_hand, board_camera in zip(gripper_to_base, target_to_camera)]

    translations = np.array([transform[:3, 3] for transform in target_in_base])
    translation_errors = np.linalg.norm(translations - translations.mean(axis=0), axis=1)

    reference_rotation = target_in_base[0][:3, :3]
    rotation_errors = np.array([rotation_error_deg(reference_rotation.T @ transform[:3, :3]) for transform in target_in_base])
    return {
        "target_in_base_translation_error_m": translation_errors.astype(float).tolist(),
        "target_in_base_mean_translation_error_m": float(np.mean(translation_errors)),
        "target_in_base_median_translation_error_m": float(np.median(translation_errors)),
        "target_in_base_max_translation_error_m": float(np.max(translation_errors)),
        "target_in_base_rotation_error_deg": rotation_errors.astype(float).tolist(),
        "target_in_base_mean_rotation_error_deg": float(np.mean(rotation_errors)),
        "target_in_base_max_rotation_error_deg": float(np.max(rotation_errors)),
    }


def summarize_methods(samples: List[dict]) -> List[dict]:
    rows = []
    for method in METHODS:
        try:
            rotation, translation = solve_method(samples, method)
            if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
                raise ValueError("non-finite solution")
            metrics = consistency_metrics(samples, rotation, translation)
            rows.append(
                {
                    "method": method,
                    "camera_in_hand_translation_m": translation.astype(float).tolist(),
                    "camera_in_hand_quaternion_xyzw": rot_to_quat_xyzw(rotation),
                    "camera_in_hand_rpy_deg": rotation_to_rpy_deg(rotation),
                    **metrics,
                    "score": metrics["target_in_base_mean_translation_error_m"]
                    + 0.001 * metrics["target_in_base_mean_rotation_error_deg"],
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append({"method": method, "error": repr(exc), "score": float("inf")})
    return rows


def choose_best(rows: List[dict], preferred_method: str) -> dict:
    if preferred_method != "auto":
        for row in rows:
            if row["method"] == preferred_method:
                if "error" in row:
                    raise RuntimeError(f"{preferred_method} failed: {row['error']}")
                return row
    valid = [row for row in rows if "error" not in row]
    if not valid:
        raise RuntimeError("All hand-eye solvers failed.")
    return min(valid, key=lambda row: row["score"])


def maybe_trim_outliers(samples: List[dict], best: dict, min_samples: int) -> List[dict]:
    errors = np.array(best["target_in_base_translation_error_m"], dtype=np.float64)
    median = float(np.median(errors))
    mad = float(np.median(np.abs(errors - median)))
    threshold = max(0.006, median + 2.5 * max(mad, 1e-6))
    kept = [sample for sample, error in zip(samples, errors) if error <= threshold]
    if len(kept) >= min_samples and len(kept) < len(samples):
        return kept
    return samples


def write_result(dataset_path: Path, dataset: dict, method: str, trim_outliers: bool) -> dict:
    samples = dataset["samples"]
    if len(samples) < 5:
        raise ValueError("At least 5 valid samples are required.")

    raw_rows = summarize_methods(samples)
    raw_best = choose_best(raw_rows, method)
    used_samples = maybe_trim_outliers(samples, raw_best, min_samples=8) if trim_outliers else samples

    used_rows = summarize_methods(used_samples)
    used_best = choose_best(used_rows, method)
    rotation, translation = solve_method(used_samples, used_best["method"])
    metrics = consistency_metrics(used_samples, rotation, translation)

    camera_in_hand = make_transform(rotation, translation)
    result = {
        "dataset": str(dataset_path.resolve()),
        "num_samples_raw": len(samples),
        "num_samples_used": len(used_samples),
        "used_sample_indices": [int(sample["index"]) for sample in used_samples],
        "trimmed_sample_indices": [int(sample["index"]) for sample in samples if sample not in used_samples],
        "method": used_best["method"],
        "camera_in_hand_rotation_matrix": rotation.astype(float).tolist(),
        "camera_in_hand_translation_m": translation.astype(float).tolist(),
        "camera_in_hand_quaternion_xyzw": rot_to_quat_xyzw(rotation),
        "camera_in_hand_rpy_deg": rotation_to_rpy_deg(rotation),
        "hand_to_camera_transform": invert_transform(camera_in_hand).astype(float).tolist(),
        "mean_reprojection_error_px_raw": float(np.mean([sample["reprojection_error"] for sample in samples])),
        "mean_reprojection_error_px_used": float(np.mean([sample["reprojection_error"] for sample in used_samples])),
        **metrics,
        "static_tf_camera_in_hand": {
            "parent": dataset.get("hand_frame", "panda_hand"),
            "child": "camera_color_optical_frame",
            "translation_xyz_m": translation.astype(float).tolist(),
            "quaternion_xyzw": rot_to_quat_xyzw(rotation),
        },
        "all_method_results_raw": raw_rows,
        "all_method_results_used": used_rows,
    }

    output_dir = dataset_path.parent
    with (output_dir / "handeye_result.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    with (output_dir / "handeye_compare_results.json").open("w", encoding="utf-8") as file:
        json.dump({"raw": raw_rows, "used": used_rows}, file, indent=2)
    if len(used_samples) != len(samples):
        filtered_dataset = dict(dataset)
        filtered_dataset["samples"] = used_samples
        with (output_dir / "dataset_filtered.json").open("w", encoding="utf-8") as file:
            json.dump(filtered_dataset, file, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve Franka hand-eye calibration from a D435i capture dataset.")
    parser.add_argument("--dataset", default="/home/mscape/camera_cali/dataset_fci_realsense/dataset.json")
    parser.add_argument("--method", default="daniilidis", choices=["auto", *METHODS.keys()])
    parser.add_argument("--trim-outliers", action="store_true")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    result = write_result(dataset_path, dataset, args.method, args.trim_outliers)
    t = result["camera_in_hand_translation_m"]
    q = result["camera_in_hand_quaternion_xyzw"]
    print(f"Saved result: {dataset_path.parent / 'handeye_result.json'}")
    print(f"Method: {result['method']}")
    print(f"Samples: {result['num_samples_used']} / {result['num_samples_raw']}")
    print(f"camera_in_hand xyz: {t[0]:.9f} {t[1]:.9f} {t[2]:.9f}")
    print(f"camera_in_hand quat xyzw: {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}")
    print(f"Mean reprojection: {result['mean_reprojection_error_px_used']:.3f} px")
    print(
        "Hand-eye consistency mean/median/max: "
        f"{1000.0 * result['target_in_base_mean_translation_error_m']:.3f} / "
        f"{1000.0 * result['target_in_base_median_translation_error_m']:.3f} / "
        f"{1000.0 * result['target_in_base_max_translation_error_m']:.3f} mm"
    )
    print(
        "Rotation consistency mean/max: "
        f"{result['target_in_base_mean_rotation_error_deg']:.3f} / "
        f"{result['target_in_base_max_rotation_error_deg']:.3f} deg"
    )


if __name__ == "__main__":
    main()
