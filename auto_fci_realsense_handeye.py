#!/usr/bin/env python3

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from typing import List, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


FRANKA_ENV_SITE_PACKAGES = "/home/mscape/franka_env/lib/python3.12/site-packages"
if FRANKA_ENV_SITE_PACKAGES not in sys.path:
    sys.path.insert(0, FRANKA_ENV_SITE_PACKAGES)

from franky import Affine, CartesianMotion, ReferenceType, Robot  # noqa: E402


@dataclass
class Sample:
    index: int
    timestamp_sec: float
    image_path: str
    board_rvec: List[float]
    board_tvec: List[float]
    base_to_hand_translation: List[float]
    base_to_hand_quaternion: List[float]
    reprojection_error: float
    image_width: int
    image_height: int


def acquire_fci_lock(robot_ip: str):
    lock_path = f"/tmp/franka_fci_{robot_ip.replace('.', '_')}.lock"
    lock_file = open(lock_path, "w", encoding="utf-8")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock_file.write(f"pid={os.getpid()} robot_ip={robot_ip}\n")
    lock_file.flush()
    return lock_file


def pose_matrix_to_translation_quat(matrix: np.ndarray) -> Tuple[List[float], List[float]]:
    translation = matrix[:3, 3].astype(float).tolist()
    quat = Rotation.from_matrix(matrix[:3, :3]).as_quat().astype(float).tolist()
    return translation, quat


def make_local_delta(dx: float, dy: float, dz: float, roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    delta = np.eye(4)
    delta[:3, :3] = Rotation.from_euler("xyz", [roll_deg, pitch_deg, yaw_deg], degrees=True).as_matrix()
    delta[:3, 3] = [dx, dy, dz]
    return delta


def default_offsets(max_translation: float, max_angle_deg: float) -> List[Tuple[float, float, float, float, float, float]]:
    t = max_translation
    a = max_angle_deg
    return [
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, a, 0.0, 0.0),
        (0.0, 0.0, 0.0, -a, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, a, 0.0),
        (0.0, 0.0, 0.0, 0.0, -a, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, a),
        (0.0, 0.0, 0.0, 0.0, 0.0, -a),
        (0.5 * t, 0.0, 0.0, 0.5 * a, 0.0, 0.0),
        (-0.5 * t, 0.0, 0.0, -0.5 * a, 0.0, 0.0),
        (0.0, 0.5 * t, 0.0, 0.0, 0.5 * a, 0.0),
        (0.0, -0.5 * t, 0.0, 0.0, -0.5 * a, 0.0),
        (0.0, 0.0, 0.5 * t, 0.0, 0.0, 0.5 * a),
        (0.0, 0.0, -0.5 * t, 0.0, 0.0, -0.5 * a),
        (0.25 * t, 0.25 * t, 0.0, 0.5 * a, -0.5 * a, 0.0),
        (-0.25 * t, 0.25 * t, 0.0, -0.5 * a, -0.5 * a, 0.0),
        (0.25 * t, -0.25 * t, 0.0, 0.5 * a, 0.5 * a, 0.0),
        (-0.25 * t, -0.25 * t, 0.0, -0.5 * a, 0.5 * a, 0.0),
    ]


def parse_json_from_output(text: str) -> dict:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
    raise ValueError(f"No JSON object found in output: {text}")


def capture_realsense(args, index: int, preview_only: bool = False) -> dict:
    capture_cmd = [
        "/home/mscape/miniforge3/envs/polymetis/bin/python",
        "/home/mscape/camera_cali/realsense_color_capture_once.py",
        "--output-dir",
        args.output_dir,
        "--index",
        str(index),
        "--width",
        str(args.rs_width),
        "--height",
        str(args.rs_height),
        "--fps",
        str(args.rs_fps),
        "--warmup-frames",
        str(args.rs_warmup_frames),
    ]
    if args.rs_serial:
        capture_cmd.extend(["--serial", args.rs_serial])
    if preview_only:
        capture_cmd.append("--preview-only")
    result = subprocess.run(capture_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout).strip())
    camera_payload = parse_json_from_output(result.stdout)

    detect_cmd = [
        "/usr/bin/python3",
        "/home/mscape/camera_cali/detect_chessboard_image_once.py",
        "--output-dir",
        args.output_dir,
        "--image-path",
        os.path.join(args.output_dir, camera_payload["image_path"]),
        "--index",
        str(index),
        "--camera-matrix-json",
        json.dumps(camera_payload["camera_matrix"]),
        "--dist-coeffs-json",
        json.dumps(camera_payload["dist_coeffs"]),
        "--pattern-cols",
        str(args.pattern_cols),
        "--pattern-rows",
        str(args.pattern_rows),
        "--square-size",
        str(args.square_size),
    ]
    result = subprocess.run(detect_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        if preview_only and "Chessboard not detected" in (result.stderr + result.stdout):
            return {"detected": False, "camera_payload": camera_payload}
        raise RuntimeError((result.stderr or result.stdout).strip())
    payload = parse_json_from_output(result.stdout)
    payload["detected"] = True
    payload["camera_matrix"] = camera_payload["camera_matrix"]
    payload["dist_coeffs"] = camera_payload["dist_coeffs"]
    return payload


def write_manifest(args, camera_payload: dict, samples: List[Sample]) -> None:
    payload = {
        "camera_source": "realsense_color",
        "control_source": "franky_fci",
        "robot_ip": args.robot_ip,
        "base_frame": args.base_frame,
        "hand_frame": args.hand_frame,
        "pattern_cols": args.pattern_cols,
        "pattern_rows": args.pattern_rows,
        "square_size": args.square_size,
        "camera_matrix": camera_payload["camera_matrix"],
        "dist_coeffs": camera_payload["dist_coeffs"],
        "samples": [asdict(sample) for sample in samples],
    }
    with open(os.path.join(args.output_dir, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def capture_at_current_pose(args, robot: Robot, samples: List[Sample]) -> bool:
    try:
        camera_payload = capture_realsense(args, len(samples), preview_only=False)
    except RuntimeError as exc:
        print(f"Chessboard capture failed; skipping pose: {exc}")
        return False

    pose_matrix = np.asarray(robot.current_cartesian_state.pose.end_effector_pose.matrix, dtype=np.float64)
    translation, quat = pose_matrix_to_translation_quat(pose_matrix)
    sample = Sample(
        index=len(samples),
        timestamp_sec=time.time(),
        image_path=camera_payload["image_path"],
        board_rvec=camera_payload["board_rvec"],
        board_tvec=camera_payload["board_tvec"],
        base_to_hand_translation=translation,
        base_to_hand_quaternion=quat,
        reprojection_error=float(camera_payload["reprojection_error"]),
        image_width=int(camera_payload["image_width"]),
        image_height=int(camera_payload["image_height"]),
    )
    samples.append(sample)
    write_manifest(args, camera_payload, samples)
    print(f"Captured sample {sample.index}: reproj={sample.reprojection_error:.3f}px")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous Franka FCI + D435i chessboard hand-eye capture.")
    parser.add_argument("--robot-ip", default="172.16.0.2")
    parser.add_argument("--output-dir", default="/home/mscape/camera_cali/dataset_fci_realsense")
    parser.add_argument("--base-frame", default="panda_link0")
    parser.add_argument("--hand-frame", default="panda_hand")
    parser.add_argument("--pattern-cols", type=int, default=7)
    parser.add_argument("--pattern-rows", type=int, default=5)
    parser.add_argument("--square-size", type=float, default=0.033)
    parser.add_argument("--rs-serial", default="")
    parser.add_argument("--rs-width", type=int, default=640)
    parser.add_argument("--rs-height", type=int, default=480)
    parser.add_argument("--rs-fps", type=int, default=30)
    parser.add_argument("--rs-warmup-frames", type=int, default=30)
    parser.add_argument("--max-translation", type=float, default=0.020)
    parser.add_argument("--max-angle-deg", type=float, default=5.0)
    parser.add_argument("--settle-sec", type=float, default=1.5)
    parser.add_argument("--dynamics", type=float, default=0.05)
    parser.add_argument("--num-poses", type=int, default=15)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.output_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "debug"), exist_ok=True)

    preview = capture_realsense(args, 0, preview_only=True)
    if args.preview_only:
        if preview.get("detected"):
            print(f"Preview/detection saved to {args.output_dir}; reprojection error {preview['reprojection_error']:.3f}px")
        else:
            print(f"Preview saved to {args.output_dir}, but chessboard was not detected.")
        return
    if not preview.get("detected"):
        raise RuntimeError("Initial chessboard detection failed. Fix the board view first.")
    print(f"Initial chessboard detection OK, reprojection error {preview['reprojection_error']:.3f}px")

    print("About to connect to Franka FCI and move around the current pose.")
    print(f"Robot IP: {args.robot_ip}")
    print(f"Max local translation: {args.max_translation:.3f} m")
    print(f"Max local rotation: {args.max_angle_deg:.1f} deg")
    print(f"Requested poses: {args.num_poses}")
    if not args.yes:
        reply = input("Type YES to start autonomous robot motion and capture: ").strip()
        if reply != "YES":
            print("Aborted before robot motion.")
            return

    lock_file = acquire_fci_lock(args.robot_ip)
    samples: List[Sample] = []
    try:
        robot = Robot(args.robot_ip)
        robot.recover_from_errors()
        robot.relative_dynamics_factor = args.dynamics
        center_pose = np.asarray(robot.current_cartesian_state.pose.end_effector_pose.matrix, dtype=np.float64)
        offsets = default_offsets(args.max_translation, args.max_angle_deg)[: args.num_poses]

        for i, offset in enumerate(offsets):
            dx, dy, dz, roll, pitch, yaw = offset
            target = center_pose @ make_local_delta(dx, dy, dz, roll, pitch, yaw)
            print(
                f"Pose {i + 1}/{len(offsets)}: "
                f"d=({dx:+.3f},{dy:+.3f},{dz:+.3f}) m, "
                f"rpy=({roll:+.1f},{pitch:+.1f},{yaw:+.1f}) deg"
            )
            robot.move(CartesianMotion(Affine(target), ReferenceType.Absolute, relative_dynamics_factor=args.dynamics))
            time.sleep(args.settle_sec)
            capture_at_current_pose(args, robot, samples)

        print("Returning to the starting pose.")
        robot.move(CartesianMotion(Affine(center_pose), ReferenceType.Absolute, relative_dynamics_factor=args.dynamics))
        print(f"Saved {len(samples)} valid samples to {os.path.join(args.output_dir, 'dataset.json')}")
    finally:
        lock_file.close()


if __name__ == "__main__":
    main()
