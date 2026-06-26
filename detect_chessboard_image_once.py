#!/usr/bin/env python3

import argparse
import json
import os

import cv2
import numpy as np


def build_object_points(cols: int, rows: int, square_size: float) -> np.ndarray:
    objp = np.zeros((rows * cols, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid * square_size
    return objp


def draw_debug(image, corners, rvec, tvec, camera_matrix, dist_coeffs, pattern_cols, pattern_rows, square_size):
    debug = image.copy()
    cv2.drawChessboardCorners(debug, (pattern_cols, pattern_rows), corners, True)
    axis = np.float32(
        [
            [0.0, 0.0, 0.0],
            [square_size * 2.0, 0.0, 0.0],
            [0.0, square_size * 2.0, 0.0],
            [0.0, 0.0, square_size * 2.0],
        ]
    )
    imgpts, _ = cv2.projectPoints(axis, rvec, tvec, camera_matrix, dist_coeffs)
    origin = tuple(np.round(imgpts[0, 0]).astype(int))
    for idx, color in zip(range(1, 4), [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        cv2.line(debug, origin, tuple(np.round(imgpts[idx, 0]).astype(int)), color, 3)
    return debug


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect chessboard in an already captured rectified image.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--camera-matrix-json", required=True)
    parser.add_argument("--dist-coeffs-json", default="[0, 0, 0, 0, 0]")
    parser.add_argument("--pattern-cols", type=int, default=7)
    parser.add_argument("--pattern-rows", type=int, default=5)
    parser.add_argument("--square-size", type=float, default=0.033)
    args = parser.parse_args()

    camera_matrix = np.array(json.loads(args.camera_matrix_json), dtype=np.float64).reshape(3, 3)
    dist_coeffs = np.array(json.loads(args.dist_coeffs_json), dtype=np.float64).reshape(-1, 1)
    image = cv2.imread(args.image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read image: {args.image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, (args.pattern_cols, args.pattern_rows), None)
    if not found:
        failed_path = os.path.join(args.output_dir, "last_failed_left_sdk.png")
        cv2.imwrite(failed_path, image)
        raise SystemExit("Chessboard not detected")

    corners = corners.astype(np.float32)
    object_points = build_object_points(args.pattern_cols, args.pattern_rows, args.square_size)
    ok, rvec, tvec = cv2.solvePnP(object_points, corners, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise SystemExit("solvePnP failed")
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
    reproj = np.linalg.norm(projected.reshape(-1, 2) - corners.reshape(-1, 2), axis=1).mean()

    os.makedirs(os.path.join(args.output_dir, "debug"), exist_ok=True)
    debug_path = os.path.join("debug", f"sample_{args.index:03d}.png")
    cv2.imwrite(
        os.path.join(args.output_dir, debug_path),
        draw_debug(image, corners, rvec, tvec, camera_matrix, dist_coeffs, args.pattern_cols, args.pattern_rows, args.square_size),
    )

    rel_image_path = os.path.relpath(args.image_path, args.output_dir)
    print(
        json.dumps(
            {
                "image_path": rel_image_path,
                "debug_path": debug_path,
                "board_rvec": rvec.reshape(-1).astype(float).tolist(),
                "board_tvec": tvec.reshape(-1).astype(float).tolist(),
                "reprojection_error": float(reproj),
                "image_width": int(image.shape[1]),
                "image_height": int(image.shape[0]),
                "camera_matrix": camera_matrix.astype(float).tolist(),
                "dist_coeffs": dist_coeffs.reshape(-1).astype(float).tolist(),
            }
        )
    )


if __name__ == "__main__":
    main()
