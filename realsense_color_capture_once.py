#!/usr/bin/env python3

import argparse
import json
import os
import time

import numpy as np
from PIL import Image
import pyrealsense2 as rs


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture one Intel RealSense D435i color frame and intrinsics.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--serial", default="")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.output_dir, "images"), exist_ok=True)

    pipeline = rs.pipeline()
    config = rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)

    profile = pipeline.start(config)
    try:
        color_frame = None
        for _ in range(max(1, args.warmup_frames)):
            frames = pipeline.wait_for_frames(timeout_ms=3000)
            color_frame = frames.get_color_frame()
        if color_frame is None:
            raise RuntimeError("No RealSense color frame received.")

        color_profile = color_frame.profile.as_video_stream_profile()
        intr = color_profile.get_intrinsics()
        bgr = np.asanyarray(color_frame.get_data())
        rgb = bgr[:, :, ::-1]

        if args.preview_only:
            image_path = "preview_left_realsense.png"
        else:
            image_path = os.path.join("images", f"sample_{args.index:03d}_realsense.png")
        Image.fromarray(np.ascontiguousarray(rgb)).save(os.path.join(args.output_dir, image_path))

        print(
            json.dumps(
                {
                    "image_path": image_path,
                    "image_width": int(intr.width),
                    "image_height": int(intr.height),
                    "timestamp_sec": time.time(),
                    "camera_matrix": [
                        [float(intr.fx), 0.0, float(intr.ppx)],
                        [0.0, float(intr.fy), float(intr.ppy)],
                        [0.0, 0.0, 1.0],
                    ],
                    "dist_coeffs": [float(x) for x in intr.coeffs[:5]],
                    "distortion_model": str(intr.model),
                    "serial": args.serial,
                }
            )
        )
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
