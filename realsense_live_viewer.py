#!/usr/bin/env python3

import argparse
import os
import time
import tkinter as tk
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageTk
import pyrealsense2 as rs


class RealSenseLiveViewer:
    def __init__(self, args) -> None:
        self.args = args
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        if args.serial:
            self.config.enable_device(args.serial)
        self.config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
        self.pipeline.start(self.config)

        self.root = tk.Tk()
        self.root.title("D435i color preview - q quit, s save")
        self.label = tk.Label(self.root)
        self.label.pack()
        self.status = tk.StringVar(value="Starting RealSense...")
        tk.Label(self.root, textvariable=self.status, anchor="w").pack(fill="x")
        self.root.bind("q", lambda _event: self.close())
        self.root.bind("<Escape>", lambda _event: self.close())
        self.root.bind("s", lambda _event: self.save_frame())
        self.frame_rgb = None
        self.photo = None
        self.last_time = time.time()
        self.fps = 0.0

    def save_frame(self) -> None:
        if self.frame_rgb is None:
            return
        Path(self.args.output_dir).mkdir(parents=True, exist_ok=True)
        path = os.path.join(self.args.output_dir, "live_preview_saved.png")
        Image.fromarray(self.frame_rgb).save(path)
        self.status.set(f"Saved {path}")

    def draw_overlay(self, image: Image.Image) -> Image.Image:
        draw = ImageDraw.Draw(image)
        w, h = image.size
        margin = self.args.margin
        draw.rectangle([margin, margin, w - margin, h - margin], outline=(0, 255, 0), width=2)
        draw.text(
            (10, 10),
            f"D435i color {w}x{h}  {self.fps:.1f} FPS | q quit, s save | keep full chessboard inside green box",
            fill=(0, 255, 0),
        )
        return image

    def update(self) -> None:
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)
            color = frames.get_color_frame()
            if color:
                bgr = np.asanyarray(color.get_data())
                self.frame_rgb = bgr[:, :, ::-1].copy()
                now = time.time()
                dt = max(now - self.last_time, 1e-6)
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps else 1.0 / dt
                self.last_time = now
                pil = Image.fromarray(self.frame_rgb)
                pil = self.draw_overlay(pil)
                self.photo = ImageTk.PhotoImage(pil)
                self.label.configure(image=self.photo)
                self.status.set("Move board until all 7x5 inner corners are visible, then run preview-only detection.")
        except Exception as exc:  # noqa: BLE001
            self.status.set(f"RealSense read error: {exc}")
        self.root.after(10, self.update)

    def close(self) -> None:
        try:
            self.pipeline.stop()
        finally:
            self.root.destroy()

    def run(self) -> None:
        self.update()
        self.root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live D435i color preview for hand-eye calibration board placement.")
    parser.add_argument("--serial", default="")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--margin", type=int, default=30)
    parser.add_argument("--output-dir", default="/home/mscape/camera_cali/dataset_realsense_preview")
    args = parser.parse_args()
    RealSenseLiveViewer(args).run()


if __name__ == "__main__":
    main()
