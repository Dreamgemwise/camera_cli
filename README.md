# Franka + RealSense D435i Hand-Eye Calibration

This repository contains the working hand-eye calibration flow for a Franka arm with an Intel RealSense D435i mounted near `panda_hand`.

The current pipeline is:

1. Preview the D435i color image and place the chessboard.
2. Move the Franka through small Cartesian offsets with FCI.
3. Capture one RealSense color frame at each settled pose.
4. Detect a `7 x 5` inner-corner chessboard and solve PnP.
5. Solve hand-eye calibration with OpenCV `calibrateHandEye`.
6. Report reprojection error and target-in-base consistency error.

The final validated result is stored in:

```text
/home/mscape/camera_cali/dataset_fci_realsense/handeye_result.json
```

## Hardware Setup

- Robot: Franka arm
- Robot base frame: `panda_link0`
- Hand frame: `panda_hand`
- Camera: Intel RealSense D435i color stream
- Calibration target: `8 x 6` chessboard squares
- OpenCV pattern size: `7 x 5` inner corners
- Square size: `0.033 m`

## Files

- `auto_fci_realsense_handeye.py`: autonomous Franka FCI motion and image capture.
- `realsense_color_capture_once.py`: captures one D435i color image and intrinsics.
- `detect_chessboard_image_once.py`: detects the chessboard and runs `solvePnP`.
- `calibrate_realsense_handeye.py`: solves hand-eye calibration and writes final metrics.
- `realsense_live_viewer.py`: live D435i preview window.
- `dataset_fci_realsense/`: final captured dataset and calibration result.

## 1. Live Camera Preview

Use this before moving the robot automatically. It lets you confirm the chessboard is fully visible.

```bash
/home/mscape/miniforge3/envs/polymetis/bin/python \
  /home/mscape/camera_cali/realsense_live_viewer.py \
  --output-dir /home/mscape/camera_cali/dataset_realsense_preview
```

Keys:

- `q` or `Esc`: close the window.
- `s`: save the current frame to `live_preview_saved.png`.

If the camera is busy, close any old viewer process first:

```bash
fuser -v /dev/video*
```

## 2. Preview Chessboard Detection

This captures one D435i frame and checks whether the `7 x 5` inner corners can be detected.

```bash
python3 /home/mscape/camera_cali/auto_fci_realsense_handeye.py \
  --output-dir /home/mscape/camera_cali/dataset_fci_realsense_preview \
  --pattern-cols 7 \
  --pattern-rows 5 \
  --square-size 0.033 \
  --preview-only
```

Expected output should include a reprojection error, for example:

```text
Preview/detection saved ... reprojection error 0.4xx px
```

## 3. Autonomous Capture

Move the robot manually to a safe starting pose first:

- The full chessboard is visible.
- The gripper/camera bracket does not occlude inner corners.
- There is at least a few centimeters of free space around the current pose.
- The emergency stop is reachable.

Then run:

```bash
python3 /home/mscape/camera_cali/auto_fci_realsense_handeye.py \
  --robot-ip 172.16.0.2 \
  --output-dir /home/mscape/camera_cali/dataset_fci_realsense \
  --pattern-cols 7 \
  --pattern-rows 5 \
  --square-size 0.033 \
  --max-translation 0.020 \
  --max-angle-deg 5 \
  --num-poses 15 \
  --settle-sec 1.5
```

The script first verifies chessboard detection. It only starts physical robot motion after you type exactly:

```text
YES
```

Generated files:

- `dataset_fci_realsense/images/sample_XXX_realsense.png`
- `dataset_fci_realsense/debug/sample_XXX.png`
- `dataset_fci_realsense/dataset.json`

## 4. Solve Calibration

Run the solver after capture:

```bash
python3 /home/mscape/camera_cali/calibrate_realsense_handeye.py \
  --dataset /home/mscape/camera_cali/dataset_fci_realsense/dataset.json \
  --method daniilidis
```

Outputs:

- `handeye_result.json`: final transform and error metrics.
- `handeye_compare_results.json`: comparison across OpenCV methods.

## Current Result

The current saved result uses `daniilidis`:

```text
camera_in_hand xyz:
-0.1079322126  0.0125714330  -0.0548287282

camera_in_hand quaternion xyzw:
-0.1838306760  0.1873751204  -0.7084281638  0.6551537099
```

Error metrics:

```text
Samples used: 15 / 15
Mean reprojection error: 0.400 px

Target-in-base translation consistency:
mean   = 1.161 mm
median = 1.096 mm
max    = 3.145 mm

Target-in-base rotation consistency:
mean = 0.118 deg
max  = 0.466 deg
```

Result path:

```text
/home/mscape/camera_cali/dataset_fci_realsense/handeye_result.json
```

## Transform Convention

`camera_in_hand` means:

```text
T_panda_hand_camera_color_optical_frame
```

In other words, it transforms points from the camera optical frame into the `panda_hand` frame.

The static TF fields are also saved in `handeye_result.json`:

```json
"static_tf_camera_in_hand": {
  "parent": "panda_hand",
  "child": "camera_color_optical_frame",
  "translation_xyz_m": [...],
  "quaternion_xyzw": [...]
}
```

## Notes

- The D435i color intrinsics and distortion coefficients are read from `pyrealsense2`.
- Images are not manually rectified; `solvePnP` uses the RealSense distortion coefficients.
- Do not install CUDA toolkit for this workflow.
- If quality drops, first check camera occlusion, chessboard flatness, glare, and whether the robot is fully settled before capture.
