# ARCS2 Data Collection, Pose2Sim, and Sensor-Fusion Workflow

> **Use Python 3.10.** Other Python versions are not supported by this workflow and may cause dependency or SDK compatibility problems.

ARCS2 records Movella DOT IMUs and camera video, reconstructs multi-camera 3D body keypoints with Pose2Sim, and estimates arm orientation by fusing IMU angular velocity with single-camera YOLO 2D keypoints.

The main fusion output is `Est`. `Int` and `IMU` are comparison baselines, while Pose2Sim `Ground` is the multi-camera 3D reference.

## 1. Environment and working directory

Open Anaconda Prompt or PowerShell and run all commands from the repository root:

```powershell
cd C:\Users\peer_user\Documents\GitHub\ARCS2
conda activate pose2sim
python --version
```

The version should start with:

```text
Python 3.10
```

## 2. Select the current project and body side

Edit `config/config.toml` before running any project-dependent preprocessing.

Set the project folder name:

```toml
[project]
project_name = "2026081601"
```

Set the anatomical side belonging to the participant, not the side of the displayed image:

```toml
[estimation.other_parameters]
body_side = "right"
```

Valid values are:

```toml
body_side = "right"
body_side = "left"
```

## 3. Expected project structure

Each experiment is stored under `Data/<project_name>/`:

```text
Data/<project_name>/
├── Config.toml
├── calibration/
│   ├── Calib_scene.toml
│   ├── calibration_errors.txt
│   ├── intrinsics/
│   └── extrinsics/
├── videos/
│   ├── cam01.mp4
│   ├── cam02.mp4
│   └── cam03.mp4
├── imu_data/
│   ├── uarm.csv
│   ├── farm.csv
│   ├── back.csv
│   ├── thigh.csv
│   ├── lowerleg.csv
│   └── checkboard.csv
├── measurement_data/
│   └── measurement.csv
├── ground_data/
│   └── ground.csv
└── estimation_results/
```

Do not mix results from an older project into a new project folder.

## 6. Camera calibration

Edit the project-specific file:

```text
Data/<project_name>/Config.toml
```

For calculation-based calibration:

```toml
[calibration]
calibration_type = "calculate"
```

Recalculate intrinsic parameters only when necessary:

```toml
[calibration.calculate.intrinsics]
overwrite_intrinsics = true
```

Use `false` to reuse existing intrinsic parameters. Intrinsics generally need recalculation after changing resolution, lens, focus, zoom, or relevant camera settings.

Calculate extrinsics for the current camera placement:

```toml
[calibration.calculate.extrinsics]
calculate_extrinsics = true
extrinsics_method = "scene"
```

For scene calibration, `object_coords_3d` contains known `[X, Y, Z]` coordinates in metres. Click the same physical points in the same order for every camera.

Run only calibration:

```powershell
python Datapreprocessing\run_pose2sim_all.py
```

Answer `y` for calibration and `n` for all other steps.

Calibration output is written to:

```text
Data/<project_name>/calibration/Calib_scene.toml
Data/<project_name>/calibration/calibration_errors.txt
```


## 5. Record the checkerboard IMU calibration

Record one stationary DOT fixed to the calibration board and export it as:

```text
Data/<project_name>/imu_data/checkboard.csv
```

Only one DOT is required for this step. The five body-mounted DOTs do not need to be synchronized for the checkerboard recording.



## 4. Record IMUs and camera video

Before recording:

- turn on all five Movella DOT sensors;
- open OBS and verify the correct camera preview;
- enable OBS WebSocket with settings matching the script;
- stop OBS Virtual Camera before the script starts it;
- close or disconnect the Movella DOT App so it does not compete with Python for the devices.

Run:

```powershell
python Datarecord\record_imu_and_camera.py
```

Press `r` when prompted. The script waits approximately five seconds and starts the IMUs and OBS Virtual Camera. Perform one clear, fast synchronization movement after recording begins. The current automatic recording duration is approximately 40 seconds; press `s` to stop earlier.

A valid run should report:

```text
IMU success count: 5 / 5
```

### Measure gyroscope bias

Before a recording session, place all DOTs on a stable table and run:

```powershell
python Datarecord\calibrate_gyro_bias.py
```

Press Enter when prompted. The script waits five seconds, records 60 seconds of
stationary onboard data, and then asks you to connect each DOT over USB. Do not
move or touch the sensors during the recording. Raw CSV files and the calculated
per-device X/Y/Z gyroscope biases are saved under:

```text
Data/<project_name>/imu_bias/raw/<timestamp>/
```

Use `--duration 30` to record for 30 seconds. The generated `bias.toml` stores
values in degrees per second and identifies each sensor by both device ID and tag.
This calibration measures gyroscope bias; it does not calibrate the orientation
of a sensor relative to the body segment.

Before recording, the script identifies each connected DOT by flashing its light.
Enter the intended body role (`uarm`, `farm`, `back`, `thigh`, or `lowerleg`) for
the flashing device. The mapping is stored by device ID, and the script also tries
to save the role as the DOT tag. Mount that same physical device at the assigned
body location during the experiment.

`Estimation/main1.py` automatically uses the newest `bias.toml` in the current
project that contains both `farm` and `uarm` tags. It prints the selected file
and bias values at startup. If no usable calibration exists, it warns and falls
back to the legacy fixed values. IMU integration uses each consecutive
`SampleTimeFine` difference, including longer intervals in the exported data.



## 7. Run Pose2Sim to generate 3D Ground Truth

Run:

```powershell
python Datapreprocessing\run_pose2sim_all.py
```

For a new project, the normal dependency order is:

1. calibration;
2. pose estimation;
3. camera synchronization;
4. person association;
5. triangulation;
6. filtering;
7. optional marker augmentation;
8. optional OpenSim kinematics.

The required estimation reference is:

```text
Data/<project_name>/ground_data/ground.csv
```

Pose estimation produces per-camera 2D JSON keypoints. Triangulation combines synchronized 2D keypoints from multiple cameras into 3D coordinates.

Keep only the formal camera videos in `videos/` while running Pose2Sim. A derived file such as `cam01_pose.mp4` may be mistaken for a fourth camera and cause:

```text
Found 3 cameras in the calibration file, and 4 cameras based on the number of pose folders.
```

Move derived videos into a separate `visualization/` directory before rerunning Pose2Sim.

## 8. Extract single-camera YOLO 2D measurements

Run this after Pose2Sim so its derived video cannot interfere with camera discovery:

```powershell
python Datapreprocessing\poseEstimation_yolo_offline.py
```

The script reads:

```text
Data/<project_name>/videos/cam01.mp4
```

Its main output is:

```text
Data/<project_name>/measurement_data/measurement.csv
```

Each row contains frame index, 2D pixel coordinates `(u, v)`, and confidence for the selected-side shoulder, elbow, wrist, hip, knee, and ankle.

The script also creates:

```text
Data/<project_name>/videos/cam01_pose.mp4
```

In the current compatibility implementation this video may contain unannotated original frames. It is not the main numerical output. Move it out of `videos/` before running Pose2Sim again.

Changing `body_side` requires rerunning this step because `measurement.csv` is overwritten with the selected side.

## 9. Synchronize IMU and image measurements

Run:

```powershell
python Datapreprocessing\get_idx_sync.py
```

In the first plot, click the horizontal sample position of a clear synchronization movement in the IMU acceleration curves. It does not matter whether the event is most visible in X, Y, or Z; the horizontal time/sample position matters.

In the second plot, click the same physical event in the selected wrist trajectory. The script automatically uses `rwrist` or `lwrist` according to `body_side`.

It updates:

```toml
idx_sync_w = ...
idx_sync_kpts = ...
```

in `config/config.toml`.

Simultaneous recording is still necessary: it ensures both systems capture the same complete movement. This synchronization step corrects their remaining fixed start-time difference.

Run this script from the repository root because it reads `config/config.toml` using a relative path.

## 10. Transfer the selected camera calibration to Estimation

Confirm the camera selection in `config/config.toml`:

```toml
[estimation.camera_selection]
camera_key = "int_cam01_img"
camera_index = 1
```

Then run:

```powershell
python Datapreprocessing\update_config_from_calib.py
```

It updates:

- `fx` and `fy` from the selected camera intrinsic matrix;
- `T_cw` from the selected camera extrinsics;
- `hz_image` from the selected video FPS.

The YOLO source camera, `measurement.csv`, `camera_key`, and `camera_index` must refer to the same camera.

The script currently checks `Data/<project_name>/est_cam_calib/Calib_scene.toml` before `Data/<project_name>/calibration/Calib_scene.toml`. Do not leave a stale calibration in `est_cam_calib`, or explicitly ensure it contains the intended current calibration.

## 11. Calculate the IMU-to-environment quaternion

Run:

```powershell
python Datapreprocessing\calc_q_ie.py
```

It reads:

```text
Data/<project_name>/imu_data/checkboard.csv
```

and updates `q_ie` in `config/config.toml`.

Changing only `body_side` does not automatically require a new checkerboard calibration. A new setup, coordinate relationship, or calibration trial should use the matching current checkerboard data.

## 12. Run the sensor-fusion estimation

Run:

```powershell
python Estimation\main1.py
```

The four compared results are:

- `Est`: particle-filter estimate using IMU angular velocity and single-camera YOLO 2D keypoints. This is the main algorithm output.
- `Int`: gyroscope-only integration initialized from the IMU orientation. This measures drift without camera correction.
- `IMU` or `Xsens DOT`: orientation computed directly from Movella DOT quaternions.
- `Ground`: multi-camera Pose2Sim 3D reference.

The research objective is for `Est` to be closer to `Ground` than the comparison baselines. Smaller angular error is better.

Results are automatically saved to:

```text
Data/<project_name>/estimation_results/
├── angle_error_summary.txt
├── farm_direction_comparison.png
├── uarm_direction_comparison.png
└── elbow_angle_comparison.png
```

`angle_error_summary.txt` records Mean Absolute Error, standard deviation, valid sample count, body side, particle count, synchronization indices, and Ground offset.

Pose2Sim filtering and the particle filter in `main1.py` are different operations. Pose2Sim filtering smooths the reconstructed 3D Ground trajectory. The `main1.py` particle filter performs IMU-camera sensor fusion.

## 13. Generate the 3D comparison video

Run:

```powershell
python Estimation\visualize_3d.py
```

This runs `main1.py`, then displays and saves Shoulder-Elbow-Wrist directions for `Est`, `Int`, `IMU`, and `Ground`:

```text
Data/<project_name>/visualization/arm_pose_comparison.mp4
```

Additional saved outputs are:

```text
Data/<project_name>/visualization/arm_pose_comparison_snapshot.png
Data/<project_name>/visualization/visualize_3d_summary.txt
```

IMU-based results and image-based Ground are matched by timestamp, not by equal array index. For example, at 60 Hz IMU and 30 Hz video, approximately two IMU frames match one Ground frame. The visualization is trimmed to the common time interval in which both sources are available.

## 14. Inspect Ground Truth by projecting it onto video

Set the manual visual check offset in `overlay_ground_truth.py`:

```python
GROUND_OFFSET = 0
```

Then run:

```powershell
python Datapreprocessing\overlay_ground_truth.py
```

The script reads the current project, body side, and camera selection and produces a file such as:

```text
Data/<project_name>/visualization/cam01_right_overlay.mp4
Data/<project_name>/visualization/cam01_left_overlay.mp4
```

The script also saves a representative projected frame and a processing summary:

```text
Data/<project_name>/visualization/cam01_<side>_overlay_sample.png
Data/<project_name>/visualization/cam01_<side>_overlay_summary.txt
```

Use this video to check:

- joint points remain on the corresponding body joints;
- points follow movement without leading or lagging;
- the correct body side is selected;
- projection remains correct throughout the image.

Interpretation:

- constant spatial displacement suggests calibration or coordinate-transform error;
- correct alignment while stationary but leading/lagging during movement suggests time offset;
- increasing time displacement suggests FPS, dropped-frame, or clock issues;
- isolated jumping joints suggest pose detection or triangulation errors.

`GROUND_OFFSET` is measured in video frames. At 30 FPS, 10 frames equal approximately 0.333 seconds. A nonzero offset does not change `ground.csv`; it changes only which Ground frame is displayed over each video frame.

## 15. Minimal workflow after changing only the body side

1. Change `body_side` in `config/config.toml`.
2. Confirm `uarm.csv` and `farm.csv` come from the selected anatomical side.
3. Run:

```powershell
python Datapreprocessing\poseEstimation_yolo_offline.py
python Datapreprocessing\get_idx_sync.py
python Estimation\main1.py
python Estimation\visualize_3d.py
```

Optionally inspect the selected-side Ground projection:

```powershell
python Datapreprocessing\overlay_ground_truth.py
```

Camera calibration and `q_ie` do not need recalculation solely because `body_side` changes, provided the physical setup and calibration relationships remain valid.

## 16. Common errors

### `config\\config.toml` not found

Run scripts from the repository root:

```powershell
cd C:\Users\peer_user\Documents\GitHub\ARCS2
```

### No JSON files found under `pose`

Run Pose2Sim pose estimation before triangulation and confirm the per-camera JSON directories contain files.

### Calibration has three cameras but pose has four

Remove or move derived videos such as `cam01_pose.mp4` from `videos/`, and move the corresponding extra JSON directory such as `cam01_pose_json` out of `pose/`.

### `KeyError: Acc_X`

The IMU export does not contain acceleration fields or uses different column names. Re-export acceleration data before running `get_idx_sync.py`.

### OBS `StartVirtualCam` error 500

The virtual camera may already be active, or OBS/WebSocket is in an incompatible state. Stop Virtual Camera in OBS, keep OBS open with the correct preview, and let the script start it.

### OBS `StopVirtualCam` error 501

The virtual camera is already stopped or was never started successfully. Verify that an actual video recording was saved independently of Virtual Camera state.

### SimHei font warnings

Missing `SimHei` affects Chinese text rendering only. It does not change numerical estimation results.
