"""Run live single-camera arm fusion with five Movella DOTs and optional Motive input."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
from pathlib import Path
from queue import Empty
import sys
from threading import Event, Thread
from time import monotonic


ROOT = Path(__file__).resolve().parent.parent
ROLES = ("uarm", "farm", "back", "thigh", "lowerleg")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--imu", action="append", required=True, metavar="ROLE=ADDRESS",
                        help="repeat for uarm, farm, back, thigh, lowerleg")
    parser.add_argument("--motive", metavar="IP", help="Motive NatNet server IP (unicast)")
    parser.add_argument("--motive-interface", metavar="IP", help="local IP if Motive runs on another PC")
    parser.add_argument("--camera-delay-ms", type=float, default=0,
                        help="subtract measured camera-vs-IMU arrival delay from camera timestamps")
    parser.add_argument("--output", type=Path, help="write timestamped results as JSON Lines")
    args = parser.parse_args()
    addresses = {}
    for entry in args.imu:
        role, _, address = entry.partition("=")
        role, address = role.strip().lower(), address.strip().upper()
        if role not in ROLES or role in addresses or not address or address in addresses.values():
            parser.error(f"invalid or duplicate IMU mapping: {entry}")
        addresses[role] = address
    if set(addresses) != set(ROLES):
        parser.error("provide one address for each role: " + ", ".join(ROLES))
    if args.motive_interface and not args.motive:
        parser.error("--motive-interface requires --motive")
    args.imu = addresses
    return args


def run(args):
    import cv2
    import numpy as np
    import toml

    sys.path.insert(0, str(ROOT))
    from Datarecord.live_imu import live_devices
    from Datarecord.live_optitrack import motive_frames
    from Datapreprocessing.poseEstimation_yolo_offline import KEYPOINT_DICT, load_pose_model, select_person
    from estimatePose import ArmParticleFilter
    from main1 import load_latest_gyro_bias
    from utilspy.angle_between_vectors import angle_between_vectors
    from utilspy.qInv import qInv
    from utilspy.qMul import qMul
    from utilspy.transFromQuat import transFromQuat

    cfg = toml.load(ROOT / "config" / "config.toml")
    estimation = cfg["estimation"]
    params = estimation["other_parameters"]
    side = params.get("body_side", "right").lower()
    joints = [KEYPOINT_DICT[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "wrist")]
    camera_params = estimation["camera_parameters"]
    camera = (camera_params["fx"], camera_params["fy"],
              np.asarray(estimation["transformation_matrix"]["T_cw"]))
    q_ei = qInv(np.asarray(estimation["transform_quaternion"]["q_ie"]).reshape(4, 1))
    bias_result = load_latest_gyro_bias(ROOT / "Data" / cfg["project"]["project_name"])
    if bias_result is None:
        farm_bias = [0.3022778628443215, -1.5259842610133334, -0.26910324191867685]
        uarm_bias = [1.2221464238998792, -1.2663199782371521, 1.4864542516072592]
        print("No project-specific gyro bias found. Using the legacy arm biases.")
    else:
        farm_bias, uarm_bias, bias_path = bias_result
        print(f"Using gyro bias: {bias_path}")
    biases = {"uarm": np.deg2rad(uarm_bias), "farm": np.deg2rad(farm_bias)}
    model = load_pose_model()
    stop = Event()
    images = deque(maxlen=1)
    capture_error = Event()

    def read_camera(capture):
        while not stop.is_set():
            ready, image = capture.read()
            if not ready:
                capture_error.set()
                return
            images.append((monotonic(), image))

    with ExitStack() as stack:
        motive = None
        if args.motive:
            motive = stack.enter_context(motive_frames(args.motive, args.motive_interface or args.motive))
        handler, addresses = stack.enter_context(live_devices(args.imu, int(params["hz_imu"]), orientation=True))

        capture = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Camera {args.camera} could not be opened.")
        stack.callback(capture.release)
        stack.callback(cv2.destroyAllWindows)
        thread = Thread(target=read_camera, args=(capture,), daemon=True)
        thread.start()

        def stop_camera():
            stop.set()
            thread.join(timeout=2)

        stack.callback(stop_camera)
        output = stack.enter_context(args.output.open("x", encoding="utf-8")) if args.output else None
        filters = {}
        ticks = {}
        pose = {}
        pending = {}
        processed_at = {}
        last_motive = None
        clock_start = monotonic()
        last_image = clock_start
        print("Waiting for live camera and five DOTs. Press Q in the preview or Ctrl+C to stop.")

        while not capture_error.is_set():
            try:
                captured_at, image = images.popleft()
            except IndexError:
                if monotonic() - last_image > 5:
                    raise RuntimeError("No frames arrived from the selected camera.")
                stop.wait(0.002)
                continue
            last_image = captured_at
            frame_time = captured_at - args.camera_delay_ms / 1000
            detection = select_person(model(image, verbose=False))

            for role, address in addresses.items():
                sample = pending.pop(role, None) or handler.getNextTimedPacket(address)
                while sample is not None:
                    received_at, packet = sample
                    if received_at > frame_time:
                        pending[role] = sample
                        break
                    if packet.containsOrientation():
                        raw = packet.orientationQuaternion()
                        q = np.asarray([raw.w(), raw.x(), raw.y(), raw.z()]).reshape(4, 1)
                        if np.all(np.isfinite(q)) and np.linalg.norm(q) > 0:
                            q_world = qMul(q_ei, q / np.linalg.norm(q)).reshape(4)
                            if role not in biases:
                                pose[role] = q_world
                                processed_at[role] = received_at
                            elif packet.containsSampleTimeFine() and packet.containsCalibratedGyroscopeData():
                                tick = packet.sampleTimeFine()
                                if role not in filters or received_at - processed_at[role] > 0.25:
                                    filters[role] = ArmParticleFilter(q_world, params["num_particles"], *camera)
                                else:
                                    dt = ((tick - ticks[role]) & 0xffffffff) * 1e-6
                                    if 0 < dt <= 0.25:
                                        gyro = packet.calibratedGyroscopeData()
                                        rate = np.array([gyro[i] for i in range(3)]) - biases[role]
                                        if np.all(np.isfinite(rate)):
                                            filters[role].predict(rate, dt)
                                ticks[role] = tick
                                processed_at[role] = received_at
                    sample = handler.getNextTimedPacket(address)

            if detection is not None:
                points, scores = detection
                arm = np.array([(*points[i], scores[i]) for i in joints])
                for role, pair in (("uarm", arm[:2]), ("farm", arm[1:])):
                    if (role in filters and frame_time - processed_at[role] <= 0.10
                            and np.all(np.isfinite(pair)) and np.all(pair[:, 2] >= 0.5)):
                        filters[role].correct(pair.ravel())
                for u, v, score in arm:
                    if score >= 0.5 and np.isfinite([u, v]).all():
                        cv2.circle(image, (int(u), int(v)), 5, (80, 240, 120), -1)

            for role, estimator in filters.items():
                pose[role] = estimator.orientation()
            active = [role for role in ROLES if frame_time - processed_at.get(role, -float("inf")) <= 0.25]
            if len(active) < len(ROLES) and monotonic() - clock_start > 5:
                missing = ", ".join(role for role in ROLES if role not in active)
                status = f"Missing or stale DOT: {missing}"
            else:
                status = f"DOT streams: {len(active)}/5"
            elbow = None
            if "uarm" in active and "farm" in active:
                upper, fore = (transFromQuat(pose[role].reshape(4, 1)).T[:, 0] * -1
                               for role in ("uarm", "farm"))
                elbow = float(np.rad2deg(angle_between_vectors(-upper, fore)))
                status += f" | Elbow: {elbow:.1f} deg"

            reference = None
            if motive is not None:
                while True:
                    try:
                        last_motive = motive.get_nowait()
                    except Empty:
                        break
                if last_motive and abs(last_motive[0] - frame_time) <= 0.25:
                    arrival, frame = last_motive
                    reference = {"arrival_s": arrival, "motive_s": frame.suffix.timestamp,
                                 "frame": frame.prefix.frame_number,
                                 "skeletons": {s.id_num: {b.id_num: b.pos for b in s.rigid_bodies
                                                          if b.tracking_valid is not False}
                                               for s in frame.skeletons},
                                 "markers": {m.id_num: m.pos for m in frame.labeled_markers}}
                    status += f" | Motive {reference['frame']}"
                else:
                    status += " | Motive waiting"

            if output is not None:
                record = {"host_s": frame_time, "elbow_deg": elbow,
                          "orientation_wxyz": {role: pose[role].tolist() for role in active},
                          "motive": reference}
                output.write(json.dumps(record) + "\n")
                output.flush()

            cv2.putText(image, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 240, 120), 2)
            cv2.imshow("ARCS2 real-time", image)
            if cv2.waitKey(1) & 0xff in (ord("q"), 27):
                return

        raise RuntimeError("The camera stopped supplying frames.")


if __name__ == "__main__":
    try:
        run(arguments())
    except KeyboardInterrupt:
        pass
    except (ImportError, OSError, RuntimeError) as error:
        sys.exit(str(error))
