"""Record stationary Movella DOT data and calculate per-device gyro bias."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import shutil
import statistics
import sys
import time

import toml

try:
    from record_imu_and_camera import (
        ObsController,
        _boost_timer_resolution,
        _restore_timer_resolution,
        configure_devices_for_onboard_recording,
        coordinated_start,
        coordinated_stop,
        ensure_sync,
        export_all_expected_over_usb,
    )
    import xdpchandler as xd
except ImportError:
    from Datarecord.record_imu_and_camera import (
        ObsController,
        _boost_timer_resolution,
        _restore_timer_resolution,
        configure_devices_for_onboard_recording,
        coordinated_start,
        coordinated_stop,
        ensure_sync,
        export_all_expected_over_usb,
    )
    from Datarecord import xdpchandler as xd


GYRO_COLUMNS = ("Gyr_X", "Gyr_Y", "Gyr_Z")
SUGGESTED_ROLES = ("uarm", "farm", "back", "thigh", "lowerleg")


def _project_name() -> str:
    config_path = Path(__file__).resolve().parent.parent / "config" / "config.toml"
    config = toml.load(config_path)
    return str(config["project"]["project_name"])


def calculate_bias(csv_path: str | Path) -> tuple[list[float], list[float], int]:
    samples: list[list[float]] = []
    with Path(csv_path).open("r", encoding="utf-8-sig", errors="replace", newline="") as source:
        lines = iter(source)
        for line in lines:
            header = next(csv.reader([line]))
            if all(column in header for column in GYRO_COLUMNS):
                break
        else:
            raise ValueError(f"找不到角速度列: {csv_path}")

        indices = [header.index(column) for column in GYRO_COLUMNS]
        for row_number, row in enumerate(csv.reader(lines), start=1):
            if not row:
                continue
            try:
                values = [float(row[index]) for index in indices]
            except (IndexError, ValueError) as exc:
                raise ValueError(f"无效数据行 {row_number}: {csv_path}") from exc
            if all(math.isfinite(value) for value in values):
                samples.append(values)

    if len(samples) < 2:
        raise ValueError(f"有效静止样本不足: {csv_path}")

    bias = [statistics.median(sample[axis] for sample in samples) for axis in range(3)]
    noise = [statistics.stdev(sample[axis] for sample in samples) for axis in range(3)]
    return bias, noise, len(samples)


def assign_device_roles(devices: list[object]) -> dict[str, str]:
    """Identify each physical DOT and map its device ID to a unique body role."""
    roles: dict[str, str] = {}
    used: set[str] = set()
    print("\n需要确认每台实体 IMU 的用途。设备会闪灯，请观察是哪一台。")
    print(f"建议标签: {', '.join(SUGGESTED_ROLES)}")
    for device in devices:
        device_id = device.deviceId().toXsString()
        current_tag = str(device.deviceTagName()).strip()
        print(f"\n正在识别设备 {device_id}（当前标签: {current_tag or 'none'}）...")
        if not device.identify():
            print(f"[WARN] 设备闪灯失败: {device.lastResultText()}")
        while True:
            role = input("请输入正在闪灯设备的用途（例如 farm 或 uarm）: ").strip().lower()
            if not role:
                print("标签不能为空。")
            elif role in used:
                print(f"标签 {role!r} 已被使用，请输入唯一标签。")
            elif any(character not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for character in role):
                print("标签只能包含英文字母、数字、下划线或连字符。")
            else:
                break
        roles[device_id] = role
        used.add(role)
        if device.setDeviceTagName(role):
            print(f"设备 {device_id} 标签已设置为 {role}。")
        else:
            print(f"[WARN] 无法写入设备标签，但本次映射仍会保存: {device.lastResultText()}")
    return roles


def _recording_progress(duration: float) -> None:
    started = time.perf_counter()
    while True:
        elapsed = min(time.perf_counter() - started, duration)
        progress = elapsed / duration
        terminal_width = max(1, shutil.get_terminal_size(fallback=(80, 24)).columns - 1)
        suffix = f" {elapsed:5.1f}/{duration:g}s"
        width = max(1, min(30, terminal_width - len(suffix) - 2))
        filled = int(width * progress)
        line = f"[{'#' * filled}{'-' * (width - filled)}]{suffix}"[:terminal_width]
        sys.stdout.write("\r" + line.ljust(terminal_width))
        sys.stdout.flush()
        if elapsed >= duration:
            print()
            return
        time.sleep(0.1)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record stationary IMU data and calculate gyroscope bias")
    parser.add_argument("--duration", type=float, default=60.0, help="stationary recording duration in seconds")
    parser.add_argument("--export-timeout", type=int, default=3600, help="USB export timeout in seconds")
    return parser.parse_args()


def main() -> None:
    args = get_args()
    if args.duration <= 0:
        raise ValueError("--duration 必须大于 0")

    root = Path(__file__).resolve().parent.parent
    run_name = time.strftime("%Y%m%d_%H%M%S")
    output_dir = root / "Data" / _project_name() / "imu_bias" / "raw" / run_name
    output_dir.mkdir(parents=True, exist_ok=False)

    _boost_timer_resolution()
    handler = xd.XdpcHandler()
    manager = None
    devices: list[object] = []
    recording_active = False
    try:
        if not handler.initialize():
            raise RuntimeError("Movella DOT SDK 初始化失败")
        handler.scanForDots()
        if len(handler.detectedDots()) == 0:
            raise RuntimeError("未发现 Movella DOT")
        handler.connectDots()
        devices = list(handler.connectedDots())
        if not devices:
            raise RuntimeError("无法连接 Movella DOT")

        device_tags = assign_device_roles(devices)
        missing_arm_roles = {"farm", "uarm"} - set(device_tags.values())
        if missing_arm_roles:
            print(
                "[WARN] 未分配 " + ", ".join(sorted(missing_arm_roles))
                + "；main1.py 将无法自动应用对应零偏。"
            )
        configure_devices_for_onboard_recording(devices)
        manager = handler.manager()
        if not ensure_sync(manager, devices):
            raise RuntimeError("IMU 同步失败")

        print("\n请把所有 IMU 放在稳定桌面上，校准期间不要触碰或移动。")
        input("准备好后按 Enter；程序将在 5 秒倒计时后开始记录...")
        started_ids, index_hints = coordinated_start(
            ObsController(), False, devices, logger=None
        )
        if not started_ids:
            raise RuntimeError("没有 IMU 成功开始录制")
        recording_active = True

        print(f"静止记录 {args.duration:g} 秒...")
        _recording_progress(args.duration)
        coordinated_stop(ObsController(), False, devices, logger=None)
        recording_active = False
        time.sleep(1.0)

        print("停止同步并关闭蓝牙连接...")
        manager.stopSync()
        manager.close()

        exported = export_all_expected_over_usb(
            handler,
            started_ids,
            index_hints,
            timeout_s=args.export_timeout,
            output_dir=output_dir,
        )
        if not exported:
            raise RuntimeError("没有成功导出任何校准 CSV")

        result: dict[str, object] = {
            "calibration": {
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "duration_seconds": float(args.duration),
                "unit": "degree_per_second",
            },
            "devices": {},
        }
        device_results = result["devices"]
        assert isinstance(device_results, dict)
        print("\n陀螺仪零偏结果（degree/s）：")
        for device_id, csv_path in sorted(exported.items()):
            bias, noise, sample_count = calculate_bias(csv_path)
            device_results[device_id] = {
                "tag": device_tags.get(device_id, "unknown"),
                "csv": Path(csv_path).name,
                "sample_count": sample_count,
                "bias_deg_s": bias,
                "noise_std_deg_s": noise,
            }
            print(
                f"  {device_tags.get(device_id, 'unknown')} ({device_id}): "
                f"bias=[{bias[0]:.6f}, {bias[1]:.6f}, {bias[2]:.6f}], "
                f"noise_std=[{noise[0]:.6f}, {noise[1]:.6f}, {noise[2]:.6f}]"
            )
            if max(noise) > 1.0:
                print(f"  [WARN] {device_tags.get(device_id, device_id)} 噪声较大，请确认校准期间设备完全静止。")

        bias_path = output_dir / "bias.toml"
        with bias_path.open("w", encoding="utf-8") as output:
            toml.dump(result, output)
        print(f"\n校准文件已保存: {bias_path}")
    finally:
        if recording_active and devices:
            try:
                coordinated_stop(ObsController(), False, devices, logger=None)
            except Exception:
                pass
        if manager is not None:
            try:
                manager.stopSync()
            except Exception:
                pass
            try:
                manager.close()
            except Exception:
                pass
        _restore_timer_resolution()


if __name__ == "__main__":
    main()
