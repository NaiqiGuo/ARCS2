"""Check live angular velocity from Movella DOTs by sensor role."""

import argparse
from contextlib import contextmanager
from time import monotonic, sleep


@contextmanager
def live_devices(sensor_addresses, rate, *, orientation=False):
    import movelladot_pc_sdk as sdk
    if __package__:
        from .xdpchandler import XdpcHandler
    else:
        from xdpchandler import XdpcHandler

    handler = XdpcHandler(max_buffer_size=2 * rate)
    if not handler.initialize():
        raise RuntimeError("Could not initialize the Movella DOT SDK.")
    started = []
    try:
        handler.scanForDots()
        handler.connectDots()
        devices = {str(device.bluetoothAddress()).upper(): device
                   for device in handler.connectedDots()}
        selected = {role: address.upper() for role, address in sensor_addresses.items()}
        missing = [address for address in selected.values() if address not in devices]
        if missing:
            raise RuntimeError(f"Could not connect to DOTs: {', '.join(missing)}")

        mode = sdk.XsPayloadMode_CustomMode3 if orientation else sdk.XsPayloadMode_RateQuantities
        for address in selected.values():
            device = devices[address]
            if not device.setOutputRate(rate):
                raise RuntimeError(f"Could not set {address} to {rate} Hz: {device.lastResultText()}")
            if not device.startMeasurement(mode):
                raise RuntimeError(f"Could not start {address}: {device.lastResultText()}")
            started.append(device)

        yield handler, {role: devices[address].bluetoothAddress()
                        for role, address in selected.items()}
    finally:
        try:
            for device in started:
                if not device.stopMeasurement():
                    print(f"Could not stop {device.bluetoothAddress()}: {device.lastResultText()}")
        finally:
            handler.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imu", action="append", default=[], metavar="ROLE=ADDRESS",
                        help="sensor role and Bluetooth address; repeat for every DOT")
    parser.add_argument("--upper-arm", help="upper-arm DOT Bluetooth address")
    parser.add_argument("--forearm", help="forearm DOT Bluetooth address")
    parser.add_argument("--rate", type=int, default=60, help="DOT output rate in Hz")
    parser.add_argument("--duration", type=float, default=10.0, help="measurement time in seconds")
    args = parser.parse_args()
    sensors = {role: address.strip() for role, address in
               (("uarm", args.upper_arm), ("farm", args.forearm)) if address}
    for spec in args.imu:
        role, _, address = (part.strip() for part in spec.partition("="))
        role = role.lower()
        if not role or not address or role in sensors:
            parser.error(f"Expected a unique ROLE=ADDRESS for --imu, got {spec!r}.")
        sensors[role] = address
    if not sensors:
        parser.error("Specify at least one DOT using --imu ROLE=ADDRESS.")
    if len({address.upper() for address in sensors.values()}) != len(sensors):
        parser.error("Assign a different DOT address to each role.")
    if not 0 < args.rate <= 65535 or not 0 < args.duration < float("inf"):
        parser.error("Specify a valid positive rate and a finite positive duration.")

    try:
        with live_devices(sensors, args.rate) as (handler, addresses):
            monitor(handler, addresses, args.duration)
    except (ImportError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        print("Live measurement stopped.")


def monitor(handler, addresses, duration):
    started = last_report = monotonic()
    counts = dict.fromkeys(addresses, 0)
    total = counts.copy()
    latest = {}
    while monotonic() - started < duration:
        for role, address in addresses.items():
            packet = handler.getNextPacket(address)
            while packet is not None:
                if packet.containsSampleTimeFine() and packet.containsCalibratedGyroscopeData():
                    gyro = packet.calibratedGyroscopeData()
                    latest[role] = (packet.sampleTimeFine(), tuple(gyro[i] for i in range(3)))
                    counts[role] += 1
                packet = handler.getNextPacket(address)

        now = monotonic()
        if now - last_report >= 1 or now - started >= duration:
            for role in addresses:
                rate = counts[role] / (now - last_report)
                if counts[role]:
                    tick, gyro = latest[role]
                    xyz = ", ".join(f"{axis:+.3f}" for axis in gyro)
                    print(f"{role}: {rate:.1f} Hz | tick {tick} | gyro [{xyz}] rad/s")
                else:
                    print(f"{role}: no gyroscope packets this interval")
                total[role] += counts[role]
                counts[role] = 0
            last_report = now
        sleep(0.001)

    silent = [role for role in addresses if not total[role] and not counts[role]]
    if silent:
        raise RuntimeError(f"No timestamped gyroscope packets from: {', '.join(silent)}")


if __name__ == "__main__":
    main()
