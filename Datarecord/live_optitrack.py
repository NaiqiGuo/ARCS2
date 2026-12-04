"""Receive live OptiTrack ground-truth frames from Motive over NatNet."""

import argparse
from contextlib import contextmanager
from queue import Empty, Full, Queue
from time import monotonic


@contextmanager
def motive_frames(server, interface, *, command_port=1510, data_port=1511):
    """Yield a bounded queue of (host arrival time, NatNet DataFrame) pairs."""
    try:
        from natnet import NatNetClient
    except ImportError as error:
        raise RuntimeError("Install the receiver with: python -m pip install natnet==0.3.0") from error

    frames = Queue(maxsize=240)

    def receive(frame):
        sample = (monotonic(), frame)
        try:
            frames.put_nowait(sample)
        except Full:
            try:
                frames.get_nowait()
            except Empty:
                pass  # The consumer freed the queue between calls.
            frames.put_nowait(sample)

    client = NatNetClient(server_ip_address=server, local_ip_address=interface,
                          command_port=command_port, data_port=data_port,
                          use_multicast=False)
    client.on_data_frame_received_event.handlers.append(receive)
    try:
        try:
            client.connect(timeout=5)
        except TimeoutError as error:
            raise RuntimeError(
                f"Motive did not answer on {server}:{command_port}. "
                "Check NatNet Enable, Unicast, and the selected Local Interface."
            ) from error
        client.run_async()
        yield frames
    finally:
        client.shutdown()


def monitor(frames, duration):
    started = last_report = last_frame = monotonic()
    count = 0
    while monotonic() - started < duration:
        try:
            received_at, frame = frames.get(timeout=0.25)
        except Empty:
            if monotonic() - last_frame >= 5:
                raise RuntimeError("Connected to Motive, but no NatNet frames arrived for 5 seconds.")
            continue

        last_frame = received_at
        count += 1
        elapsed = received_at - last_report
        if elapsed >= 1:
            bones = [bone for skeleton in frame.skeletons for bone in skeleton.rigid_bodies
                     if bone.tracking_valid is not False]
            markers = frame.labeled_markers
            print(f"Frame {frame.prefix.frame_number} | Motive t={frame.suffix.timestamp:.3f} s | "
                  f"{count / elapsed:.1f} frames/s | {len(frame.skeletons)} skeletons | "
                  f"{len(bones)} tracked bones | {len(markers)} labeled markers", flush=True)
            if bones:
                print(f"  Bone {bones[0].id_num} XYZ: {bones[0].pos}", flush=True)
            if markers:
                print(f"  Marker {markers[0].id_num} XYZ: {markers[0].pos}", flush=True)
            if not bones and not markers:
                print("  Stream connected. No tracked skeleton bones or labeled markers in this frame.",
                      flush=True)
            count = 0
            last_report = received_at


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="127.0.0.1", help="Motive's selected Local Interface IP")
    parser.add_argument("--interface", help="This laptop's IP on the NatNet network (defaults to --server for same-PC use)")
    parser.add_argument("--command-port", type=int, default=1510)
    parser.add_argument("--data-port", type=int, default=1511)
    parser.add_argument("--duration", type=float, default=float("inf"), help="seconds to monitor (default: until Ctrl+C)")
    args = parser.parse_args()
    if not args.duration > 0:
        parser.error("--duration must be positive")

    try:
        with motive_frames(args.server, args.interface or args.server,
                           command_port=args.command_port, data_port=args.data_port) as frames:
            print(f"Connected to Motive at {args.server}. Waiting for frames (Ctrl+C stops).", flush=True)
            monitor(frames, args.duration)
    except (RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        print("NatNet receiver stopped.")


if __name__ == "__main__":
    main()
