#!/usr/bin/env python3
"""
drone_sensor_reader.py
══════════════════════════════════════════════════════════════════════════════
Reads sensor data from Pixhawk via MAVLink (pymavlink) and writes it to POSIX
shared memory so that the C++ programme (shmem_pid_tuner) can consume it.

Shared memory layout  (/drone_sensor_shm)  — mirrors SensorData struct in C++:
  ┌──────────────────────────────────────────────────────┐
  │  float  vx_flow      (m/s  optical-flow body X)      │  4 bytes
  │  float  vy_flow      (m/s  optical-flow body Y)      │  4 bytes
  │  float  flow_comp_x  (compensated flow X)            │  4 bytes
  │  float  flow_comp_y  (compensated flow Y)            │  4 bytes
  │  float  ground_dist  (m    rangefinder / sonar)      │  4 bytes
  │  float  vx_imu       (m/s  IMU-integrated body X)    │  4 bytes
  │  float  vy_imu       (m/s  IMU-integrated body Y)    │  4 bytes
  │  float  vz_imu       (m/s  IMU-integrated body Z)    │  4 bytes
  │  float  roll         (rad)                           │  4 bytes
  │  float  pitch        (rad)                           │  4 bytes
  │  float  yaw          (rad)                           │  4 bytes
  │  float  alt_rel      (m    relative altitude AMSL)   │  4 bytes
  │  float  hdg          (degrees 0-360)                 │  4 bytes
  │  uint8_t valid       (1 = fresh data)                │  1 byte
  │  uint8_t _pad[3]     (alignment padding)             │  3 bytes
  └──────────────────────────────────────────────────────┘
  Total: 13×4 + 1 + 3 = 56 bytes

Usage:
    python3 drone_sensor_reader.py [--port /dev/ttyAMA0] [--baud 57600]
                                   [--loop-hz 50] [--verbose]

Dependencies:
    pip install pymavlink posix_ipc
══════════════════════════════════════════════════════════════════════════════
"""

import argparse
import math
import signal
import struct
import sys
import time

# ── Optional import guard ─────────────────────────────────────────────────────
try:
    from pymavlink import mavutil
except ImportError:
    print("[ERROR] pymavlink not installed. Run: pip install pymavlink")
    sys.exit(1)

try:
    import posix_ipc
    import mmap
except ImportError:
    print("[ERROR] posix_ipc not installed. Run: pip install posix_ipc")
    sys.exit(1)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Constants
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SHM_SENSOR_NAME = "/drone_sensor_shm"   # POSIX shm for sensor → C++ path
SHM_VEL_NAME    = "/drone_velocity_shm" # POSIX shm written by C++ ArUco code

# struct SensorData pack format (must match C++ struct exactly)
# 13 floats + 1 uint8 + 3 pad bytes
SENSOR_FMT  = "=13fB3x"   # '=' = native byte order, no alignment padding
SENSOR_SIZE = struct.calcsize(SENSOR_FMT)  # 56 bytes

# struct VelocityCmd (read-only monitoring)
VEL_FMT  = "=4fB3x"  # vx vy vz vyaw + valid + 3 pad = 20 bytes
VEL_SIZE = struct.calcsize(VEL_FMT)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Shared Memory helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def open_or_create_shm(name: str, size: int):
    """Open (or create) a POSIX shared memory object and return (shm, mm)."""
    try:
        shm = posix_ipc.SharedMemory(name, posix_ipc.O_CREAT | posix_ipc.O_RDWR,
                                     size=size)
    except posix_ipc.ExistentialError:
        shm = posix_ipc.SharedMemory(name, posix_ipc.O_RDWR)
    mm = mmap.mmap(shm.fd, size)
    shm.close_fd()
    return shm, mm


def open_existing_shm_ro(name: str, size: int):
    """Open an existing POSIX shm read-only. Returns None if not found."""
    try:
        shm = posix_ipc.SharedMemory(name)
        mm = mmap.mmap(shm.fd, size, access=mmap.ACCESS_READ)
        shm.close_fd()
        return shm, mm
    except posix_ipc.ExistentialError:
        return None, None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MAVLink connection helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def connect_mavlink(port: str, baud: int, retries: int = 10):
    """Connect to Pixhawk, request data streams, return master."""
    print(f"[MAVLINK] Connecting to {port} @ {baud} baud …", flush=True)
    for attempt in range(1, retries + 1):
        try:
            master = mavutil.mavlink_connection(port, baud=baud)
            master.wait_heartbeat(timeout=5)
            print(f"[MAVLINK] Heartbeat received (sys={master.target_system} "
                  f"comp={master.target_component}) on attempt {attempt}")
            # Request data streams
            _request_streams(master)
            return master
        except Exception as exc:
            print(f"[MAVLINK] Attempt {attempt}/{retries} failed: {exc}")
            time.sleep(2)
    print("[MAVLINK] Could not connect. Exiting.")
    sys.exit(1)


def _request_streams(master):
    """Ask Pixhawk to stream the messages we need."""
    streams = [
        (mavutil.mavlink.MAV_DATA_STREAM_RAW_SENSORS,    50),
        (mavutil.mavlink.MAV_DATA_STREAM_EXTENDED_STATUS, 10),
        (mavutil.mavlink.MAV_DATA_STREAM_EXTRA1,         50),
        (mavutil.mavlink.MAV_DATA_STREAM_EXTRA2,         20),
        (mavutil.mavlink.MAV_DATA_STREAM_POSITION,       10),
    ]
    for stream_id, rate in streams:
        master.mav.request_data_stream_send(
            master.target_system,
            master.target_component,
            stream_id,
            rate,
            1,  # start
        )
        time.sleep(0.05)
    print("[MAVLINK] Data streams requested.")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Sensor aggregator
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class SensorAggregator:
    """Maintains the latest decoded sensor values from MAVLink messages."""

    def __init__(self):
        self.vx_flow     = 0.0
        self.vy_flow     = 0.0
        self.flow_comp_x = 0.0
        self.flow_comp_y = 0.0
        self.ground_dist = 0.0
        self.vx_imu      = 0.0
        self.vy_imu      = 0.0
        self.vz_imu      = 0.0
        self.roll        = 0.0
        self.pitch       = 0.0
        self.yaw         = 0.0
        self.alt_rel     = 0.0
        self.hdg         = 0.0
        self.valid       = 0

    def process(self, msg) -> bool:
        """Update internal state from a MAVLink message. Returns True if updated."""
        msg_type = msg.get_type()

        # ── Optical-flow (OPTICAL_FLOW) ──────────────────────────────────
        if msg_type == "OPTICAL_FLOW":
            self.vx_flow     = float(msg.flow_x)          # raw pixel/s or m/s depending on FC param
            self.vy_flow     = float(msg.flow_y)
            self.flow_comp_x = float(msg.flow_comp_m_x)   # compensated m/s
            self.flow_comp_y = float(msg.flow_comp_m_y)
            self.ground_dist = float(msg.ground_distance)
            self.valid = 1
            return True

        # ── Local position / velocity (LOCAL_POSITION_NED) ───────────────
        elif msg_type == "LOCAL_POSITION_NED":
            self.vx_imu = float(msg.vx)
            self.vy_imu = float(msg.vy)
            self.vz_imu = float(msg.vz)
            self.valid = 1
            return True

        # ── Attitude (ATTITUDE) ───────────────────────────────────────────
        elif msg_type == "ATTITUDE":
            self.roll  = float(msg.roll)
            self.pitch = float(msg.pitch)
            self.yaw   = float(msg.yaw)
            self.valid = 1
            return True

        # ── VFR HUD (altitude + heading) ─────────────────────────────────
        elif msg_type == "VFR_HUD":
            self.alt_rel = float(msg.alt)
            self.hdg     = float(msg.heading)
            self.valid = 1
            return True

        return False

    def pack(self) -> bytes:
        """Pack state into bytes matching SENSOR_FMT."""
        return struct.pack(
            SENSOR_FMT,
            self.vx_flow,
            self.vy_flow,
            self.flow_comp_x,
            self.flow_comp_y,
            self.ground_dist,
            self.vx_imu,
            self.vy_imu,
            self.vz_imu,
            self.roll,
            self.pitch,
            self.yaw,
            self.alt_rel,
            self.hdg,
            self.valid,   # uint8
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Main
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def parse_args():
    p = argparse.ArgumentParser(
        description="Pixhawk → POSIX shared memory sensor bridge")
    p.add_argument("--port",     default="/dev/ttyAMA0",
                   help="Serial port or udp:127.0.0.1:14550")
    p.add_argument("--baud",     type=int, default=57600,
                   help="Baud rate (ignored for UDP)")
    p.add_argument("--loop-hz",  type=float, default=50.0,
                   help="Main-loop update rate (Hz)")
    p.add_argument("--verbose",  action="store_true",
                   help="Print sensor values each loop iteration")
    return p.parse_args()


def main():
    args = parse_args()
    loop_dt = 1.0 / args.loop_hz

    # ── Connect MAVLink ───────────────────────────────────────────────────
    master = connect_mavlink(args.port, args.baud)

    # ── Open/create sensor shared memory (write)  ─────────────────────────
    print(f"[SHM] Opening sensor shm '{SHM_SENSOR_NAME}' ({SENSOR_SIZE} bytes)")
    _, sensor_mm = open_or_create_shm(SHM_SENSOR_NAME, SENSOR_SIZE)

    # ── Open velocity shared memory (read-only, written by C++ ArUco code) ─
    print(f"[SHM] Trying to open velocity shm '{SHM_VEL_NAME}' (read-only)")
    _, vel_mm = open_existing_shm_ro(SHM_VEL_NAME, VEL_SIZE)
    if vel_mm is None:
        print(f"[SHM] '{SHM_VEL_NAME}' not found yet — will retry each loop")

    aggregator = SensorAggregator()
    last_write = time.monotonic()

    # ── Graceful shutdown ─────────────────────────────────────────────────
    running = True
    def _sig(sig, frame):
        nonlocal running
        running = False
        print("\n[SIG] Caught signal – shutting down …")
    signal.signal(signal.SIGINT,  _sig)
    signal.signal(signal.SIGTERM, _sig)

    print(f"[MAIN] Sensor reader running at {args.loop_hz:.0f} Hz. "
          f"Ctrl+C to stop.\n")

    msg_count = 0
    fps_t = time.monotonic()

    while running:
        loop_start = time.monotonic()

        # ── Drain all available MAVLink messages ─────────────────────────
        while True:
            msg = master.recv_match(blocking=False)
            if msg is None:
                break
            if aggregator.process(msg):
                msg_count += 1

        # ── Write sensor data to shared memory ────────────────────────────
        now = time.monotonic()
        if now - last_write >= loop_dt:
            packed = aggregator.pack()
            sensor_mm.seek(0)
            sensor_mm.write(packed)
            last_write = now

        # ── (Optional) lazy open velocity shm ────────────────────────────
        if vel_mm is None:
            _, vel_mm = open_existing_shm_ro(SHM_VEL_NAME, VEL_SIZE)

        # ── Verbose print ─────────────────────────────────────────────────
        if args.verbose:
            # Read velocity cmd from ArUco C++ process for display
            vel_str = "N/A"
            if vel_mm is not None:
                vel_mm.seek(0)
                raw = vel_mm.read(VEL_SIZE)
                try:
                    vx, vy, vz, vyaw, valid, *_ = struct.unpack(VEL_FMT, raw)
                    vel_str = (f"vx={vx:+.3f} vy={vy:+.3f} "
                               f"vz={vz:+.3f} vyaw={vyaw:+.3f} "
                               f"valid={valid}")
                except struct.error:
                    pass

            elapsed_fps = now - fps_t
            fps_str = f"{msg_count/elapsed_fps:.0f}" if elapsed_fps > 0 else "?"

            print(
                f"\r[SENSOR] "
                f"flow=({aggregator.flow_comp_x:+.3f},{aggregator.flow_comp_y:+.3f}) "
                f"imu=({aggregator.vx_imu:+.3f},{aggregator.vy_imu:+.3f},{aggregator.vz_imu:+.3f}) "
                f"rpy=({math.degrees(aggregator.roll):+.1f}°,"
                f"{math.degrees(aggregator.pitch):+.1f}°,"
                f"{math.degrees(aggregator.yaw):+.1f}°) "
                f"alt={aggregator.alt_rel:.2f}m  "
                f"VEL: {vel_str}  "
                f"msg/s≈{fps_str}   ",
                end="", flush=True,
            )

            if elapsed_fps >= 5.0:
                msg_count = 0
                fps_t = now

        # ── Sleep remainder of loop period ────────────────────────────────
        elapsed = time.monotonic() - loop_start
        sleep_t = loop_dt - elapsed
        if sleep_t > 0:
            time.sleep(sleep_t)

    # ── Cleanup ───────────────────────────────────────────────────────────
    print("\n[MAIN] Zeroing shared memory and exiting …")
    sensor_mm.seek(0)
    sensor_mm.write(b'\x00' * SENSOR_SIZE)
    sensor_mm.close()

    try:
        posix_ipc.unlink_shared_memory(SHM_SENSOR_NAME)
        print(f"[SHM] Unlinked '{SHM_SENSOR_NAME}'")
    except Exception:
        pass

    if vel_mm is not None:
        vel_mm.close()

    print("[MAIN] Done.")


if __name__ == "__main__":
    main()
