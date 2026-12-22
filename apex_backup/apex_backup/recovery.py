"""Forward-only backup proposal generation. Selection stays with the Supervisor."""

import json
import math
from dataclasses import asdict, dataclass

import numpy as np

from apex.supervision.diagnostics import Observation, Quantity, Telemetry
from apex.supervision.native import NS, LatchAnchor, stamp_ns, steering_window, window

from apex.supervision.startup import LaunchGrant

from .gap import GapPlanner

STATUS_SCHEMA = "apex.backup.status/1"
SPEED_SOURCE = "/vehicle/measured"


@dataclass(frozen=True)
class SpeedSample:
    timestamp_ns: int
    vx_mps: float


@dataclass(frozen=True)
class BackupStatus:
    profile_id: str
    profile_sha256: str
    controller: str
    session: str
    sequence: int
    stamp_ns: int
    valid_until_ns: int
    state: str
    reason: str
    scan_stamp_ns: int | None
    speed_stamp_ns: int | None
    lidar_valid: bool
    speed_valid: bool
    command_stamp_ns: int | None
    command_frame: str
    latch_stamp_ns: int | None
    launch_id: str | None
    speed_mps: float | None
    reference_speed_mps: float | None

    def encode(self):
        return json.dumps({"schema": STATUS_SCHEMA, **asdict(self)}, allow_nan=False)


@dataclass(frozen=True)
class Decision:
    status: BackupStatus
    pair: tuple[float, float] | None


def wire_steering(target, limits):
    """Round into the representable float32 portion of the already admissible interval."""
    low, high = limits
    value = np.float32(min(high, max(low, target)))
    if float(value) > high:
        value = np.nextafter(value, np.float32(-np.inf))
    elif float(value) < low:
        value = np.nextafter(value, np.float32(np.inf))
    return float(value) if low <= value <= high else None


def forward_feedback(reference, speed, settings):
    error = reference - speed
    requested = settings["proportional_gain_per_s"] * error
    limited = max(-settings["max_brake_mps2"], min(settings["max_drive_mps2"], requested))
    return error, requested, limited


class Recovery:
    def __init__(
        self,
        profile,
        *,
        session,
        clock,
        producer,
        scan_frame,
        speed_frame,
        command_frame,
        tuning=None,
        telemetry=None,
    ):
        self.profile, self.session, self.clock = profile, session, clock
        self.scan_frame, self.speed_frame, self.frame = scan_frame, speed_frame, command_frame
        if not all((session, scan_frame, speed_frame, command_frame)):
            raise ValueError("explicit recovery identity and input/output frames required")
        self.settings = profile.backup
        self.gap = GapPlanner(profile, tuning)
        self.latch = LatchAnchor(producer, clock, profile)
        self.telemetry = Telemetry(64) if telemetry is None else telemetry
        self.speed = None
        self.speed_stamp = None
        self.scan_stamp = None
        self.last_scan_valid = False
        self.last_scan = None
        self.mounted = False  # True once the LiDAR position is known from TF
        self.sequence = 0
        self.latest = None
        self.launch = None
        self.last_launch = None

    def read_launch(self, data, now):
        try:
            grant, active = LaunchGrant.parse(data, now, self.profile)
        except (AttributeError, TypeError, ValueError, KeyError):
            return
        if active and (self.last_launch is None or grant.issued_ns > self.last_launch.issued_ns):
            self.launch = self.last_launch = grant
        elif not active and self.launch == grant:
            self.launch = None

    def set_mount(self, transform):
        """LiDAR pose from TF (base_link -> laser). base_link is the centre of gravity (Fatma's convention), the gap
        geometry counts from the rear axle, so lr is added: TF and the vehicle profile must use the same lr."""
        t, q = transform.translation, transform.rotation
        up = 1 - 2 * (q.x * q.x + q.y * q.y)
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if not all(math.isfinite(v) for v in (t.x, t.y, yaw)) or up < 0.98:  # tilted > 11 deg or upside down
            raise ValueError("LiDAR mount is not level: check the base_link -> laser transform")
        self.gap.set_mount(t.x + self.profile.physical["lr"], t.y, yaw)
        self.mounted = True

    def expires(self, stamp, key):
        return stamp + round(self.settings[key] * NS)

    def read_speed(self, msg, now):
        try:
            stamp = stamp_ns(msg.header)
            if self.speed_stamp is not None and stamp <= self.speed_stamp:
                return None  # delayed or duplicate input never renews speed validity
            speed = float(msg.drive.speed)
            if not (
                msg.header.frame_id == self.speed_frame
                and math.isfinite(speed)
                and 0 <= speed <= self.profile.physical["maximum_speed"]
                and stamp > 0
                and window(stamp, now, self.expires(stamp, "max_speed_age_s"))
            ):
                raise ValueError("unusable independent speed")
        except (AttributeError, TypeError, ValueError, OverflowError):
            self.speed = None
            return False
        self.speed = SpeedSample(stamp, speed)
        self.speed_stamp = stamp
        return True

    def readiness(self, now):
        lidar = self.last_scan_valid and window(
            self.scan_stamp,
            now,
            self.expires(self.scan_stamp, "max_scan_age_s"),
        )
        speed = self.speed is not None and window(
            self.speed.timestamp_ns,
            now,
            self.expires(self.speed.timestamp_ns, "max_speed_age_s"),
        )
        return lidar, speed, self.latch.current(now)

    def scan(self, msg, now):
        try:
            stamp = stamp_ns(msg.header)
            if self.scan_stamp is not None and stamp <= self.scan_stamp:
                return None
            if not (
                stamp > 0
                and msg.header.frame_id == self.scan_frame
                and len(msg.ranges) >= 2
                and math.isfinite(msg.angle_min)
                and math.isfinite(msg.angle_increment)
                and msg.angle_increment > 0
                and math.isfinite(msg.time_increment)
                and msg.time_increment >= 0
                and stamp + round((len(msg.ranges) - 1) * msg.time_increment * NS) <= now
                and window(stamp, now, self.expires(stamp, "max_scan_age_s"))
            ):
                raise ValueError("unusable lidar")
        except (AttributeError, TypeError, ValueError, OverflowError):
            self.last_scan_valid = False
            return self.stop(now, "LIDAR_INVALID")
        self.scan_stamp, self.last_scan_valid, self.last_scan = stamp, True, msg
        return self.propose(now)

    def propose(self, now):
        """Plan on the newest scan with the newest speed and steering. Called on every scan and by the 50 Hz
        timer: the LiDAR gives ~7 scans per second (143 ms), longer than one proposal may live (100 ms)."""
        msg, stamp = self.last_scan, self.scan_stamp
        lidar_ok, speed_ok, anchor = self.readiness(now)
        if not lidar_ok:
            return self.watchdog(now)
        if not self.mounted:
            return self.stop(now, "LIDAR_TF_UNAVAILABLE")
        if not speed_ok:
            return self.stop(now, "SPEED_UNAVAILABLE")
        if anchor is None:
            return self.stop(now, "NATIVE_STEERING_UNAVAILABLE")
        limits = steering_window(anchor, now, self.profile)
        gap, reason = self.gap.plan(msg, lambda target: wire_steering(target, limits))
        if gap is None:
            return self.stop(now, reason)
        launch = self.launch
        if launch is not None and now >= launch.expires_ns:
            self.launch = launch = None
        reference = gap.speed if launch is None else min(
            gap.speed, self.profile.startup["reference_speed_mps"],
        )
        error, requested, accel = forward_feedback(reference, self.speed.vx_mps, self.settings)
        until = min(
            self.expires(stamp, "max_scan_age_s"),
            self.expires(self.speed.timestamp_ns, "max_speed_age_s"),
            self.expires(now, "max_proposal_hold_s"),
            anchor.valid_until_ns,
        )
        if launch is not None:
            until = min(until, launch.expires_ns)
        result = self._status(
            now,
            until,
            "CREEPING" if gap.squeeze else "DRIVING",
            "GAP_VALID",
            (gap.steering, accel),
            anchor,
            (
                Quantity("speed_reference", reference, "m/s", "nominal"),
                Quantity("speed_error", error, "m/s", "computed"),
                Quantity("longitudinal_requested", requested, "m/s^2", "computed"),
                Quantity("longitudinal_saturated", accel, "m/s^2", "proposed"),
                Quantity("steering_request", gap.target, "rad", "computed"),
                Quantity("steering_limited", gap.steering, "rad", "proposed"),
                Quantity(
                    "steering_rate_limited",
                    not limits[0] <= gap.target <= limits[1],
                    "bool",
                    "computed",
                ),
            ),
            reference=reference,
        )
        return result

    def stop(self, now, reason):
        return self._status(now, now, "STOPPED", reason, None, self.latch.current(now), ())

    def watchdog(self, now):
        lidar, speed, anchor = self.readiness(now)
        if not lidar:
            reason = "LIDAR_UNAVAILABLE"
        elif not speed:
            reason = "SPEED_UNAVAILABLE"
        elif anchor is None:
            reason = "NATIVE_STEERING_UNAVAILABLE"
        elif self.latest is not None and self.latest.pair is not None:
            if now < self.latest.status.valid_until_ns:
                return None
            reason = "PROPOSAL_EXPIRED"
        else:
            return None
        if (
            self.latest is None
            or self.latest.status.reason != reason
            or self.latest.pair is not None
        ):
            return self.stop(now, reason)
        return None

    def _status(self, now, until, state, reason, pair, anchor, quantities, *, reference=None):
        self.sequence += 1
        lidar, speed, _ = self.readiness(now)
        status = BackupStatus(
            self.profile.id,
            self.profile.sha256,
            "follow_gap_backup",
            self.session,
            self.sequence,
            now,
            until,
            state,
            reason,
            self.scan_stamp,
            self.speed.timestamp_ns if self.speed else None,
            lidar,
            speed,
            now if pair is not None else None,
            self.frame,
            anchor.stamp_ns if anchor is not None else None,
            self.launch.launch_id if self.launch is not None else None,
            self.speed.vx_mps if speed else None,
            reference,
        )
        self.telemetry.offer(
            Observation(
                "backup_health",
                status.controller,
                self.session,
                self.clock,
                now,
                "ns",
                None,
                quantities
                + (
                    Quantity(
                        "speed", self.speed.vx_mps if speed else None, "m/s", "measured_wheel_speed"
                    ),
                    Quantity("speed_stamp", status.speed_stamp_ns, "ns", "reported"),
                    Quantity("lidar_valid", lidar, "bool", "reported"),
                    Quantity("speed_valid", speed, "bool", "reported"),
                    Quantity("state", state, "enum", "reported"),
                    Quantity("reason", reason, "code", "reported"),
                    Quantity(
                        "vehicle_profile_sha256", self.profile.sha256, "identity", "configuration"
                    ),
                ),
            )
        )
        self.latest = Decision(status, pair)
        return self.latest
