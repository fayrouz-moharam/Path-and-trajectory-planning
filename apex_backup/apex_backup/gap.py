"""Fayrouz's forward follow-the-gap geometry and speed reference."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Gap:
    target: float
    steering: float
    speed: float
    squeeze: bool


class GapPlanner:
    # Preserve upstream gap tuning. Vehicle geometry and limits are supplied by the shared profile.
    defaults = {
        "turn_bias": "none",
        "fov_deg": 70.0,
        "max_range": 3.0,
        "margin": 0.10,
        "disparity": 0.30,
        "stop_distance": 0.35,
        "fit_margin": 0.05,
        "creep_speed": 0.3,
        "fit_length": 1.0,
        "lookahead": 2.0,
        "aim_mode": "farthest",
    }

    def __init__(self, profile, settings=None):
        tune = {**self.defaults, **(settings or {})}
        if (
            set(tune) != set(self.defaults)
            or tune["turn_bias"] not in ("none", "left", "right")
            or tune["aim_mode"] not in ("farthest", "centre")
            or any(not math.isfinite(v) or v <= 0 for v in tune.values() if not isinstance(v, str))
            or not 0 < tune["fov_deg"] < 180
            or tune["lookahead"] < 1.0
            or tune["creep_speed"] > profile.backup["max_reference_speed_mps"]
        ):
            raise ValueError("invalid gap tuning")
        for key, value in tune.items():
            setattr(self, key, value)
        self.fov = math.radians(self.fov_deg)
        fixture = profile.backup["fixture_geometry"]
        width = profile.physical["vehicle_width"]
        lidar_x = profile.sensor_geometry["lidar_x_from_rear_axle_m"]
        self.half_car = (fixture["width_m"] if width is None else width) / 2
        self.lidar_x = fixture["lidar_x_from_rear_axle_m"] if lidar_x is None else lidar_x
        self.bubble = self.half_car + self.margin
        self.wheelbase = profile.physical["wheelbase"]
        self.max_steer = profile.steering_limit
        self.speed_max = profile.backup["max_reference_speed_mps"]
        self.lateral_accel = profile.backup["curvature_accel_mps2"]
        self.brake = profile.backup["max_brake_mps2"]
        self.lidar_y = self.lidar_yaw = 0.0
        self.previous_aim = 0.0

    def set_mount(self, x_from_rear_axle, y, yaw):
        """Where the LiDAR really sits on the car: metres ahead of the rear axle, metres left, radians left."""
        self.lidar_x, self.lidar_y, self.lidar_yaw = x_from_rear_axle, y, yaw

    def plan(self, scan, limit_steering):
        # 1. angle of every beam, clean the values, keep the front view
        ranges = np.array(scan.ranges)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        ranges[np.isposinf(ranges)] = self.max_range  # inf = hit nothing = far away
        ranges[np.isnan(ranges)] = 0.0  # nan = unknown = blocked (safer)
        ranges = np.clip(ranges, 0.0, self.max_range)
        # The LiDAR can be turned on its mount: from here on, angle 0 = straight ahead of the CAR, not of the LiDAR.
        if self.lidar_yaw:
            angles = angles + self.lidar_yaw
            angles = np.where(angles > math.pi, angles - 2 * math.pi, angles)
            angles = np.where(angles < -math.pi, angles + 2 * math.pi, angles)
            order = np.argsort(angles, kind="stable")  # beams that crossed "straight behind" change ends
            angles, ranges = angles[order], ranges[order]
        all_angles, all_ranges = angles, ranges  # whole scan for fit and forward arc checks
        front = np.abs(angles) <= self.fov
        angles, ranges = angles[front], ranges[front]

        if len(angles) < 2:
            return None, "SCAN_FRONT_UNAVAILABLE"

        # 2. DISPARITY EXTENDER. At every obstacle edge, grow the near side over the far side
        # by half the car + margin, so the gap we pick is one the car can really drive through.
        extended = self.extend_disparities(angles, ranges)

        # 3. SAFETY BUBBLE around the closest point
        free = extended.copy()
        i = int(np.argmin(free))
        if free[i] > 0:
            alpha = math.atan(self.bubble / free[i])
            free[np.abs(angles - angles[i]) <= alpha] = 0.0

        # 4. LARGEST GAP
        a, b = self.longest_run(free > 0)
        if b == a:
            return None, "NO_GAP"

        # 5. DOES THE CAR FIT? A beam is a candidate only if the car fits along it: no raw scan point inside the strip
        # the car sweeps toward it (half the car + 5 cm each side, over the next fit_length metres).
        candidates = [
            k
            for k in np.nonzero(free > 0)[0]
            if not self.in_strip(
                all_angles, all_ranges, angles[k], self.half_car + self.fit_margin, self.fit_length
            ).any()
        ]
        squeeze = not candidates  # no beam where the car clearly fits:
        if squeeze:  # do not give up, creep through the gap slowly instead
            candidates = list(range(a, b))  # (the stop check still stops it before any hit)
        cand = np.array(candidates)
        # 6. BEST POINT: the farthest candidates; if several runs of them tie, take the run nearest to last scan's aim
        # (SIDE MEMORY: the car does not switch sides every scan)
        if self.aim_mode == "centre":
            # centre of the widest run of beams where the car fits (ties: nearest to last aim)
            ok_mask = np.zeros(len(free), bool)
            ok_mask[cand] = True
            runs = self.runs(ok_mask)
            widest = max(e - s for s, e in runs)
            centres = [0.5 * (angles[s] + angles[e - 1]) for s, e in runs if e - s >= 0.8 * widest]
        else:
            tied_mask = np.zeros(len(free), bool)
            tied_mask[cand[free[cand] >= free[cand].max() - 0.05]] = True
            centres = [0.5 * (angles[s] + angles[e - 1]) for s, e in self.runs(tied_mask)]
        # TURN BIAS: on a loop track you always turn the same way, so when gaps tie, take that side
        # (only when the tied gaps are really on different sides, more than 30 deg apart, so it does not wobble)
        split = max(centres) - min(centres) > math.radians(30)
        if split and self.turn_bias == "left":
            aim = max(centres)  # left = positive angle
        elif split and self.turn_bias == "right":
            aim = min(centres)
        else:
            aim = min(centres, key=lambda c: abs(c - self.previous_aim))
        self.previous_aim = aim

        # 7. STEERING. Not "steering = aim angle" (that over-steers and makes the car wobble):
        # steer the circle arc that passes through the chosen point (pure pursuit):
        #     steering = atan(2 * wheelbase * sin(aim) / distance to the point)
        # then apply the shared envelope around confirmed native steering.
        distance = float(np.clip(free[cand].max(), 1.0, self.lookahead))
        target = math.atan(2.0 * self.wheelbase * math.sin(aim) / distance)
        target = float(np.clip(target, -self.max_steer, self.max_steer))
        steering = limit_steering(target)
        if steering is None:
            return None, "STEERING_WIRE_RANGE"

        # Evaluate the original forward arc check at the steering that would be proposed.
        free_ahead = self.free_along_arc(all_angles, all_ranges, steering, self.half_car + 0.06)
        if free_ahead < self.stop_distance:
            return None, "OBSTACLE_TOO_CLOSE"

        # 9. SPEED. Two limits, the smaller one wins:
        #  a) the curve: sideways force = v^2 * curvature must stay under lateral_accel,
        #     curvature = tan(steering) / wheelbase  ->  v = sqrt(lateral_accel / curvature)
        #     (we use the bigger of the steering now and the steering we are heading to, so it slows before the turn)
        #  b) braking: never faster than what can stop before the obstacle ahead, v^2 = 2 * brake * (free - stop)
        curvature = math.tan(max(abs(steering), abs(target))) / self.wheelbase
        speed = min(self.speed_max, math.sqrt(self.lateral_accel / max(curvature, 1e-3)))
        if squeeze:
            speed = min(speed, self.creep_speed)
        speed = min(
            speed, math.sqrt(max(0.0, 2.0 * self.brake * (free_ahead - self.stop_distance)))
        )
        return Gap(target, steering, speed, squeeze), None

    def in_strip(self, angles, ranges, direction, half_width, length):
        """True for every scan point inside the strip: 0 < along < length, |across| < half_width,
        where along/across are measured along the line from the car toward `direction`."""
        along = ranges * np.cos(angles - direction) + self.lidar_y * math.sin(direction)
        across = ranges * np.sin(angles - direction) + self.lidar_y * math.cos(direction)  # from the car's centre
        return (ranges > 0) & (along > 0) & (along < length) & (np.abs(across) < half_width)

    def free_along_arc(self, angles, ranges, steering, half_width):
        """Distance the car can drive along the circle arc of this steering angle (measured from the
        LiDAR) before some scan point is closer than half_width to the path. Straight line if steering ~ 0."""
        x = (
            ranges * np.cos(angles) + self.lidar_x
        )  # scan points in the car frame (rear axle = 0, 0)
        y = ranges * np.sin(angles) + self.lidar_y
        ok = ranges > 0
        if abs(steering) < 1e-3:  # straight: the strip in front of the car
            near = ok & (x > self.lidar_x) & (np.abs(y) < half_width)
            s = x - self.lidar_x
        else:
            R = self.wheelbase / math.tan(steering)  # turning radius (+ = centre on the left)
            d = np.hypot(x, y - R)  # distance from the turning centre
            phi = np.arctan2(x, (R - y) * np.sign(R))  # how far around the circle the point is
            s = np.abs(R) * phi - self.lidar_x  # arc length, counted from the LiDAR
            near = ok & (np.abs(d - abs(R)) < half_width) & (phi > 0) & (s > 0)
        return float(s[near].min()) if near.any() else self.max_range

    def extend_disparities(self, angles, ranges):
        out = ranges.copy()
        step = float(np.median(np.diff(angles)))  # angle between two beams
        for k in np.nonzero(np.abs(np.diff(ranges)) > self.disparity)[
            0
        ]:  # edge between beam k and k+1
            near = min(ranges[k], ranges[k + 1])
            if near <= 0:
                continue
            n = int(
                math.ceil(math.atan(self.bubble / near) / step)
            )  # beams that cover 'bubble' metres
            if ranges[k] < ranges[k + 1]:  # near side on the right: extend left
                sl = slice(k + 1, min(len(out), k + 1 + n))
            else:  # near side on the left: extend right
                sl = slice(max(0, k - n + 1), k + 1)
            out[sl] = np.minimum(out[sl], near)
        return out

    def runs(self, mask):
        """(start, end) of every run of True, end = one past the last True."""
        d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
        return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))

    def longest_run(self, mask):
        r = self.runs(mask)
        return max(r, key=lambda se: se[1] - se[0]) if r else (0, 0)
