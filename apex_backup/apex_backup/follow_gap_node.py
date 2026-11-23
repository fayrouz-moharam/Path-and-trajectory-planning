"""Follow the Gap backup driver (APEX). Reads one LiDAR topic, writes one drive topic.
 
Every scan, 9 steps:
  1 clean the ranges, keep the front view      2 disparity extender (grow obstacle edges)
  3 safety bubble around the closest point     4 largest gap
  5 "does the car fit" check on every beam     6 best point, with side memory
  7 steering (pure pursuit, rate limited)      8 stop check along the arc the car will drive
  9 speed (slower in turns, braking limit)
Plus a watchdog: no scan for scan_timeout seconds -> speed 0.
Plus stuck recovery: stopped for stuck_time seconds -> back up slowly a short distance, then try again
(at most reverse_tries times in a row, then it stays stopped).
 
Piece 8 upgrades:
  A platform:=car  -> reads /scan_a1, drives /apex/backup/drive (sim: /scan, /drive)
  B speed from the curve: v = sqrt(lateral_accel / curvature), up to speed_max on straights
  C turn_bias:=left/right -> when gaps tie, take the side the track turns to
  D status topic /apex/backup/status: DRIVING, CREEPING, STOPPED: <reason>, REVERSING
Piece 9: fit check over every open beam, full-scan stop check with 6 cm side margin.
Piece 10: TAKES OVER FROM FATMA'S STATE. Reads only the `mode` of /state_estimate (INIT / OK / DEGRADED / LOST):
  mode in activate_modes (default LOST), or no state message for state_timeout s -> ACTIVE (drives)
  otherwise -> STANDBY: no drive command at all, the main system (planner + MPC) keeps the car.
  Back to STANDBY only after the state has been good for ok_hold s (no flicker).
"""
import math                                # degrees/radians helpers
import numpy as np                         # maths on whole lists at once
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan                    # input: the LiDAR
from ackermann_msgs.msg import AckermannDriveStamped     # output: steering + speed
from std_msgs.msg import String                          # output: status text
try:
    from apex_msgs.msg import StateEstimate              # input: Fatma's state, only its `mode` is used
except ImportError:                                      # apex_msgs not built: no state -> always active
    StateEstimate = None
 
 
class FollowGapNode(Node):
 
    def __init__(self):
        super().__init__('follow_gap_node')
 
        # Every number is a ROS parameter, so you can change it without editing code:
        #   ros2 run apex_backup follow_gap_node --ros-args -p platform:=car -p speed_max:=1.5
        self.declare_parameter('platform', 'sim')            # 'sim' or 'car': picks the topics below
        self.declare_parameter('scan_topic', '')             # empty = sim /scan, car /scan_a1 (Fatma's LiDAR)
        self.declare_parameter('drive_topic', '')            # empty = sim /drive, car /apex/backup/drive
        self.declare_parameter('status_topic', '/apex/backup/status')
        self.declare_parameter('state_topic', '/state_estimate')
        self.declare_parameter('activate_modes', 'LOST')     # e.g. 'DEGRADED,LOST' to take over earlier
        self.declare_parameter('state_timeout', 0.5)         # s without a state message -> take over
        self.declare_parameter('ok_hold', 1.0)               # s of good state before handing the car back
        self.declare_parameter('turn_bias', 'none')          # 'none', 'left' or 'right'
        self.declare_parameter('lateral_accel', 2.0)         # m/s^2, sideways grip used for the curve speed
        self.declare_parameter('fov_deg', 70.0)              # look within +-this of the nose
        self.declare_parameter('max_range', 3.0)             # m, "far enough" (3 m turns corners better than 5 m)
        self.declare_parameter('car_width', 0.30)            # m
        self.declare_parameter('margin', 0.10)               # m, extra space on each side
        self.declare_parameter('disparity', 0.30)            # m, jump between neighbour beams = obstacle edge
        self.declare_parameter('stop_distance', 0.35)        # m, obstacle closer than this along the car's path -> stop
        self.declare_parameter('fit_margin', 0.05)           # m, extra space each side for the fit check
        self.declare_parameter('creep_speed', 0.3)           # m/s when the gap is tight
        self.declare_parameter('fit_length', 1.0)            # m, how far ahead the "car fits" strip is checked
        self.declare_parameter('lookahead', 2.0)             # m, the point is never treated as farther than this
        self.declare_parameter('lidar_x', 0.275)             # m, LiDAR position ahead of the rear axle
        self.declare_parameter('aim_mode', 'farthest')       # 'farthest' or 'centre'
        self.declare_parameter('wheelbase', 0.33)            # m, front axle to rear axle
        self.declare_parameter('max_steer', 0.40)            # rad, the car's steering limit
        self.declare_parameter('steer_rate', 3.0)            # rad/s, how fast the steering may change
        self.declare_parameter('speed_max', 2.0)             # m/s on a straight
        self.declare_parameter('brake', 2.0)                 # m/s^2, used for the braking speed limit
        self.declare_parameter('scan_timeout', 0.5)          # s, no scan for this long -> stop
        self.declare_parameter('stuck_time', 1.0)            # s stopped by an obstacle before backing up
        self.declare_parameter('reverse_speed', 0.3)         # m/s when backing up
        self.declare_parameter('reverse_distance', 0.4)      # m backed up per try
        self.declare_parameter('reverse_tries', 2)           # tries in a row, then stay stopped
        p = lambda name: self.get_parameter(name).value
        car = p('platform') == 'car'
        scan_topic = p('scan_topic') or ('/scan_a1' if car else '/scan')
        drive_topic = p('drive_topic') or ('/apex/backup/drive' if car else '/drive')
        self.turn_bias = p('turn_bias')
        self.lateral_accel = p('lateral_accel')
        self.fov = math.radians(p('fov_deg'))
        self.max_range = p('max_range')
        self.half_car = p('car_width') / 2.0
        self.bubble = self.half_car + p('margin')            # 0.25 m: how much every obstacle is grown
        self.disparity = p('disparity')
        self.stop_distance = p('stop_distance')
        self.fit_length = p('fit_length')
        self.fit_margin = p('fit_margin')
        self.creep_speed = p('creep_speed')
        self.wheelbase = p('wheelbase')
        self.aim_mode = p('aim_mode')
        self.lidar_x = p('lidar_x')
        self.lookahead = p('lookahead')
        self.max_steer = p('max_steer')
        self.steer_rate = p('steer_rate')
        self.speed_max = p('speed_max')
        self.brake = p('brake')
        self.scan_timeout = p('scan_timeout')
        self.stuck_time = p('stuck_time')
        self.reverse_speed = p('reverse_speed')
        self.reverse_distance = p('reverse_distance')
        self.reverse_tries = p('reverse_tries')
 
        self.create_subscription(LaserScan, scan_topic, self.on_scan, 10)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, drive_topic, 10)
        self.status_pub = self.create_publisher(String, p('status_topic'), 10)
        self.status = ''             # last status sent
        # TAKE-OVER LOGIC from Fatma's state
        self.activate_modes = [m.strip().upper() for m in p('activate_modes').split(',') if m.strip()]
        self.state_timeout = p('state_timeout')
        self.ok_hold = p('ok_hold')
        self.mode_name = 'NO STATE'  # last mode received, as a word
        self.last_state_time = self.get_clock().now().nanoseconds * 1e-9   # start: give the state state_timeout s to arrive
        self.good_since = None       # when the state became good (for ok_hold)
        self.active = False          # True = the backup drives. Starts on standby
        if StateEstimate is not None:
            # number -> word, read from the message's own constants (e.g. MODE_LOST = 3 -> 'LOST')
            names = set(dir(StateEstimate)) | set(dir(type(StateEstimate)))   # ROS keeps constants on the metaclass
            self.mode_words = {getattr(StateEstimate, n): n.replace('MODE_', '') for n in names
                               if n.isupper() and not n.startswith('_') and isinstance(getattr(StateEstimate, n, None), int)}
            self.create_subscription(StateEstimate, p('state_topic'), self.on_state, 10)
        else:
            self.get_logger().warn('apex_msgs not found: no state to read, the backup is always active')
        self.create_timer(0.1, self.watchdog)                # checks 10 times a second that scans arrive
 
        self.previous_aim = 0.0      # side memory: where we aimed last scan
        self.steering = 0.0          # the steering we sent last time
        self.last_scan_time = None   # for the watchdog and the steering rate limit
        self.stuck_since = None      # when the car was first stopped by an obstacle
        self.reverse_until = None    # while backing up: the time to stop backing up
        self.reverse_steer = 0.0     # steering used while backing up
        self.tries = 0               # back-up tries in a row
        self.driving_since = None    # when the car last started driving forward normally
        self.get_logger().info(f"[{p('platform')}] listening to {scan_topic}, driving on {drive_topic}, "
                               f"status on {p('status_topic')}, turn bias {self.turn_bias}, "
                               f"takes over when {p('state_topic')} mode is {self.activate_modes} or silent {self.state_timeout} s")
 
    # ------------------------------------------------------------------ every scan
    def on_state(self, msg):
        """Fatma's state arrived: remember its mode as a word and when it came."""
        m = msg.mode
        self.mode_name = m.upper() if isinstance(m, str) else self.mode_words.get(m, str(m))
        self.last_state_time = self.get_clock().now().nanoseconds * 1e-9
 
    def update_active(self, now):
        """Decide: does the backup drive (ACTIVE) or stay silent (STANDBY)?"""
        silent = now - self.last_state_time > self.state_timeout
        bad = silent or any(self.mode_name == m or self.mode_name.endswith('_' + m) for m in self.activate_modes)
        if bad:
            self.good_since = None
            if not self.active:
                self.get_logger().warn(f'BACKUP ACTIVE: state is {"silent" if silent else self.mode_name}')
            self.active = True
        else:
            if self.good_since is None:
                self.good_since = now
            if self.active and now - self.good_since >= self.ok_hold:
                self.get_logger().warn(f'backup on standby: state is {self.mode_name}')
                self.drive(0.0, 0.0)            # last command on our topic: stop (the sim keeps the last command)
                self.active = False
 
    def on_scan(self, scan):
        now = self.get_clock().now().nanoseconds * 1e-9
        dt = 0.1 if self.last_scan_time is None else min(max(now - self.last_scan_time, 0.0), 0.5)
        self.last_scan_time = now
 
        # 0. ACTIVE or STANDBY? Standby: send nothing, and start fresh (no old stuck timers) when taking over
        self.update_active(now)
        if not self.active:
            self.steering = 0.0
            self.previous_aim = 0.0
            self.stuck_since = self.reverse_until = self.driving_since = None
            self.tries = 0
            self.set_status(f'STANDBY (state {self.mode_name})')
            return
 
        # 1. angle of every beam, clean the values, keep the front view
        ranges = np.array(scan.ranges)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        ranges[np.isinf(ranges)] = self.max_range      # inf = hit nothing = far away
        ranges[np.isnan(ranges)] = 0.0                 # nan = unknown = blocked (safer)
        ranges = np.clip(ranges, 0.0, self.max_range)
        all_angles, all_ranges = angles, ranges          # the whole scan, used for the rear check
        front = np.abs(angles) <= self.fov
        angles, ranges = angles[front], ranges[front]
 
        # STUCK RECOVERY, part 2: while backing up, keep backing up (if nothing is close behind)
        if self.reverse_until is not None:
            if now < self.reverse_until and self.rear_clear(all_angles, all_ranges):
                self.steering = self.reverse_steer
                self.drive(self.reverse_steer, -self.reverse_speed)
                self.set_status('REVERSING')
                return
            self.reverse_until = None                    # done backing up: plan again from here
            self.stuck_since = None
 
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
            return self.stop('no gap')
 
        # 5. DOES THE CAR FIT? A beam is a candidate only if the car fits along it: no raw scan point inside the strip
        # the car sweeps toward it (half the car + 5 cm each side, over the next fit_length metres).
        candidates = [k for k in np.nonzero(free > 0)[0]
                      if not self.in_strip(all_angles, all_ranges, angles[k], self.half_car + self.fit_margin, self.fit_length).any()]
        squeeze = not candidates                # no beam where the car clearly fits:
        if squeeze:                             # do not give up, creep through the gap slowly instead
            candidates = list(range(a, b))      # (the stop check still stops it before any hit)
            self.get_logger().warn('tight gap: creeping', throttle_duration_sec=0.5)
        cand = np.array(candidates)
        # 6. BEST POINT: the farthest candidates; if several runs of them tie, take the run nearest to last scan's aim
        # (SIDE MEMORY: the car does not switch sides every scan)
        if self.aim_mode == 'centre':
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
        if split and self.turn_bias == 'left':
            aim = max(centres)                  # left = positive angle
        elif split and self.turn_bias == 'right':
            aim = min(centres)
        else:
            aim = min(centres, key=lambda c: abs(c - self.previous_aim))
        self.previous_aim = aim
 
        # 7. STEERING. Not "steering = aim angle" (that over-steers and makes the car wobble):
        # steer the circle arc that passes through the chosen point (pure pursuit):
        #     steering = atan(2 * wheelbase * sin(aim) / distance to the point)
        # then limit it to the car's maximum and to steer_rate rad/s.
        distance = float(np.clip(free[cand].max(), 1.0, self.lookahead))
        target = math.atan(2.0 * self.wheelbase * math.sin(aim) / distance)
        target = float(np.clip(target, -self.max_steer, self.max_steer))
        step = self.steer_rate * dt
        self.steering += float(np.clip(target - self.steering, -step, step))
 
        # 8. STOP CHECK along the ARC the car will really drive with this steering
        # (not a straight line: the car turns while it moves). free_ahead = how far the car can
        # drive along that arc before a scan point is within half the car + 6 cm of its path.
        free_ahead = self.free_along_arc(all_angles, all_ranges, self.steering, self.half_car + 0.06)
        if free_ahead < self.stop_distance:
            self.steering = target              # keep turning the wheels toward the gap while stopped
            # STUCK RECOVERY, part 1: stopped for stuck_time seconds -> back up a little.
            # Steering the other way while reversing swings the nose toward the gap.
            self.driving_since = None
            if self.stuck_since is None:
                self.stuck_since = now
            elif now - self.stuck_since > self.stuck_time and self.tries < self.reverse_tries \
                    and self.rear_clear(all_angles, all_ranges):
                self.tries += 1
                self.reverse_steer = -math.copysign(self.max_steer, target) if abs(target) > 0.02 else 0.0
                self.reverse_until = now + self.reverse_distance / self.reverse_speed
                self.get_logger().warn(f'stuck: backing up {self.reverse_distance} m (try {self.tries})')
                self.set_status('REVERSING')
                return
            return self.stop('obstacle too close ahead')
        self.stuck_since = None
        if self.driving_since is None:
            self.driving_since = now
        elif now - self.driving_since > 3.0:
            self.tries = 0                      # drove normally for 3 s: the back-up tries start again
 
        # 9. SPEED. Two limits, the smaller one wins:
        #  a) the curve: sideways force = v^2 * curvature must stay under lateral_accel,
        #     curvature = tan(steering) / wheelbase  ->  v = sqrt(lateral_accel / curvature)
        #     (we use the bigger of the steering now and the steering we are heading to, so it slows before the turn)
        #  b) braking: never faster than what can stop before the obstacle ahead, v^2 = 2 * brake * (free - stop)
        curvature = math.tan(max(abs(self.steering), abs(target))) / self.wheelbase
        speed = min(self.speed_max, math.sqrt(self.lateral_accel / max(curvature, 1e-3)))
        if squeeze:
            speed = min(speed, self.creep_speed)
        speed = min(speed, math.sqrt(max(0.0, 2.0 * self.brake * (free_ahead - self.stop_distance))))
        self.drive(self.steering, speed)
        self.set_status('CREEPING' if squeeze else 'DRIVING')
 
        self.get_logger().info(
            f'gap {math.degrees(angles[a]):.0f}..{math.degrees(angles[b - 1]):.0f} deg, aim {math.degrees(aim):.0f} deg, '
            f'steer {math.degrees(self.steering):.0f} deg, {speed:.1f} m/s, free ahead {free_ahead:.1f} m',
            throttle_duration_sec=0.5)
 
    # ------------------------------------------------------------------ helpers
    def in_strip(self, angles, ranges, direction, half_width, length):
        """True for every scan point inside the strip: 0 < along < length, |across| < half_width,
        where along/across are measured along the line from the car toward `direction`."""
        along = ranges * np.cos(angles - direction)
        across = ranges * np.sin(angles - direction)
        return (ranges > 0) & (along > 0) & (along < length) & (np.abs(across) < half_width)
 
    def free_along_arc(self, angles, ranges, steering, half_width):
        """Distance the car can drive along the circle arc of this steering angle (measured from the
        LiDAR) before some scan point is closer than half_width to the path. Straight line if steering ~ 0."""
        x = ranges * np.cos(angles) + self.lidar_x        # scan points in the car frame (rear axle = 0, 0)
        y = ranges * np.sin(angles)
        ok = ranges > 0
        if abs(steering) < 1e-3:                          # straight: the strip in front of the car
            near = ok & (x > self.lidar_x) & (np.abs(y) < half_width)
            s = x - self.lidar_x
        else:
            R = self.wheelbase / math.tan(steering)       # turning radius (+ = centre on the left)
            d = np.hypot(x, y - R)                        # distance from the turning centre
            phi = np.arctan2(x, (R - y) * np.sign(R))     # how far around the circle the point is
            s = np.abs(R) * phi - self.lidar_x            # arc length, counted from the LiDAR
            near = ok & (np.abs(d - abs(R)) < half_width) & (phi > 0) & (s > 0)
        return float(s[near].min()) if near.any() else self.max_range
 
    def rear_clear(self, angles, ranges):
        """True if no scan point is in the car-wide strip behind the LiDAR, within 0.5 m of the rear.
        (The LiDAR sees +-135 deg, so straight behind is partly blind: that is why we only back up a
        little, slowly, along the path we just came from.)"""
        x = ranges * np.cos(angles)
        y = ranges * np.sin(angles)
        behind = (ranges > 0) & (x < -0.1) & (x > -(self.lidar_x + 0.35 + 0.5)) & (np.abs(y) < self.half_car + 0.05)
        return not behind.any()
 
    def extend_disparities(self, angles, ranges):
        out = ranges.copy()
        step = float(np.median(np.diff(angles)))           # angle between two beams
        for k in np.nonzero(np.abs(np.diff(ranges)) > self.disparity)[0]:   # edge between beam k and k+1
            near = min(ranges[k], ranges[k + 1])
            if near <= 0:
                continue
            n = int(math.ceil(math.atan(self.bubble / near) / step))        # beams that cover 'bubble' metres
            if ranges[k] < ranges[k + 1]:                                   # near side on the right: extend left
                sl = slice(k + 1, min(len(out), k + 1 + n))
            else:                                                           # near side on the left: extend right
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
 
    def set_status(self, text):
        """Publish the status only when it changes (DRIVING, CREEPING, REVERSING, STOPPED: reason)."""
        if text != self.status:
            self.status = text
            msg = String()
            msg.data = text
            self.status_pub.publish(msg)
 
    def stop(self, reason):
        self.drive(self.steering, 0.0)
        self.set_status('STOPPED: ' + reason.split(' for')[0])
        self.get_logger().warn(f'STOP: {reason}', throttle_duration_sec=0.5)
 
    def watchdog(self):
        """Watchdog: if the LiDAR goes quiet, stop the car. Also repeats the status once a second."""
        self.ticks = getattr(self, 'ticks', 0) + 1
        if self.ticks % 10 == 0:
            msg = String()
            msg.data = self.status if self.status else 'WAITING FOR SCAN'
            self.status_pub.publish(msg)
        if self.last_scan_time is None:
            return
        age = self.get_clock().now().nanoseconds * 1e-9 - self.last_scan_time
        if age > self.scan_timeout and self.active:
            self.stop(f'no scan for {age:.1f} s')
 
    def drive(self, steering, speed):
        if not self.active:                 # standby: never send a command
            return
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.steering_angle = float(steering)
        msg.drive.speed = float(speed)
        self.drive_pub.publish(msg)
 
 
def main():
    rclpy.init()
    node = FollowGapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.drive(0.0, 0.0)               # leave the car stopped
        node.destroy_node()
        rclpy.try_shutdown()
 
 
if __name__ == '__main__':
    main()
 
