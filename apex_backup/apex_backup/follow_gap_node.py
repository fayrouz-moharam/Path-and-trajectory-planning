"""ROS wrapper for supervised forward-only backup proposals."""

import math
from uuid import uuid4

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from apex.supervision.native import NS
from apex.supervision.vehicle_profile import load_vehicle_profile

from .gap import GapPlanner
from .recovery import SPEED_SOURCE, Recovery


class FollowGapNode(Node):
    def __init__(self):
        super().__init__("follow_gap_node")
        defaults = {
            "vehicle_profile": "",
            "vehicle_profile_sha256": "",
            "scan_topic": "/scan_a1",
            "scan_frame": "est/laser",
            "base_frame": "est/base_link",
            "speed_frame": "",
            "command_frame": "map",
            "native_latch_producer": "",
            "clock_id": "ros",
            **GapPlanner.defaults,
        }
        settings = {
            key: self.declare_parameter(key, default).value for key, default in defaults.items()
        }
        profile = load_vehicle_profile(
            settings["vehicle_profile"], settings["vehicle_profile_sha256"]
        )
        self.recovery = Recovery(
            profile,
            session=uuid4().hex,
            clock=settings["clock_id"],
            producer=settings["native_latch_producer"],
            scan_frame=settings["scan_frame"],
            speed_frame=settings["speed_frame"],
            command_frame=settings["command_frame"],
            tuning={key: settings[key] for key in GapPlanner.defaults},
        )
        self.drive = self.create_publisher(AckermannDriveStamped, "/apex/backup/drive", 10)
        self.status = self.create_publisher(String, "/apex/backup/status", 10)
        self.create_subscription(LaserScan, settings["scan_topic"], self.on_scan, qos_profile_sensor_data)
        self.create_subscription(AckermannDriveStamped, SPEED_SOURCE, self.on_speed, 10)
        self.create_subscription(String, "/embedded/native_latch", self.on_latch, 10)
        self.create_subscription(String, "/supervisor/startup", self.on_startup, 10)
        self.mount_frames = settings["base_frame"], settings["scan_frame"]
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(0.02, self.refresh)  # 50 Hz, like the Supervisor

    def now(self):
        return self.get_clock().now().nanoseconds

    def on_speed(self, msg):
        if self.recovery.read_speed(msg, self.now()) is False:
            self.publish(self.recovery.stop(self.now(), "SPEED_INVALID"))

    def on_latch(self, msg):
        now = self.now()
        if (
            not self.recovery.latch.receive(msg.data, now)
            and self.recovery.latch.current(now) is None
        ):
            self.publish(self.recovery.stop(now, "NATIVE_STEERING_UNAVAILABLE"))

    def on_startup(self, msg):
        self.recovery.read_launch(msg.data, self.now())

    def find_mount(self):
        """Read once where the LiDAR sits (static TF). Without it no command is sent."""
        try:
            pose = self.tf_buffer.lookup_transform(*self.mount_frames, Time()).transform
        except TransformException:
            return
        self.recovery.set_mount(pose)
        gap = self.recovery.gap
        self.get_logger().info(
            f"LiDAR from TF: {gap.lidar_x:.3f} m ahead of the rear axle, {gap.lidar_y:.3f} m left, "
            f"yaw {math.degrees(gap.lidar_yaw):.1f} deg"
        )

    def on_scan(self, msg):
        self.publish(self.recovery.scan(msg, self.now()))

    def refresh(self):
        if not self.recovery.mounted:
            self.find_mount()
        self.publish(self.recovery.propose(self.now()))

    def publish(self, decision):
        if decision is None:
            return
        if decision.pair is not None and self.now() >= decision.status.valid_until_ns:
            decision = self.recovery.stop(self.now(), "PROPOSAL_EXPIRED")
        self.status.publish(String(data=decision.status.encode()))
        if decision.pair is not None:
            msg = AckermannDriveStamped()
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(
                decision.status.command_stamp_ns, NS
            )
            msg.header.frame_id = decision.status.command_frame
            msg.drive.steering_angle, msg.drive.acceleration = decision.pair
            self.drive.publish(msg)


def main():
    rclpy.init()
    node = FollowGapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
