
#!/usr/bin/env python3

import time
import numpy as np
from scipy.optimize import least_squares

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from geometry_msgs.msg import PointStamped, TransformStamped
from visualization_msgs.msg import Marker
from k9_interfaces_pkg.msg import UwbRanges

from tf2_ros import (
    Buffer,
    TransformListener,
    TransformBroadcaster,
    TransformException,
)


FRAMES = (
    "uwb_nose_link",
    "uwb_tail_link",
    "uwb_side_link",
)


class UWBPositionNode(Node):

    def __init__(self):
        super().__init__("uwb_position_node")

        self.declare_parameter("tag_height_m", 0.85)
        self.declare_parameter("height_sigma_m", 0.25)
        self.declare_parameter("max_residual_m", 0.20)
        self.declare_parameter("tracking_timeout_s", 0.6)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer, self
        )
        self.tf_broadcaster = TransformBroadcaster(self)

        self.position_pub = self.create_publisher(
            PointStamped, "/k9/uwb/tag_position", 10
        )

        self.marker_pub = self.create_publisher(
            Marker, "/k9/uwb/tag_marker", 10
        )

        self.subscription = self.create_subscription(
            UwbRanges,
            "/k9/uwb/ranges",
            self.on_ranges,
            10,
        )

        self.previous_position = None
        self.previous_epoch = None
        self.last_received = None
        self.marker_visible = False
        self.last_tf_warning = 0.0

        self.create_timer(0.1, self.check_timeout)

        self.get_logger().info(
            "UWB position estimator started"
        )

    def get_anchor_positions(self):
        """Retrieve antenna positions relative to base_link."""

        positions = []

        for frame in FRAMES:
            transform = self.tf_buffer.lookup_transform(
                "base_link", frame, Time()
            )

            t = transform.transform.translation
            positions.append([t.x, t.y, t.z])

        return np.asarray(positions, dtype=float)

    def solve_position(self, anchors, ranges):
        """Estimate 3D position with a soft height constraint."""

        tag_height = self.get_parameter(
            "tag_height_m"
        ).value

        height_sigma = self.get_parameter(
            "height_sigma_m"
        ).value

        if height_sigma <= 0:
            raise ValueError("height_sigma_m must be positive")

        def residuals(position):
            errors = (
                np.linalg.norm(
                    anchors - position, axis=1
                ) - ranges
            )

            # Soft prior, not a fixed-height assumption.
            height_error = (
                position[2] - tag_height
            ) / height_sigma

            return np.append(errors / 0.05, height_error)

        # Try both sides of the robot and several heights
        # to reduce dependence on a single initial guess.
        starts = [
            np.array([x, y, z], dtype=float)
            for x in (-1.0, 0.5, 2.0)
            for y in (-1.5, 1.5)
            for z in (0.5, tag_height, 1.3)
        ]

        if self.previous_position is not None:
            starts.insert(0, self.previous_position.copy())

        solutions = []

        for start in starts:
            result = least_squares(
                residuals,
                start,
                max_nfev=80,
            )

            if result.success:
                position = result.x

                range_errors = (
                    np.linalg.norm(
                        anchors - position, axis=1
                    ) - ranges
                )

                rms = np.sqrt(np.mean(range_errors ** 2))

                # Regularised objective plus weak continuity.
                score = np.sum(result.fun ** 2)

                if self.previous_position is not None:
                    movement = np.linalg.norm(
                        position - self.previous_position
                    )
                    score += (movement / 0.5) ** 2

                solutions.append(
                    (score, rms, position)
                )

        if not solutions:
            return None, None

        _, rms, position = min(
            solutions, key=lambda s: s[0]
        )

        return position, rms

    def on_ranges(self, msg):
        now = time.monotonic()

        if self.previous_epoch != (
            msg.sync_epoch
        ):
            self.previous_position = None
            self.previous_epoch = msg.sync_epoch

        ranges = np.array(
            [msg.nose_m, msg.tail_m, msg.side_m],
            dtype=float,
        )

        if not np.all(np.isfinite(ranges)):
            return

        if np.any(ranges <= 0):
            return

        try:
            anchors = self.get_anchor_positions()

        except TransformException as exc:
            if now - self.last_tf_warning > 5.0:
                self.get_logger().warning(
                    f"Waiting for UWB anchor TF: {exc}"
                )
                self.last_tf_warning = now
            return

        position, rms = self.solve_position(
            anchors, ranges
        )

        if position is None:
            return

        max_residual = self.get_parameter(
            "max_residual_m"
        ).value

        if rms > max_residual:
            self.get_logger().warning(
                f"Rejected UWB solution: RMS={rms:.3f}m"
            )
            return

        self.previous_position = position

        self.last_received = now
        self.publish_position(
            position,
            msg.header.stamp,
        )

    def publish_position(self, position, stamp):
        x, y, z = map(float, position)

        point = PointStamped()
        point.header.stamp = stamp
        point.header.frame_id = "base_link"

        point.point.x = x
        point.point.y = y
        point.point.z = z

        self.position_pub.publish(point)

        marker = Marker()
        marker.header = point.header
        marker.ns = "uwb_tag"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD

        marker.pose.position = point.point
        marker.pose.orientation.w = 1.0

        marker.scale.x = 0.12
        marker.scale.y = 0.12
        marker.scale.z = 0.12

        marker.color.r = 1.0
        marker.color.g = 0.75
        marker.color.b = 0.0
        marker.color.a = 1.0

        self.marker_pub.publish(marker)
        self.marker_visible = True

        transform = TransformStamped()
        transform.header = point.header
        transform.child_frame_id = "uwb_tag_link"

        transform.transform.translation.x = x
        transform.transform.translation.y = y
        transform.transform.translation.z = z

        # Identity is a placeholder orientation:
        # UWB ranges measure position, not rotation.
        transform.transform.rotation.w = 1.0

        self.tf_broadcaster.sendTransform(transform)

    def check_timeout(self):
        if self.last_received is None:
            return

        timeout = self.get_parameter(
            "tracking_timeout_s"
        ).value

        if time.monotonic() - self.last_received <= timeout:
            return

        self.previous_position = None

        if self.marker_visible:
            marker = Marker()
            marker.header.frame_id = "base_link"
            marker.header.stamp = (
                self.get_clock().now().to_msg()
            )
            marker.ns = "uwb_tag"
            marker.id = 0
            marker.action = Marker.DELETE

            self.marker_pub.publish(marker)
            self.marker_visible = False

    def destroy_node(self):
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = UWBPositionNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
