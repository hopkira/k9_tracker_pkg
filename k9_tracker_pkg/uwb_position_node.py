#!/usr/bin/env python3
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PointStamped, TransformStamped
from visualization_msgs.msg import Marker
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from k9_interfaces_pkg.msg import UwbRanges
from tf2_ros import Buffer, TransformListener, TransformBroadcaster, TransformException
from .acquisition import IDS
from .solver import solve


class UWBPositionNode(Node):
    def __init__(self):
        super().__init__('uwb_position_node')
        # Survey_006 calibrated mean raw range errors (m) for head/fr/fl/rr/rl
        # over all 16 static ground-truth points.  Subtracting these reduced
        # block mean static position error from ~0.41 m to ~0.33 m.
        defaults = {'responder_ids': list(IDS), 'anchor_frames': [s+'_link' for s in IDS],
                    'tag_height_m': .65, 'range_sigma_m': .04, 'inlier_gate_m': .20,
                    'ambiguity_distance_m': .40, 'ambiguity_cost': .10,
                    'max_condition': 30., 'tracking_timeout_s': .6,
                    'max_message_age_s': .6,
                    'range_bias_m': [0.075, 0.148, 0.137, 0.143, 0.217]}
        for k, v in defaults.items():
            self.declare_parameter(k, v)
        self.config = {k: self.get_parameter(k).value for k in defaults}
        ids, frames = self.config['responder_ids'], self.config['anchor_frames']
        if len(ids) != 5 or len(set(ids)) != 5 or len(frames) != 5 or len(set(frames)) != 5:
            raise ValueError('five unique IDs and frames required')
        if len(self.config['range_bias_m']) != 5:
            raise ValueError('one range bias per responder required')
        if not np.isfinite(self.config['tag_height_m']):
            raise ValueError('tag height must be finite')
        if not np.isfinite(self.config['ambiguity_cost']) or self.config['ambiguity_cost'] < 0:
            raise ValueError('ambiguity cost must be finite and nonnegative')
        self.frames = dict(zip(ids, frames))
        self.bias = dict(zip(ids, self.config['range_bias_m']))
        if not np.isfinite(list(self.bias.values())).all():
            raise ValueError('range biases must be finite')
        for key in ('range_sigma_m', 'inlier_gate_m', 'ambiguity_distance_m',
                    'max_condition', 'tracking_timeout_s', 'max_message_age_s'):
            if not np.isfinite(self.config[key]) or self.config[key] <= 0:
                raise ValueError(f'{key} must be finite and positive')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        self.pub = self.create_publisher(PointStamped, '/k9/uwb/tag_position', 10)
        self.markers = self.create_publisher(Marker, '/k9/uwb/tag_marker', 10)
        self.diagnostics = self.create_publisher(DiagnosticArray, '/k9/uwb/diagnostics', 10)
        self.create_subscription(UwbRanges, '/k9/uwb/ranges', self.on_ranges, 10)
        self.last_fix = None
        self.visible = False
        self.last_epoch = None
        self.last_block = -1
        self.started = time.monotonic()
        self.create_timer(.2, self.timeout)

    def diagnostic(self, reason, level=1, **fields):
        msg = DiagnosticArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        status = DiagnosticStatus()
        status.name = 'uwb_position'
        status.hardware_id = 'k9_uwb'
        status.level = bytes([level])  # ROS byte is a single-byte bytes object.
        status.message = reason
        status.values = [KeyValue(key=k, value=str(v)) for k, v in fields.items()]
        msg.status = [status]
        self.diagnostics.publish(msg)

    def on_ranges(self, msg):
        ids = list(msg.responder_ids)
        if len(ids) != len(msg.ranges_m) or len(set(ids)) != len(ids) or any(i not in self.frames for i in ids):
            self.diagnostic('invalid range array', 2)
            return
        if msg.sync_epoch != self.last_epoch:
            self.last_epoch, self.last_block = msg.sync_epoch, -1
            self.clear_marker()
            self.last_fix = None
        if msg.block_index <= self.last_block:
            self.diagnostic('duplicate or out-of-order block')
            return
        self.last_block = msg.block_index
        age = (self.get_clock().now()-Time.from_msg(msg.header.stamp)).nanoseconds/1e9
        if age < -.1 or age > self.config['max_message_age_s']:
            self.diagnostic('stale or future range block', age_s=age)
            return
        anchors, ranges, used, missing = [], [], [], []
        for name, raw in zip(ids, msg.ranges_m):
            if not np.isfinite(raw) or raw <= 0:
                continue
            value = raw-self.bias[name]
            if value <= 0:
                continue
            try:
                tf = self.buffer.lookup_transform('base_link', self.frames[name], Time.from_msg(msg.header.stamp))
            except TransformException:
                missing.append(self.frames[name])
                continue
            t = tf.transform.translation
            anchors.append([t.x, t.y, t.z])
            ranges.append(value)
            used.append(name)
        # Do not silently operate with an incomplete robot description.
        if missing:
            self.diagnostic('waiting for antenna TF', missing_frames=','.join(missing))
            return
        fix, reason = solve(anchors, ranges, height=self.config['tag_height_m'],
            sigma=self.config['range_sigma_m'], gate=self.config['inlier_gate_m'],
            ambiguity_distance=self.config['ambiguity_distance_m'],
            ambiguity_cost=self.config['ambiguity_cost'], max_condition=self.config['max_condition'])
        if fix is None:
            self.diagnostic(reason, responders=','.join(used))
            return
        # Avoid publishing a now-stale position if solver work exceeded its budget.
        age = (self.get_clock().now()-Time.from_msg(msg.header.stamp)).nanoseconds/1e9
        if age > self.config['max_message_age_s']:
            self.diagnostic('solution expired during calculation', age_s=age)
            return
        self.last_fix = time.monotonic()
        point = PointStamped()
        point.header = msg.header
        point.header.frame_id = 'base_link'
        point.point.x, point.point.y, point.point.z = map(float, fix.position)
        self.pub.publish(point)
        marker = Marker()
        marker.header = point.header
        marker.ns, marker.id = 'uwb_tag', 0
        marker.type, marker.action = Marker.SPHERE, Marker.ADD
        marker.pose.position = point.point
        marker.pose.orientation.w = 1.
        marker.scale.x = marker.scale.y = marker.scale.z = .12
        marker.color.r, marker.color.g, marker.color.a = 1., .75, 1.
        marker.lifetime.sec = int(self.config['tracking_timeout_s'])
        marker.lifetime.nanosec = int((self.config['tracking_timeout_s'] % 1)*1e9)
        self.markers.publish(marker)
        self.visible = True
        tf = TransformStamped()
        tf.header = point.header
        tf.child_frame_id = 'uwb_tag_link'
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, fix.position)
        tf.transform.rotation.w = 1.
        self.broadcaster.sendTransform(tf)
        self.diagnostic(fix.status, 0 if fix.status == 'ok' else 1,
            inliers=','.join(n for n, ok in zip(used, fix.inliers) if ok),
            rejected=','.join(n for n, ok in zip(used, fix.inliers) if not ok),
            residuals_m=dict(zip(used, np.round(fix.residuals, 4).tolist())),
            rms_m=fix.rms, geometry_condition=fix.condition)

    def clear_marker(self):
        if self.visible:
            m = Marker()
            m.header.frame_id = 'base_link'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns, m.id, m.action = 'uwb_tag', 0, Marker.DELETE
            self.markers.publish(m)
            self.visible = False

    def timeout(self):
        if time.monotonic()-(self.last_fix or self.started) > self.config['tracking_timeout_s']:
            self.clear_marker()
            self.diagnostic('no recent accepted fix')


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
