#!/usr/bin/env python3
import math
import time
import serial
import rclpy
from rclpy.node import Node
from k9_interfaces_pkg.msg import UwbRanges
from .acquisition import IDS, Parser, Blocks


class UWBTracker(Node):
    def __init__(self):
        super().__init__('uwb_tracker')
        self.declare_parameter('responder_ids', list(IDS))
        self.declare_parameter('devices', ['/dev/'+s for s in IDS])
        self.declare_parameter('initiator_address', 0)
        self.declare_parameter('block_timeout_s', .35)
        self.declare_parameter('max_block_skew_s', .35)
        self.ids = list(self.get_parameter('responder_ids').value)
        devices = list(self.get_parameter('devices').value)
        if len(self.ids) != 5 or len(set(self.ids)) != 5 or len(devices) != 5 or len(set(devices)) != 5:
            raise ValueError('configure five unique responder IDs and five unique devices')
        self.devices = dict(zip(self.ids, devices))
        self.peer = int(self.get_parameter('initiator_address').value)
        self.blocks = Blocks(self.ids, self.get_parameter('block_timeout_s').value,
                             self.get_parameter('max_block_skew_s').value)
        # A restarted publisher must not reuse the previous process's epoch.
        self.blocks.epoch = time.time_ns() & 0xffffffff
        if self.blocks.timeout <= 0 or self.blocks.skew <= 0:
            raise ValueError('timeouts must be positive')
        self.ports, self.buffers, self.parsers = {}, {}, {}
        self.next_connect = 0.
        self.pub = self.create_publisher(UwbRanges, '/k9/uwb/ranges', 10)
        self.create_timer(.02, self.poll)

    def publish(self, completed):
        for index, epoch, stamp, values in completed:
            if not 0 <= index <= 0xffffffff:
                self.get_logger().error('block index exceeds uint32; discarded')
                continue
            msg = UwbRanges()
            msg.header.frame_id = 'base_link'
            msg.header.stamp = stamp
            msg.block_index, msg.sync_epoch = index, epoch
            msg.responder_ids = self.ids
            msg.ranges_m = [float(values.get(s, math.nan)) for s in self.ids]
            self.pub.publish(msg)

    def poll(self):
        now = time.monotonic()
        if now >= self.next_connect:
            self.next_connect = now+5.
            for name, device in self.devices.items():
                if name in self.ports:
                    continue
                try:
                    port = serial.Serial(device, 115200, timeout=0, rtscts=False,
                                         xonxoff=False, dsrdtr=False)
                    port.reset_input_buffer()
                    self.ports[name] = port
                    self.buffers[name] = bytearray()
                    self.parsers[name] = Parser(self.peer)
                    self.blocks.reset(now)
                    self.get_logger().info(f'{name}: connected to {device}')
                except (serial.SerialException, OSError) as exc:
                    self.get_logger().warning(f'{name}: waiting for {device}: {exc}')
        self.publish(self.blocks.flush(now))
        for name, port in list(self.ports.items()):
            try:
                self.buffers[name].extend(port.read(min(port.in_waiting, 4096)))
                while b'\n' in self.buffers[name]:
                    line, _, remainder = self.buffers[name].partition(b'\n')
                    self.buffers[name] = bytearray(remainder)
                    for index, distance in self.parsers[name].feed(line.decode('utf8', errors='replace')):
                        self.publish(self.blocks.add(name, index, distance,
                            time.monotonic(), self.get_clock().now().to_msg()))
                if len(self.buffers[name]) > 8192:
                    self.buffers[name].clear()
                    self.parsers[name] = Parser(self.peer)
                    self.get_logger().warning(f'{name}: discarded oversized notification')
            except (serial.SerialException, OSError) as exc:
                self.get_logger().warning(f'{name}: disconnected: {exc}')
                port.close()
                del self.ports[name]
                self.blocks.reset(time.monotonic())

    def destroy_node(self):
        for port in self.ports.values():
            port.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = UWBTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
