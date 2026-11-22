
#!/usr/bin/env python3

import time
import serial
import re

import rclpy
from rclpy.node import Node
from k9_interfaces_pkg.msg import UwbRanges


ANCHORS = {
    "NOSE": "/dev/uwb_nose",
    "TAIL": "/dev/uwb_tail",
    "SIDE": "/dev/uwb_side",
}


class UWBTracker(Node):

    def __init__(self):
        super().__init__("uwb_tracker")

        self.ports = {}
        self.buffers = {}

        self.notifications = {}

        # Pending ranging blocks indexed by the shared UWB block index.
        self.pending_blocks = {}

        # Track block progression independently for each anchor.
        self.last_block_index = {}

        # Maximum time to retain an incomplete block.
        self.block_timeout = 0.6

        # Maximum difference between the first and last arrival
        # of measurements belonging to the same block.
        self.max_block_skew = 0.35

        # Local generation counter for resynchronisation.
        self.sync_epoch = 0

        self.anchor_names = ("NOSE", "TAIL", "SIDE")

        self.header_pattern = re.compile(
            r'SESSION_INFO_NTF:\s*\{'
            r'session_handle=(\d+),\s*'
            r'sequence_number=(\d+),\s*'
            r'block_index=(\d+),\s*'
            r'n_measurements=(\d+)'
        )

        self.measurement_pattern = re.compile(
            r'\[mac_address=0x([0-9A-Fa-f]+),\s*'
            r'status="([^"]+)"'
            r'(?:,\s*distance\[cm\]=(\d+))?'
        )

        self.ranges_pub = self.create_publisher(
            UwbRanges,
            '/k9/uwb/ranges',
            10
        )

        for name, device in ANCHORS.items():
            try:
                port = serial.Serial(
                    port=device,
                    baudrate=115200,
                    timeout=0,
                    rtscts=False,
                    xonxoff=False,
                    dsrdtr=False,
                )

                self.ports[name] = port
                self.buffers[name] = bytearray()

                self.get_logger().info(
                    f"{name}: connected to {device}"
                )

            except (serial.SerialException, OSError) as exc:
                self.get_logger().error(
                    f"{name}: cannot open {device}: {exc}"
                )
        

        # Poll all serial ports without blocking ROS.
        self.timer = self.create_timer(
            0.05, self.read_serial
        )

        self.get_logger().info(
            "UWB tracker serial acquisition started"
        )

    def read_serial(self):
        self.expire_blocks()
        for name, port in list(self.ports.items()):
            try:
                available = port.in_waiting

                if not available:
                    continue

                data = port.read(min(available, 4096))
                self.buffers[name].extend(data)

                # Notifications can span multiple serial reads.
                while b"\n" in self.buffers[name]:
                    line, _, remaining = (
                        self.buffers[name].partition(b"\n")
                    )
                    self.buffers[name] = bytearray(remaining)

                    text = line.decode(
                        "utf-8", errors="replace"
                    ).strip()

                    if text:
                        self.process_line(name, text)

                # Protect against a malformed, unbounded line.
                if len(self.buffers[name]) > 8192:
                    self.buffers[name].clear()
                    self.get_logger().warning(
                        f"{name}: discarded oversized line"
                    )

            except (serial.SerialException, OSError) as exc:
                self.get_logger().error(
                    f"{name}: serial error: {exc}"
                )
                port.close()
                del self.ports[name]
                self.buffers.pop(name, None)

    def process_line(self, name, line):
        # Detect a new Qorvo notification.
        match = self.header_pattern.search(line)

        if match:
            self.notifications[name] = {
                "session_handle": int(match.group(1)),
                "sequence_number": int(match.group(2)),
                "block_index": int(match.group(3)),
                "n_measurements": int(match.group(4)),
            }

        notification = self.notifications.get(name)

        if notification is None:
            return

        match = self.measurement_pattern.search(line)

        if match:
            peer = int(match.group(1), 16)
            status = match.group(2)
            distance_cm = match.group(3)
            block_index = notification["block_index"]

            if peer != 0:
                self.get_logger().warning(
                    f"{name}: unexpected peer 0x{peer:04X}"
                )

            elif status == "SUCCESS" and distance_cm is not None:
                self.add_measurement(
                    name,
                    block_index,
                    int(distance_cm) / 100.0,
                )

            elif status != "SUCCESS":
                # Remember block progression even when ranging fails.
                previous = self.last_block_index.get(name)

                if previous is not None and block_index < previous:
                    self.reset_synchronizer(
                        f"{name} block changed "
                        f"{previous} -> {block_index}"
                    )

                self.last_block_index[name] = block_index

                # Invalidate a pending partial block on failure.
                self.pending_blocks.pop(block_index, None)

                self.get_logger().debug(
                    f"{name}: block={block_index} status={status}"
                )

        # A notification is complete at the closing brace.
        if "}" in line:
            self.notifications.pop(name, None)

    def reset_synchronizer(self, reason):
        """Discard incomplete measurements after a sync disruption."""

        self.pending_blocks.clear()
        self.sync_epoch += 1

        self.get_logger().warning(
            f"UWB resynchronising: {reason}, "
            f"epoch={self.sync_epoch}"
        )

    def add_measurement(self, anchor, block_index, distance_m):
        """Add one successful measurement to a ranging block."""

        now = time.monotonic()

        # Detect a backward block-index jump. This also safely
        # handles counter wrap by starting a fresh local epoch.
        previous = self.last_block_index.get(anchor)

        if previous is not None and block_index < previous:
            self.reset_synchronizer(
                f"{anchor} block changed {previous} -> {block_index}"
            )

        self.last_block_index[anchor] = block_index

        self.expire_blocks(now)

        # Create a pending block if this is its first measurement.
        if block_index not in self.pending_blocks:
            self.pending_blocks[block_index] = {
                "first_seen": now,
                "measurements": {},
            }

        block = self.pending_blocks[block_index]

        # Save the measurement from this anchor.
        block["measurements"][anchor] = {
            "distance_m": distance_m,
            "received_at": now,
        }

        measurements = block["measurements"]

        # Wait until we have one measurement from each anchor.
        if not all(
            anchor_name in measurements
            for anchor_name in self.anchor_names
        ):
            return

        arrival_times = [
            measurements[a]["received_at"]
            for a in self.anchor_names
        ]

        if max(arrival_times) - min(arrival_times) > self.max_block_skew:
            self.get_logger().warning(
                f"Block {block_index}: excessive arrival skew"
            )
            del self.pending_blocks[block_index]
            return

        ranges = {
            a: measurements[a]["distance_m"]
            for a in self.anchor_names
        }

        # Remove the completed block before processing it.
        del self.pending_blocks[block_index]

        self.process_complete_block(block_index, ranges)

    def expire_blocks(self, now=None):
        """Remove incomplete ranging blocks that are too old."""

        if now is None:
            now = time.monotonic()

        expired = [
            index
            for index, block in self.pending_blocks.items()
            if now - block["first_seen"] > self.block_timeout
        ]

        for index in expired:
            del self.pending_blocks[index]

    def process_complete_block(self, block_index, ranges):
        """Publish a complete synchronised set of UWB ranges."""

        msg = UwbRanges()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"

        msg.block_index = block_index
        msg.sync_epoch = self.sync_epoch

        msg.nose_m = ranges["NOSE"]
        msg.tail_m = ranges["TAIL"]
        msg.side_m = ranges["SIDE"]

        self.ranges_pub.publish(msg)

        self.get_logger().info(
            f"BLOCK {block_index} | "
            f"NOSE={msg.nose_m:.3f}m | "
            f"TAIL={msg.tail_m:.3f}m | "
            f"SIDE={msg.side_m:.3f}m"
        )

    def destroy_node(self):
        for port in self.ports.values():
            if port.is_open:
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


if __name__ == "__main__":
    main()
