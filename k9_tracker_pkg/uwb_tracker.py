
#!/usr/bin/env python3

import serial
import re

import rclpy
from rclpy.node import Node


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

        # A new notification begins.
        match = self.header_pattern.search(line)

        if match:
            self.notifications[name] = {
                "session_handle": int(match.group(1)),
                "sequence_number": int(match.group(2)),
                "block_index": int(match.group(3)),
                "n_measurements": int(match.group(4)),
            }

        if name not in self.notifications:
            return

        # Parse any measurement in this line.
        match = self.measurement_pattern.search(line)

        if match:
            notification = self.notifications[name]

            peer = int(match.group(1), 16)
            status = match.group(2)
            distance_cm = match.group(3)

            if peer != 0:
                self.get_logger().warning(
                    f"{name}: unexpected peer address {peer}"
                )
                return

            if status == "SUCCESS" and distance_cm is not None:
                distance_m = int(distance_cm) / 100.0

                self.get_logger().info(
                    f"{name}: "
                    f"block={notification['block_index']} "
                    f"seq={notification['sequence_number']} "
                    f"distance={distance_m:.3f}m "
                    f"status={status}"
                )

            elif status != "SUCCESS":
                self.get_logger().debug(
                    f"{name}: "
                    f"block={notification['block_index']} "
                    f"status={status}"
                )

        # End of notification.
        if "}" in line:
            self.notifications.pop(name, None)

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
