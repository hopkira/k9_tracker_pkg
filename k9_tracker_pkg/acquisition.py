"""Qorvo text parser and bounded block assembly, independent of ROS."""
import re
import math

IDS = ('uwb_head', 'uwb_fr', 'uwb_fl', 'uwb_rr', 'uwb_rl')


class Parser:
    header = re.compile(r'SESSION_INFO_NTF:\s*\{[^}]*?block_index=(\d+)')
    measurement = re.compile(r'\[mac_address=0x([0-9A-Fa-f]+),\s*status="([^"]+)"(?:,\s*distance\[cm\]=(\d+))?')

    def __init__(self, peer=0):
        self.block = None
        self.peer = peer

    def feed(self, line):
        h = self.header.search(line)
        if h:
            self.block = int(h[1])
        result = []
        if self.block is not None:
            for m in self.measurement.finditer(line):
                if int(m[1], 16) != self.peer:
                    continue
                value = int(m[3])/100 if m[2] == 'SUCCESS' and m[3] else math.nan
                if value <= 0:
                    value = math.nan
                result.append((self.block, value))
        if '}' in line:
            self.block = None
        return result


class Blocks:
    def __init__(self, ids=IDS, timeout=.35, skew=.35):
        self.ids = tuple(ids)
        self.timeout, self.skew = timeout, skew
        self.epoch = 0
        self.pending = {}
        self.last = {}
        self.closed = -1
        self.quiet_until = 0.

    def reset(self, now):
        self.pending.clear()
        self.last.clear()
        self.closed = -1
        self.epoch = (self.epoch + 1) & 0xffffffff
        # Drain old notifications after reconnect/counter resets.
        self.quiet_until = now + self.timeout

    def add(self, name, index, distance, now, stamp):
        if name not in self.ids:
            raise ValueError('unknown responder')
        previous = self.last.get(name)
        if previous is not None and index < previous:
            self.reset(now)
        self.last[name] = index
        if now < self.quiet_until or index <= self.closed:
            return []
        block = self.pending.setdefault(index, {'start': now, 'stamp': stamp, 'values': {}})
        # First result wins; duplicate notifications cannot rewrite a block.
        block['values'].setdefault(name, (distance, now))
        return self.flush(now)

    def flush(self, now):
        ready = []
        # Publish in block order, retaining partial cycles until the deadline.
        for index in sorted(list(self.pending)):
            b = self.pending[index]
            if len(b['values']) < len(self.ids) and now-b['start'] < self.timeout:
                break
            values = {name: value for name, (value, t) in b['values'].items()
                      if t-b['start'] <= self.skew}
            ready.append((index, self.epoch, b['stamp'], values))
            self.closed = index
            del self.pending[index]
        return ready
