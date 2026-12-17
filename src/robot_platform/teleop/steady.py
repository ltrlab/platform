"""Steady arms: the leaders' commands without the shake that sets Minerva's arms wobbling.

The arms hold still when their commands do: they wobble after motion, at 3.0 to 4.5 Hz, from flex the motors do not feel
directly (measured in the sessions of 2026-12-17; docs/robots/minerva/ARM_WOBBLE.md). Sideways it is the body both arms hang
from, so each arm swings the other; up and down it is within each arm. A hand's own motion holds some of that band, and a
flexible arm rings with it. This takes that band out of each arm joint's target, and leaves the slower motion, and what is
faster, as it is. It costs a delay (`delay_ms`), the same for every arm joint, so the hand's path keeps its shape.

It shapes targets only: the lifecycle's speed, acceleration and position limits and the receiver's own come after it, and
Hold, Return and Disable never pass through it. Grippers are left as they are.
"""

import math

CENTRE_HZ = 3.7
# How deep the band is cut, and how wide, as the notch's two damping ratios. The wobble's frequency moves with the arms'
# pose, so a narrow cut would miss it.
LEVELS = {'off': None, 'light': (0.1, 0.3), 'strong': (0.1, 0.6)}
GAP_S = 0.1  # Targets further apart than this start it again from the newest one.


def level(value):
    if not isinstance(value, str) or value not in LEVELS:
        raise ValueError('Steady arms is ' + ', '.join(LEVELS))
    return value


def delay_ms(value):
    """What the level adds to slow motion's delay."""
    shape = LEVELS[level(value)]
    return 0.0 if shape is None else 1000 * 2 * (shape[1] - shape[0]) / (2 * math.pi * CENTRE_HZ)


def notch(shape, period_s):
    """The notch's difference equation at `period_s` (bilinear, its centre kept): (b0, b1, b2), (a1, a2)."""
    depth, width = shape
    w = 2 * math.pi * CENTRE_HZ
    k = w / math.tan(w * period_s / 2)
    scale = k * k + 2 * width * w * k + w * w
    middle = 2 * (w * w - k * k) / scale
    return (
        ((k * k + 2 * depth * w * k + w * w) / scale, middle, (k * k - 2 * depth * w * k + w * w) / scale),
        (middle, (k * k - 2 * width * w * k + w * w) / scale),
    )


class SteadyArms:
    """The filter over a session's leader targets, one step a control cycle. `limits`: {motor: (low, high)}, which a
    filtered target keeps to as the leader's own does."""

    def __init__(self, period_s, limits, value='off'):
        self.period_s, self.limits = float(period_s), dict(limits)
        self.level = self.wanted = level(value)
        self._reset()

    def _reset(self):
        self._at, self._state = None, {}
        shape = LEVELS[self.level]
        self._taps = None if shape is None else notch(shape, self.period_s)

    def set(self, value):
        """Asked for now; taken once the arms follow nothing (`apply`), so that changing it never moves them."""
        self.wanted = level(value)

    def apply(self, rows, now, *, following):
        """The leaders' target rows with each arm joint's position filtered. Their stamps and sequences stay the
        leaders': filtering never makes a sample fresher."""
        if self.wanted != self.level and not following:
            self.level = self.wanted
            self._reset()
        if self._taps is None:
            return rows
        if self._at is None or not 0 < now - self._at <= GAP_S:
            self._state = {}
        self._at = now
        (b0, b1, b2), (a1, a2) = self._taps
        result = []
        for row in rows:
            name, x = row['name'], row['position']
            if name not in self.limits or 'gripper' in name:
                result.append(row)
                continue
            # A joint's first target is where the filter has always been: it starts at rest.
            z1, z2 = self._state.get(name) or (x * (1 - b0), x * (b2 - a2))
            y = b0 * x + z1
            self._state[name] = (b1 * x - a1 * y + z2, b2 * x - a2 * y)
            low, high = self.limits[name]
            result.append(dict(row, position=min(max(y, low), high)))
        return result

    def snapshot(self):
        return {'level': self.level, 'wanted': self.wanted, 'delay_ms': round(delay_ms(self.level))}
