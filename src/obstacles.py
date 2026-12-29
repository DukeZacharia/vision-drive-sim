"""Find cars in the stereo distances and decide how fast is still safe.

Everything that stands up from the road counts, no matter what it is. The rules are the
same idea as in teacher.py, but here every number comes from the cameras.
"""
import cv2
import numpy as np

from lane import CAM_HEIGHT, F, H, W, P

STEP = 2             # every second pixel is enough
LOW, HIGH = 0.4, 2.6    # metres above the road: higher than paint, lower than bridges
FAR = 45.0           # metres, further away the lane position is too uncertain
BUMPER = 1.5         # metres from the camera to our front bumper
OURS = 1.35          # half the width we need to drive through, metres
NEXT = 4.6           # up to here is the lane next to us
ENOUGH = 20          # points we need before we believe it

GAP = 4.0            # metres we want to stop behind a car
BRAKE = 2.0          # m/s2
BEHIND = 2.0         # metres we stay behind a moving car in the next lane
PASS = 8 / 3.6       # how much faster than a slow neighbour we dare to pass, m/s
SOON = 3.0           # seconds we look ahead for a car moving over
DT = 0.1

v, u = np.mgrid[:H, :W]
RIGHT, DOWN = (u - W / 2) / F, (v - H / 2) / F


def height(depth):
    """Metres above the road for every pixel."""
    return CAM_HEIGHT - depth * (np.sin(P) + DOWN * np.cos(P))


def standing(depth):
    """Points that stand up from the road: metres to the right and ahead of the camera."""
    pick = np.s_[::STEP, ::STEP]
    z, up, down = depth[pick], height(depth)[pick], DOWN[pick]
    ahead = z * (np.cos(P) - down * np.sin(P))
    keep = (up > LOW) & (up < HIGH) & (ahead < FAR)    # nan is never kept
    return (RIGHT[pick] * z)[keep], ahead[keep]


def covered(depth):
    """Pixels where a car hides the road, so white cars are not taken for paint."""
    up = ((height(depth) > 0.25) & (depth < FAR)).astype(np.uint8)
    up = cv2.dilate(cv2.morphologyEx(up, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), np.ones((9, 9), np.uint8))
    # whatever is above the foot of a car in the picture is hidden behind it
    return np.maximum.accumulate(up[::-1])[::-1] > 0


class Track:
    """One number measured again and again: smooths it and works out how fast it changes."""
    def __init__(self, jump, trust=0.5, learn=0.15):
        self.jump, self.trust, self.learn = jump, trust, learn
        self.value, self.rate, self.age, self.unseen = None, 0.0, 0, 0

    def update(self, seen):
        if self.value is not None:
            self.value += self.rate * DT
        if seen is None:
            self.unseen += 1
            if self.unseen > 5:    # gone for half a second
                self.value, self.rate, self.age = None, 0.0, 0
            return
        self.unseen = 0
        if self.value is None or abs(seen - self.value) > self.jump:    # a different car
            self.value, self.rate, self.age = seen, 0.0, 0
            return
        off = seen - self.value
        self.value += self.trust * off
        self.rate += self.learn * off / DT
        self.age += 1


class Watch:
    """The nearest car in our lane and the nearest one in the lane next to us."""
    def __init__(self):
        self.gap = Track(3.0)
        self.next_gap, self.next_room = Track(3.0), Track(1.0)

    def update(self, depth, finder):
        x, y = standing(depth)
        side = x - finder.centre(y)
        ours, beside = np.abs(side) < OURS, (side >= OURS) & (side < NEXT)
        self.points = x[ours], y[ours]
        self.gap.update(self.nearest(y[ours]))
        near = self.nearest(y[beside])
        self.next_gap.update(near)
        # how much space there is between its side and the part of the road we need
        same = beside & (np.abs(y - BUMPER - near) < 3) if near is not None else beside
        self.next_room.update(float(np.percentile(side[same], 5)) - OURS if near is not None else None)

    @staticmethod
    def nearest(y):
        return None if len(y) < ENOUGH else float(np.partition(y, ENOUGH - 1)[ENOUGH - 1]) - BUMPER

    def safe_speed(self, mine):
        """m/s"""
        best = np.inf
        gap = self.gap.value
        if gap is not None:
            best = self.follow(gap, max(0.0, mine + self.gap.rate) if self.gap.age > 3 else 0.6 * mine)
        gap, room = self.next_gap.value, self.next_room.value
        if gap is not None and room is not None:
            other = max(0.0, mine + self.next_gap.rate) if self.next_gap.age > 3 else mine
            if self.next_room.age > 3 and self.next_room.rate < -0.15 and room + self.next_room.rate * SOON < 0:    # moving into our lane
                best = min(best, self.follow(gap, other))
            elif other > 0.5:    # do not drive right next to a moving car: hang back
                best = min(best, np.sqrt(other ** 2 + (gap - BEHIND) * 2 * BRAKE) if gap > BEHIND else max(0.0, other - 1.5))
            else:
                best = min(best, np.sqrt((other + PASS) ** 2 + max(0.0, gap - 2) * 2 * BRAKE))
        return best

    @staticmethod
    def follow(gap, other):
        return np.sqrt((gap - GAP) * 2 * BRAKE + other ** 2) if gap > GAP else max(0.0, min(other - 1.5, gap))
