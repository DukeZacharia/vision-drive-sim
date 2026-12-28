"""Find the lane in a front camera image with OpenCV."""
import cv2
import numpy as np

W, H = 640, 360
FOV = 65                # horizontal, degrees
CAM_HEIGHT = 2.02       # metres above the road
CAM_PITCH = 5.5         # degrees, looking down (5 from the mount, the rest from the suspension)
LANE_WIDTH = 3.5
NEAR, FAR = 5.0, 24.0   # part of the road we look at, metres ahead of the camera

# focal length in pixels, it follows from the image width and the viewing angle
F = W / 2 / np.tan(np.radians(FOV / 2))
# how much the camera looks down, in radians
P = np.radians(CAM_PITCH)


def to_road(u, v):
    """Pixel -> metres on a flat road (x to the right, y ahead)."""
    # direction of this pixel, seen from the camera
    a, b = (u - W / 2) / F, (v - H / 2) / F
    # how far to go in that direction until we hit the road
    t = CAM_HEIGHT / (b * np.cos(P) + np.sin(P))
    return a * t, t * (np.cos(P) - b * np.sin(P))


def to_pixel(x, y):
    # the same thing backwards: a point on the road to a pixel
    depth = y * np.cos(P) + CAM_HEIGHT * np.sin(P)
    down = CAM_HEIGHT * np.cos(P) - y * np.sin(P)
    return W / 2 + F * x / depth, H / 2 + F * down / depth


# image rows between 24 m and 5 m ahead, we ignore the rest
TOP, BOTTOM = int(to_pixel(0, FAR)[1]), min(H, int(to_pixel(0, NEAR)[1]))


def paint_mask(img):
    """Thin things that are brighter than the road next to them, plus yellow paint."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # top-hat keeps bright things narrower than 61 pixels, so paint stays and wide areas go
    thin = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((1, 61), np.uint8))
    # HSV separates the colour from the brightness
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # white paint: bright, thin and without much colour
    white = (thin > 22) & (hsv[..., 1] < 60)
    # yellow paint: only the yellow part of the colours
    yellow = cv2.inRange(hsv, (18, 90, 110), (35, 255, 255)) > 0
    mask = white | yellow
    mask[:TOP] = mask[BOTTOM:] = False
    return mask, yellow


class LaneFinder:
    """Tracks the lane centre: straight for `start` metres, then a curve.

    x = c0 + c1*y + bend/2 * (y - start)^2, the last part only after `start`.
    """
    # the 41 bends and 5 starting points we try on every image
    BENDS = np.linspace(-0.05, 0.05, 41)
    STARTS = (0.0, 5.0, 9.0, 13.0, 17.0)

    def __init__(self):
        self.c0 = self.c1 = self.bend = self.start = 0.0
        self.seen = 0    # paint pixels used in the last frame
        self.lost = 0    # frames in a row without enough paint

    def centre(self, y):
        return self.c0 + self.c1 * y + self.bend / 2 * np.maximum(0, y - self.start) ** 2

    def move(self, metres, turned):
        """The car drove forward and turned (radians, left is positive), so the road looks different now."""
        # how far we already are into the bend
        inside = max(0.0, metres - self.start)
        self.c0, self.c1 = float(self.centre(metres)), self.c1 + self.bend * inside + turned
        self.start = max(0.0, self.start - metres)

    def update(self, img, metres=0.0, turned=0.0):
        # first guess: the old lane, moved by how the car drove
        self.move(metres, turned)
        mask, yellow = paint_mask(img)
        # row and column of every paint pixel
        v, u = np.nonzero(mask)
        left_only = yellow[v, u]  # yellow separates the directions, so it is always on our left
        # the same pixels in metres on the road
        x, y = to_road(u, v)
        keep = np.abs(x) < 14
        x, y, left_only = x[keep], y[keep], left_only[keep]
        # 1500 points are enough, more only makes it slow
        if len(x) > 1500:
            pick = np.linspace(0, len(x) - 1, 1500).astype(int)
            x, y, left_only = x[pick], y[pick], left_only[pick]
        w = (y / FAR) ** 2  # far paint covers fewer pixels

        # try every bend and pick the one that puts the lane edges on paint
        best = (-1.0, self.bend, self.start)
        for start in self.STARTS:
            base = self.c0 + self.c1 * y
            curve = np.maximum(0, y - start) ** 2 / 2
            # how far each paint point is from the lane centre, for every bend
            off = x - base - self.BENDS[:, None] * curve
            # and how far from where a lane edge should be
            off = np.where(left_only, np.abs(off + LANE_WIDTH / 2), np.abs(np.abs(off) - LANE_WIDTH / 2))
            # points close to an edge count, more than 0.4 m away they count nothing
            score = (w * np.clip(1 - off / 0.4, 0, None)).sum(1)
            # small penalty for jumping to a very different bend
            score -= 0.02 * w.sum() * np.abs(self.BENDS - self.bend) / 0.05
            k = int(score.argmax())
            if score[k] > best[0]:
                best = (score[k], self.BENDS[k], start)
        _, bend, start = best

        # now make it exact: fit the lane to the paint near its edges, first loosely, then tighter
        c = np.array([self.c0, self.c1, bend])
        for reach in (0.7, 0.4):
            curve = np.maximum(0, y - start) ** 2 / 2
            off = x - c[0] - c[1] * y - c[2] * curve
            side = np.where((off > 0) & ~left_only, 1, -1) * LANE_WIDTH / 2
            near = np.abs(off - side) < reach
            self.seen = int(near.sum())
            # not enough paint: keep the old lane
            if self.seen < 40:
                self.lost += 1
                return
            # least squares: the lane that fits all those points best
            A = np.stack([np.ones(self.seen), y[near], curve[near]], 1) * w[near, None]
            hold = np.diag([2.0, 20.0, 60.0])  # stay near the last guess when paint is thin
            c = np.linalg.lstsq(np.vstack([A, hold]), np.r_[(x - side)[near] * w[near], hold @ c], rcond=None)[0]
        self.c0, self.c1, self.bend = map(float, c)
        self.start, self.lost = start, 0
