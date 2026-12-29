"""Measure distance with two cameras next to each other.

A near object moves a lot between the two images, a far one hardly moves.
That shift is the disparity d, and the distance is Z = F * BASELINE / d.
"""
import cv2
import numpy as np
from metadrive.component.sensors.rgb_camera import RGBCamera

from lane import F, H, W

BASELINE = 0.5               # metres between the two cameras
MOUNT, LOOK = (0, 0.8, 1.5), (0, -5, 0)    # the left one sits where the front camera is
SHARP = 2                    # twice the resolution of the front camera, that halves the error
MOST = 96 * SHARP            # largest shift we search for, that is about 2.6 m away
SKY = 80 * SHARP             # rows at the top we skip
BLOCK = 3
DETAIL = 0.5                 # areas with less detail than this are blank, like the side of a white truck

matcher = cv2.StereoSGBM_create(
    minDisparity=0, numDisparities=MOST, blockSize=BLOCK, P1=8 * BLOCK ** 2, P2=32 * BLOCK ** 2, disp12MaxDiff=1,
    preFilterCap=63, uniquenessRatio=8, speckleWindowSize=80 * SHARP ** 2, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def add_cameras(env):
    """Call this before the first reset."""
    for name in ("left", "right"):
        env.config["sensors"][name] = (RGBCamera, W * SHARP, H * SHARP)


def look(env):
    """The left and the right image."""
    return [np.asarray(env.engine.get_sensor(name).perceive(
        False, env.agent.origin, position=[MOUNT[0] + x, *MOUNT[1:]], hpr=LOOK))[..., :3] for name, x in (("left", 0), ("right", BASELINE))]


def measure(left, right):
    """Distance in metres for every pixel of the front camera, nan where we can't tell."""
    left, right = [cv2.cvtColor(i[SKY:], cv2.COLOR_BGR2GRAY) for i in (left, right)]
    # the matcher skips the first MOST columns, so add empty ones and cut them off again
    wide = [cv2.copyMakeBorder(i, 0, 0, MOST, 0, cv2.BORDER_CONSTANT) for i in (left, right)]
    d = matcher.compute(*wide)[:, MOST:] / 16
    d[d > np.arange(d.shape[1])] = 0    # the right camera can't see these
    # nothing to match in a blank area, the matcher would only guess there
    detail = cv2.blur(np.abs(cv2.Sobel(left, cv2.CV_32F, 1, 0, ksize=3)) / 4, (15, 15))
    d[detail < DETAIL] = 0
    d = d[::SHARP, ::SHARP] / SHARP
    out = np.full((H, W), np.nan)
    out[SKY // SHARP:] = np.where(d > 0.5, F * BASELINE / np.maximum(d, 0.5), np.nan)
    return out


def colour(depth, far=50):
    """Depth as a picture: red is near, blue is far, black is unknown."""
    near = np.nan_to_num(np.clip(1 - depth / far, 0, 1))
    out = cv2.applyColorMap((near * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out[np.isnan(depth)] = 0
    return out
