"""Measure distance with two cameras next to each other.

A near object moves a lot between the two images, a far one hardly moves.
That shift is the disparity d, and the distance is Z = F * BASELINE / d.
"""
import cv2
import numpy as np

from lane import F

BASELINE = 0.5               # metres between the two cameras
MOUNT, LOOK = (0, 0.8, 1.5), (0, -5, 0)    # where the simulator puts the front camera
BLOCK = 5
MOST = 96                    # largest shift we search for, that is about 2.6 m away

matcher = cv2.StereoSGBM_create(
    minDisparity=0, numDisparities=MOST, blockSize=BLOCK, P1=8 * BLOCK ** 2, P2=32 * BLOCK ** 2,
    disp12MaxDiff=1, uniquenessRatio=8, speckleWindowSize=80, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def second_image(env):
    """The same view as the front camera, but from BASELINE metres further right."""
    img = env.engine.get_sensor("right").perceive(False, env.agent.origin, position=[MOUNT[0] + BASELINE, *MOUNT[1:]], hpr=LOOK)
    return np.asarray(img)[..., :3]


def measure(left, right):
    """Distance in metres for every pixel of the left image, nan where no match was found."""
    # the matcher skips the first MOST columns, so add empty ones and cut them off again
    wide = [cv2.copyMakeBorder(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), 0, 0, MOST, 0, cv2.BORDER_CONSTANT) for i in (left, right)]
    d = matcher.compute(*wide)[:, MOST:] / 16
    d[d > np.arange(d.shape[1])] = 0    # the right camera can't see these
    return np.where(d > 0.5, F * BASELINE / np.maximum(d, 0.5), np.nan)


def colour(depth, far=50):
    """Depth as a picture: red is near, blue is far, black is unknown."""
    near = np.nan_to_num(np.clip(1 - depth / far, 0, 1))
    out = cv2.applyColorMap((near * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out[np.isnan(depth)] = 0
    return out
