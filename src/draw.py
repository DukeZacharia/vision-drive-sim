"""Draw what the drivers see and plan on the camera image."""
import cv2
import numpy as np

from lane import FAR, LANE_WIDTH, NEAR, W, to_pixel

CAR_WIDTH = 1.852


def draw(img, finder, text):
    out = img.copy()
    y = np.linspace(NEAR + 0.5, FAR, 25)
    # lane centre at 25 distances, then both edges half a lane to each side
    mid = finder.centre(y)
    edges = [np.stack(to_pixel(mid + s * LANE_WIDTH / 2, y), 1) for s in (-1, 1)]
    # colour the lane green, see-through
    fill = out.copy()
    cv2.fillPoly(fill, [np.vstack([edges[0], edges[1][::-1]]).astype(np.int32)], (90, 200, 60))
    out = cv2.addWeighted(fill, 0.35, out, 0.65, 0)
    for e in edges:
        cv2.polylines(out, [e.astype(np.int32)], False, (60, 230, 60), 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (W, 26), (30, 30, 30), -1)
    cv2.putText(out, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def draw_path(img, path, steer, gas, text):
    """The path the network plans for the next 2 seconds, with its steering and pedals."""
    out = img.copy()
    # the path starts at the middle of the car, the camera sits 0.8 m in front of it
    pts = np.vstack([[0, 0], path]) - [0, 0.8]
    y = np.linspace(NEAR, max(NEAR + 0.1, pts[-1, 1]), 25)
    # draw a smooth strip through the planned points
    order = np.argsort(pts[:, 1])
    x = np.interp(y, pts[order, 1], pts[order, 0])
    if pts[-1, 1] > NEAR + 1:
        edges = [np.stack(to_pixel(x + s * CAR_WIDTH / 2, y), 1) for s in (-1, 1)]
        fill = out.copy()
        cv2.fillPoly(fill, [np.vstack([edges[0], edges[1][::-1]]).astype(np.int32)], (230, 140, 40))
        out = cv2.addWeighted(fill, 0.5, out, 0.5, 0)
    cv2.rectangle(out, (0, 0), (W, 26), (30, 30, 30), -1)
    cv2.putText(out, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    # the two bars at the bottom left: steering and gas or brake
    for name, value, top, colour in (("steer", -steer * 3, 306, (230, 140, 40)),
                                     ("gas" if gas >= 0 else "brake", gas, 330, (60, 200, 60) if gas >= 0 else (50, 50, 230))):
        cv2.rectangle(out, (8, top), (210, top + 20), (30, 30, 30), -1)
        cv2.putText(out, name, (12, top + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        end = 135 + int(70 * np.clip(value, -1, 1))
        cv2.rectangle(out, (min(135, end), top + 5), (max(135, end), top + 15), colour, -1)
        cv2.line(out, (135, top + 2), (135, top + 18), (255, 255, 255), 1)
    return out
