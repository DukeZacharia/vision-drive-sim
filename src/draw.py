"""Draw what the drivers see and plan on the camera image."""
import cv2
import numpy as np

from lane import FAR, LANE_WIDTH, NEAR, W, to_pixel

CAR_WIDTH = 1.852


def draw(img, finder, text):
    out = img.copy()
    y = np.linspace(NEAR + 0.5, FAR, 25)
    mid = finder.centre(y)
    edges = [np.stack(to_pixel(mid + s * LANE_WIDTH / 2, y), 1) for s in (-1, 1)]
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
    order = np.argsort(pts[:, 1])
    x = np.interp(y, pts[order, 1], pts[order, 0])
    if pts[-1, 1] > NEAR + 1:
        edges = [np.stack(to_pixel(x + s * CAR_WIDTH / 2, y), 1) for s in (-1, 1)]
        fill = out.copy()
        cv2.fillPoly(fill, [np.vstack([edges[0], edges[1][::-1]]).astype(np.int32)], (230, 140, 40))
        out = cv2.addWeighted(fill, 0.5, out, 0.5, 0)
    cv2.rectangle(out, (0, 0), (W, 26), (30, 30, 30), -1)
    cv2.putText(out, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for name, value, top, colour in (("steer", -steer * 3, 306, (230, 140, 40)),
                                     ("gas" if gas >= 0 else "brake", gas, 330, (60, 200, 60) if gas >= 0 else (50, 50, 230))):
        cv2.rectangle(out, (8, top), (210, top + 20), (30, 30, 30), -1)
        cv2.putText(out, name, (12, top + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        end = 135 + int(70 * np.clip(value, -1, 1))
        cv2.rectangle(out, (min(135, end), top + 5), (max(135, end), top + 15), colour, -1)
        cv2.line(out, (135, top + 2), (135, top + 18), (255, 255, 255), 1)
    return out


def draw_boxes(img, boxes, metres):
    """What YOLO sees, with the stereo distance."""
    for (kind, _, x, y, w, h), z in zip(boxes, metres):
        near = z is not None and z < 15
        colour = (60, 60, 235) if near else (235, 170, 40)
        x, y, w, h = map(int, (x, y, w, h))
        text = kind if z is None else f"{kind} {z:.0f} m"
        cv2.rectangle(img, (x, y), (x + w, y + h), colour, 2)
        wide = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
        x = min(x, W - wide - 6)
        cv2.rectangle(img, (x, y - 15), (x + wide + 6, y), colour, -1)
        cv2.putText(img, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_above(points, finder, size, far=45):
    """The road from above: the lane and everything that stands up from it."""
    w, h = size
    out = np.full((h, w, 3), 35, np.uint8)
    scale = (h - 60) / far
    def spot(x, y):
        return np.stack([w / 2 + np.asarray(x) * scale, h - 45 - np.asarray(y) * scale], -1).astype(np.int32)
    for m in range(10, far, 10):
        cv2.line(out, tuple(spot(-30, m)), tuple(spot(30, m)), (60, 60, 60), 1)
        cv2.putText(out, f"{m} m", (8, int(spot(0, m)[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 130, 130), 1, cv2.LINE_AA)
    y = np.linspace(0, FAR, 25)
    for s in (-1, 1):
        cv2.polylines(out, [spot(finder.centre(y) + s * LANE_WIDTH / 2, y)], False, (60, 230, 60), 2, cv2.LINE_AA)
    x, y = points
    near = np.abs(x - finder.centre(y)) < 1.35
    for which, colour in ((~near, (235, 170, 40)), (near, (60, 60, 235))):
        for q in spot(x[which], y[which])[::3]:
            cv2.circle(out, tuple(q.tolist()), 1, colour, -1)
    a, b = spot(-CAR_WIDTH / 2, 1.5), spot(CAR_WIDTH / 2, -3)
    cv2.rectangle(out, tuple(a.tolist()), tuple(b.tolist()), (40, 40, 200), -1)
    return out
