"""Record a drive: the car from behind on the left, what its camera sees on the right.

python src/make_video.py SCS 5 40                   OpenCV driver, empty road
python src/make_video.py SCS 5 40 model.pt 0.2      trained network, with traffic
python src/make_video.py SCS 5 40 stereo 0.2        OpenCV with two cameras, with YOLO labels, distances and a view from above
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from metadrive.component.sensors.rgb_camera import RGBCamera

import drive
from detect import MODEL, Detector, distances
from draw import draw_above, draw_boxes
from obstacles import height, standing
from stereo import colour

road, seed, kmh = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
driver = sys.argv[4] if len(sys.argv) > 4 else "opencv"
traffic = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
W, H = drive.W, drive.H
envs, frames = [], []
detector = Detector() if driver == "stereo" and Path(MODEL).exists() else None    # no labels without the YOLO model
make = drive.make_env


def make_with_chase(*args, **kwargs):
    env = make(*args, **kwargs)
    env.config["sensors"]["chase"] = (RGBCamera, W, H)
    envs.append(env)
    return env


def title(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (30, 30, 30), -1)
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def record(camera_view, seen):
    env = envs[0]
    chase = env.engine.get_sensor("chase").perceive(
        False, env.agent.origin, position=[0, -9, 4], hpr=[0, -14, 0])
    chase = np.asarray(chase)[..., :3].copy()
    top = np.hstack([title(chase, "from behind"), camera_view])
    if seen:
        depth = seen["depth"]
        plain = np.asarray(env.engine.get_sensor("rgb_camera").perceive(False))[..., :3]
        boxes = detector.find(plain) if detector else []
        draw_boxes(top[:, W:], boxes, distances(boxes, depth, height(depth)))
        if seen["gas"] < -0.05:
            cv2.putText(top, "BRAKING", (2 * W - 90, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255), 2, cv2.LINE_AA)
        top = np.vstack([top, np.hstack([title(colour(depth), "stereo distance: red is near, blue is far"),
                                         title(draw_above(standing(depth), seen["finder"], (W, H)), "from above: red is in our way")])])
    frames.append(top)


drive.make_env = make_with_chase
print(drive.run(road, seed, kmh, record, driver, traffic))
name = driver if driver in ("opencv", "stereo") else "network"
out = f"out/{name}_{road}_{seed}_{kmh}kmh_traffic{traffic:g}.mp4"
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * W}x{frames[0].shape[0]}",
                       "-r", "10", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out], stdin=subprocess.PIPE)
for f in frames:
    ff.stdin.write(f.tobytes())
ff.stdin.close()
ff.wait()
cv2.imwrite(out.replace(".mp4", ".png"), np.vstack([frames[int(i)] for i in np.linspace(len(frames) // 4, len(frames) - 1, 4)]))
print(out, len(frames), "frames")
