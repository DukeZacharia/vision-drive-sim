"""Record a drive: the car from behind on the left, what its camera sees on the right.

python src/make_video.py SCS 5 40                   OpenCV driver, empty road
python src/make_video.py SCS 5 40 model.pt 0.2      trained network, with traffic
"""
import subprocess
import sys

import cv2
import numpy as np
from metadrive.component.sensors.rgb_camera import RGBCamera

import drive

road, seed, kmh = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
driver = sys.argv[4] if len(sys.argv) > 4 else "opencv"
traffic = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
W, H = drive.W, drive.H
envs, frames = [], []
make = drive.make_env


# add one more camera behind the car, only for the video
def make_with_chase(*args, **kwargs):
    env = make(*args, **kwargs)
    env.config["sensors"]["chase"] = (RGBCamera, W, H)
    envs.append(env)
    return env


# called at every step: put both pictures next to each other
def record(camera_view):
    env = envs[0]
    chase = env.engine.get_sensor("chase").perceive(
        False, env.agent.origin, position=[0, -9, 4], hpr=[0, -14, 0])
    chase = np.asarray(chase)[..., :3].copy()
    cv2.rectangle(chase, (0, 0), (W, 26), (30, 30, 30), -1)
    cv2.putText(chase, "from behind", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    frames.append(np.hstack([chase, camera_view]))


# drive.py now uses our version with the extra camera
drive.make_env = make_with_chase
print(drive.run(road, seed, kmh, record, driver, traffic))
name = "opencv" if driver == "opencv" else "network"
out = f"out/{name}_{road}_{seed}_{kmh}kmh_traffic{traffic:g}.mp4"
# send the pictures to ffmpeg, which writes the mp4
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * W}x{H}",
                       "-r", "10", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out], stdin=subprocess.PIPE)
for f in frames:
    ff.stdin.write(f.tobytes())
ff.stdin.close()
ff.wait()
cv2.imwrite(out.replace(".mp4", ".png"), np.vstack([frames[int(i)] for i in np.linspace(len(frames) // 4, len(frames) - 1, 4)]))
print(out, len(frames), "frames")
