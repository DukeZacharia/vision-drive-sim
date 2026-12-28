"""Record camera images together with what the teacher would do.

The teacher (teacher.py) sees the exact road and traffic. The student only gets
the images. While recording we push the car off its line now and then, so the data also
shows how to recover.

python src/collect.py 0 120               the teacher drives roads 0-119
python src/collect.py 200 60 model.pt     the student drives, the teacher only corrects
"""
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from drive import look_right, make_env
from model import shrink
from teacher import Teacher

ROADS = ["SCS", "SCCS", "CSC", "SCSCS", "CCCS"]
OUT = Path("data")
FIRST_SEED = 1000    # roads 1000-1479, evaluate.py uses 2000-2029 and 3000-3049, so no overlap


def record(job):
    n, weights = job
    seed = FIRST_SEED + n
    if (OUT / f"{seed}.npz").exists():    # already recorded, so a stopped run can carry on
        return 0, False, False
    rng = np.random.default_rng(seed)
    # a mix of empty roads, light traffic and heavy traffic
    env = make_env(ROADS[n % len(ROADS)], seed, traffic=float(rng.choice([0, 0.1, 0.2, 0.2, 0.3])), steps=600)
    try:
        obs, _ = env.reset()
        limit = float(rng.choice([30, 40, 50]))
        teacher = Teacher(env, limit)
        student = None
        if weights:
            from model import Student
            student = Student(weights)
        images, rows, near, push, left = [], [], [], 0.0, 0
        while True:
            img = np.asarray(obs["image"])[..., -1]
            side = look_right(env)
            car = env.agent
            # what the teacher would do right now, this is the answer the network learns
            steer, gas = teacher.act()
            # save the image as JPEG to keep the files small
            images.append(cv2.imencode(".jpg", shrink(img, side), [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
            near += [(len(rows), *n) for n in teacher.near]    # lets us work out new answers later without driving again
            rows.append((car.speed_km_h, limit, steer, gas, *car.position, car.heading_theta))
            # with a student, the student drives and the teacher's answer is only written down
            if student:
                steer, gas, _ = student.act(img, side, car.speed_km_h, limit)
            # no student: sometimes push the wheel for a moment, so we also record how to recover
            elif left == 0 and rng.random() < 0.03:
                push, left = rng.uniform(-0.12, 0.12), int(rng.integers(3, 9))
            if left:
                steer, left = float(np.clip(steer + push, -1, 1)), left - 1
            obs, _, done, cut, info = env.step([steer, gas])
            if done or cut:
                break
        crash = bool(info["crash"] or info["out_of_road"])
        if student or not crash:    # never copy a teacher that crashed
            np.savez(OUT / f"{seed}.part.npz", rows=np.array(rows, np.float64), sizes=[len(i) for i in images], near=np.array(near, np.float32),
                     jpg=np.concatenate([i.ravel() for i in images]))
            (OUT / f"{seed}.part.npz").rename(OUT / f"{seed}.npz")
        return len(rows), bool(info["arrive_dest"]), crash
    finally:
        env.close()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    first, count = int(sys.argv[1]), int(sys.argv[2])
    weights = sys.argv[3] if len(sys.argv) > 3 else None
    t = time.time()
    # three simulators at the same time
    with get_context("spawn").Pool(3, maxtasksperchild=1) as pool:
        got = pool.map(record, [(n, weights) for n in range(first, first + count)], chunksize=1)
    print(f"{sum(g[0] for g in got)} images from {len(got)} roads in {time.time() - t:.0f} s,",
          f"reached the end {sum(g[1] for g in got)}, left the road or crashed {sum(g[2] for g in got)}, rest ran out of time")
