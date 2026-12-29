"""How exact is the stereo distance? Compare it with the simulator's true distance.

The trained network drives practice roads with traffic, and we measure on the way.

python src/check_depth.py
"""
from multiprocessing import get_context

import cv2
import numpy as np
import pandas as pd
from metadrive.component.sensors.depth_camera import DepthCamera
from metadrive.component.vehicle.base_vehicle import BaseVehicle

import drive
import stereo
from lane import F, H, W
from model import Student

ROADS = ["SCS", "SCCS", "CSC", "SCSCS", "CCCS"]
BANDS = [0, 10, 20, 30, 40, 60]


def true_depth(env):
    cam = env.engine.get_sensor("depth")
    cam.lens.setFov(env.engine.get_sensor("rgb_camera").lens.getFov())
    d = cam.perceive(True, env.agent.origin, position=stereo.MOUNT, hpr=stereo.LOOK)[..., 0]
    n, f = cam.lens.getNear(), cam.lens.getFar()
    return 2 * n * f / ((f + n) - (2 * d - 1) * (f - n))


def car_pixels(env, z):
    """Which vehicle is on each pixel, 0 for none. Uses the true depth and the true positions."""
    me, p = env.agent, np.radians(-stereo.LOOK[1])
    v, u = np.mgrid[:H, :W]
    right, down = (u - W / 2) / F * z, (v - H / 2) / F * z
    ahead = z * np.cos(p) - down * np.sin(p) + stereo.MOUNT[1]
    c, s = np.cos(me.heading_theta), np.sin(me.heading_theta)
    x = me.position[0] + ahead * c + right * s
    y = me.position[1] + ahead * s - right * c
    height = stereo.MOUNT[2] - z * np.sin(p) - down * np.cos(p)    # above the car's own origin
    ids = np.zeros((H, W), int)
    others = [o for o in env.engine.get_objects(lambda o: isinstance(o, BaseVehicle)).values() if o is not me]
    for k, o in enumerate(others, 1):
        dx, dy, a = x - o.position[0], y - o.position[1], o.heading_theta
        inside = (abs(dx * np.cos(a) + dy * np.sin(a)) < o.LENGTH / 2 + 0.1) & (abs(dy * np.cos(a) - dx * np.sin(a)) < o.WIDTH / 2 + 0.1)
        ids[inside & (height > 0)] = k
    return ids


def one(job):
    road, seed = job
    env = drive.make_env(road, seed, 0.2)
    stereo.add_cameras(env)
    env.config["sensors"]["depth"] = (DepthCamera, W, H)
    rows = []
    try:
        obs, _ = env.reset()
        student, car = Student("model.pt"), env.agent
        for step in range(1500):
            img = np.asarray(obs["image"])[..., -1]
            if step % 10 == 0:
                z, m = true_depth(env), stereo.measure(*stereo.look(env))
                ids = car_pixels(env, z)
                base = dict(seed=seed, step=step)
                road_only = (ids == 0) & np.isfinite(m)
                for lo, hi in zip(BANDS, BANDS[1:]):
                    ok = road_only & (z >= lo) & (z < hi)
                    if ok.sum() > 200:
                        rows.append(dict(base, what="road and rest", true_m=np.median(z[ok]), error_m=np.median(np.abs(m - z)[ok])))
                for k in range(1, ids.max() + 1):
                    part = ids == k
                    t = np.median(z[part]) if part.sum() >= 60 else 99    # smaller ones are not worth measuring
                    if t > BANDS[-1]:
                        continue
                    # partly hidden: something nearer touches its outline
                    ring = (cv2.dilate(part.astype(np.uint8), np.ones((9, 9))) > 0) & ~part
                    hidden = ((ids[ring] > 0) & (z[ring] < t - 2)).mean() > 0.1
                    row = dict(base, what="car, partly hidden" if hidden else "car", true_m=t)
                    ok = part & np.isfinite(m)
                    if ok.sum() > 20:
                        # above 0: we think it is further away than it is
                        row.update(error_m=np.median(m[ok]) - np.median(z[ok]), nearest_m=np.percentile(m[ok], 20) - np.percentile(z[part], 20))
                    rows.append(row)
            steer, gas, _ = student.act(img, drive.look_right(env), car.speed_km_h, 40)
            obs, _, done, cut, _ = env.step([steer, gas])
            if done or cut:
                break
    finally:
        env.close()
    return rows


if __name__ == "__main__":
    with get_context("spawn").Pool(3, maxtasksperchild=1) as pool:
        got = pool.map(one, [(ROADS[i % 5], 2000 + i) for i in range(30)], chunksize=1)
    df = pd.DataFrame(sum(got, []))
    df.round(3).to_csv("results/depth.csv", index=False)
    df["distance"] = pd.cut(df.true_m, BANDS)
    df["off"] = df.error_m.abs()
    print(df.groupby(["what", "distance"], observed=True).agg(
        seen=("true_m", "size"), typical_m=("off", "median"), within_95pct_m=("off", lambda e: e.quantile(0.95)),
        too_near=("error_m", lambda e: (e < -1).sum()), too_far=("error_m", lambda e: (e > 1).sum()),
        nearest_too_far=("nearest_m", lambda e: (e > 1).sum()), nothing=("error_m", lambda e: e.isna().sum())).round(2).to_string())
