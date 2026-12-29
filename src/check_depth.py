"""How exact is the stereo distance? Compare it with the simulator's true distance.

The trained network drives practice roads with traffic, and we measure on the way.

python src/check_depth.py
"""
from multiprocessing import get_context

import numpy as np
import pandas as pd
from metadrive.component.sensors.depth_camera import DepthCamera
from metadrive.component.sensors.rgb_camera import RGBCamera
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
    env.config["sensors"]["right"] = (RGBCamera, W, H)
    env.config["sensors"]["depth"] = (DepthCamera, W, H)
    rows = []
    try:
        obs, _ = env.reset()
        student, car = Student("model.pt"), env.agent
        for step in range(1500):
            left = np.asarray(obs["image"])[..., -1]
            if step % 10 == 0:
                z, m = true_depth(env), stereo.measure(left, stereo.second_image(env))
                ids = car_pixels(env, z)
                base = dict(seed=seed, step=step)
                for lo, hi in zip(BANDS, BANDS[1:]):
                    part = (ids == 0) & (z >= lo) & (z < hi)
                    ok = part & np.isfinite(m)
                    if ok.sum() > 200:
                        rows.append(dict(base, what="road and rest", true_m=np.median(z[ok]), error_m=np.median(np.abs(m - z)[ok]), found=ok.sum() / part.sum()))
                for k in range(1, ids.max() + 1):
                    part = ids == k
                    if part.sum() < 60:    # too small to be worth measuring
                        continue
                    ok = part & np.isfinite(m)
                    t = np.median(z[part])
                    if t < BANDS[-1]:
                        rows.append(dict(base, what="cars", true_m=t, found=ok.sum() / part.sum(),
                                         error_m=abs(np.median(m[ok]) - np.median(z[ok])) if ok.sum() > 20 else np.nan))
            steer, gas, _ = student.act(left, drive.look_right(env), car.speed_km_h, 40)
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
    print(df.groupby(["what", "distance"], observed=True).agg(
        seen=("true_m", "size"), typical_error_m=("error_m", "median"), worst_5pct_m=("error_m", lambda e: e.quantile(0.95)),
        missed=("error_m", lambda e: e.isna().sum()), found_pct=("found", lambda f: 100 * f.mean())).round(2).to_string())
