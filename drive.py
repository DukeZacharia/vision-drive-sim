"""A simulated car that drives with cameras."""
import logging

import cv2
import numpy as np
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.envs import MetaDriveEnv

from lane import CAM_PITCH, FAR, FOV, H, LANE_WIDTH, NEAR, W, LaneFinder, to_pixel

WHEELBASE = 2.47
REAR_AXLE = 2.2      # metres from the camera back to the rear axle
MAX_STEER = np.radians(40)
CAR_WIDTH = 1.852
COMFORT = 2.5        # sideways acceleration we accept in a bend, m/s2


def make_env(road, seed, traffic=0.0, steps=1500, camera=True):
    logging.disable(logging.WARNING)
    eyes = dict(image_observation=True, norm_pixel=False, stack_size=1, 
                sensors=dict(rgb_camera=(RGBCamera, W, H), side=(RGBCamera, 256, 200)),
                vehicle_config=dict(image_source="rgb_camera")) if camera else {}
    return MetaDriveEnv(dict(
        eyes, use_render=False, log_level=50,
        map=road, traffic_density=traffic, num_scenarios=1, start_seed=seed, horizon=steps,
        random_spawn_lane_index=False, out_of_route_done=True,
    ))


def look_right(env):
    """The second camera. It covers the blind spot next to the car, where others pull in."""
    camera = env.engine.get_sensor("side")
    camera.lens.setFov(70, 57)
    img = camera.perceive(False, env.agent.origin, position=[0.7, 0.8, 1.4], hpr=[-60, -10, 0])
    return np.asarray(img)[..., :3]


def steer_to(finder, speed):
    """Pure pursuit: aim at a point on the lane centre, further ahead when faster."""
    ahead = np.clip(4 + 0.9 * speed, 7, 18)
    x, y = float(finder.centre(ahead)), ahead + REAR_AXLE
    angle = np.arctan(2 * WHEELBASE * x / (x * x + y * y))
    return float(np.clip(-angle / MAX_STEER, -1, 1))


def safe_speed(finder, kmh):
    """Slow down for a bend, before it starts."""
    if abs(finder.bend) < 0.004:
        return kmh
    corner = np.sqrt(COMFORT / abs(finder.bend))
    return min(kmh, 3.6 * np.sqrt(corner ** 2 + 2 * 1.5 * finder.start))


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


def run(road, seed, kmh=30, on_frame=None, driver="opencv", traffic=0.0):
    """Drive one road. The true position is only used for the score.

    driver: "opencv", or the path of a trained network
    """
    student = None
    if driver != "opencv":
        from model import Student
        student = Student(driver)
    env = make_env(road, seed, traffic)
    try:
        obs, _ = env.reset()
        finder, off, lost, metres = LaneFinder(), [], 0, 0.0
        car = env.agent
        start_lane = car.lane_index[2]
        steer = 0.0
        while True:
            img = np.asarray(obs["image"])[..., -1]
            speed = car.speed_km_h / 3.6
            if student:
                steer, gas, path = student.act(img, look_right(env), car.speed_km_h, kmh)
            else:
                # speed and steering are the car's own, like a real speedometer and steering sensor
                turned = speed * 0.1 * np.tan(steer * MAX_STEER) / WHEELBASE
                finder.update(img, speed * 0.1, turned)
                lost += finder.lost > 0
                gas = float(np.clip((safe_speed(finder, kmh) - car.speed_km_h) * 0.08, -0.6, 0.5))
                steer = steer_to(finder, speed)
            obs, _, done, cut, info = env.step([steer, gas])

            lane = car.navigation.current_ref_lanes[start_lane]
            off.append(lane.local_coordinates(car.position)[1])
            metres += car.speed_km_h / 3.6 * 0.1
            if on_frame:
                text = f"{car.speed_km_h:3.0f} km/h   {abs(off[-1]) * 100:3.0f} cm from lane centre"
                on_frame(draw_path(img, path, steer, gas, text) if student else draw(img, finder, text))
            if done or cut:
                break
        off = np.abs(off)
        out = off > (LANE_WIDTH - CAR_WIDTH) / 2  # a wheel is over the line
        end = ("finished" if info["arrive_dest"] else "crashed" if info["crash"] else
               "left the road" if info["out_of_road"] else "out of time" if cut or info.get("max_step") else "other")
        return dict(seed=seed, end=end, finished=end == "finished", metres=round(metres),
                    kmh=round(metres / len(off) / 0.1 * 3.6, 1), mean_cm=round(float(off.mean()) * 100, 1), worst_cm=round(off.max() * 100),
                    out_of_lane_pct=round(float(out.mean()) * 100, 1), lost_pct=round(100 * lost / len(off), 1))
    finally:
        env.close()
