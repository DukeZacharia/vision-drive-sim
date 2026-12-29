"""A simulated car that drives with cameras."""
import logging

import numpy as np
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.envs import MetaDriveEnv

import stereo
from draw import CAR_WIDTH, draw, draw_path
from lane import H, LANE_WIDTH, W, LaneFinder
from obstacles import Watch, covered

WHEELBASE = 2.47
REAR_AXLE = 2.2      # metres from the camera back to the rear axle
MAX_STEER = np.radians(40)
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


def run(road, seed, kmh=30, on_frame=None, driver="opencv", traffic=0.0):
    """Drive one road. The true position is only used for the score.

    driver: "opencv", "stereo" (OpenCV that also sees cars), or the path of a trained network
    """
    student = watch = None
    if driver not in ("opencv", "stereo"):
        from model import Student
        student = Student(driver)
    env = make_env(road, seed, traffic)
    if driver == "stereo":
        watch = Watch()
        stereo.add_cameras(env)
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
                depth = stereo.measure(*stereo.look(env)) if watch else None
                finder.update(img, speed * 0.1, turned, covered(depth) if watch else None)
                lost += finder.lost > 0
                want = safe_speed(finder, kmh)
                gas = float(np.clip((want - car.speed_km_h) * 0.08, -0.6, 0.5))
                if watch:
                    watch.update(depth, finder)
                    safe = 3.6 * watch.safe_speed(speed)
                    if safe < want:    # brake harder for cars than for bends
                        gas = float(np.clip((safe - car.speed_km_h) * 0.11, -1, 0.5))
                steer = steer_to(finder, speed)
            obs, _, done, cut, info = env.step([steer, gas])

            lane = car.navigation.current_ref_lanes[start_lane]
            off.append(lane.local_coordinates(car.position)[1])
            metres += car.speed_km_h / 3.6 * 0.1
            if on_frame:
                text = f"{car.speed_km_h:3.0f} km/h   {abs(off[-1]) * 100:3.0f} cm from lane centre"
                seen = dict(depth=depth, finder=finder, gas=gas) if watch else None
                on_frame(draw_path(img, path, steer, gas, text) if student else draw(img, finder, text), seen)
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
