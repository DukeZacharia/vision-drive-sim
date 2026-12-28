"""A simulated car that drives with cameras."""
import logging

import numpy as np
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.envs import MetaDriveEnv

from draw import CAR_WIDTH, draw, draw_path
from lane import H, LANE_WIDTH, W, LaneFinder

# size of the simulated car, in metres
WHEELBASE = 2.47
REAR_AXLE = 2.2      # metres from the camera back to the rear axle
# the front wheels turn at most 40 degrees, steer = 1 means all the way
MAX_STEER = np.radians(40)
COMFORT = 2.5        # sideways acceleration we accept in a bend, m/s2


def make_env(road, seed, traffic=0.0, steps=1500, camera=True):
    # hide the simulator's own messages
    logging.disable(logging.WARNING)
    # two cameras: the front one (rgb_camera) and one on the right side
    eyes = dict(image_observation=True, norm_pixel=False, stack_size=1,
                sensors=dict(rgb_camera=(RGBCamera, W, H), side=(RGBCamera, 256, 200)),
                vehicle_config=dict(image_source="rgb_camera")) if camera else {}
    return MetaDriveEnv(dict(
        eyes, use_render=False, log_level=50,
        # road is a code like SCS (S = straight, C = curve), seed picks the exact shape
        map=road, traffic_density=traffic, num_scenarios=1, start_seed=seed, horizon=steps,
        # always start in the same lane, and stop the drive if the car leaves the road
        random_spawn_lane_index=False, out_of_route_done=True,
    ))


def look_right(env):
    """The second camera. It covers the blind spot next to the car, where others pull in."""
    camera = env.engine.get_sensor("side")
    # how wide the camera sees, in degrees (sideways, up and down)
    camera.lens.setFov(70, 57)
    # mounted 1.4 m high, turned 60 degrees to the right and 10 down
    img = camera.perceive(False, env.agent.origin, position=[0.7, 0.8, 1.4], hpr=[-60, -10, 0])
    return np.asarray(img)[..., :3]


def steer_to(finder, speed):
    """Pure pursuit: aim at a point on the lane centre, further ahead when faster."""
    # how far ahead to aim: between 7 and 18 metres
    ahead = np.clip(4 + 0.9 * speed, 7, 18)
    # the point to aim at, measured from the rear axle
    x, y = float(finder.centre(ahead)), ahead + REAR_AXLE
    # wheel angle that drives a circle through that point
    angle = np.arctan(2 * WHEELBASE * x / (x * x + y * y))
    # x is positive to the right but steer is positive to the left, so flip the sign
    return float(np.clip(-angle / MAX_STEER, -1, 1))


def safe_speed(finder, kmh):
    """Slow down for a bend, before it starts."""
    # almost straight: no need to slow down
    if abs(finder.bend) < 0.004:
        return kmh
    # fastest comfortable speed in this bend
    corner = np.sqrt(COMFORT / abs(finder.bend))
    # we may go faster now if there is still room to brake before the bend
    return min(kmh, 3.6 * np.sqrt(corner ** 2 + 2 * 1.5 * finder.start))


def run(road, seed, kmh=30, on_frame=None, driver="opencv", traffic=0.0):
    """Drive one road. The true position is only used for the score.

    driver: "opencv", or the path of a trained network
    """
    # pick the driver: the network if we got a weights file, else OpenCV
    student = None
    if driver != "opencv":
        from model import Student
        student = Student(driver)
    env = make_env(road, seed, traffic)
    try:
        obs, _ = env.reset()
        # off = distance from the lane centre at every step, used for the score
        finder, off, lost, metres = LaneFinder(), [], 0, 0.0
        car = env.agent
        start_lane = car.lane_index[2]
        steer = 0.0
        # one round of this loop is 0.1 seconds of driving
        while True:
            # 1. look: get the front camera image
            img = np.asarray(obs["image"])[..., -1]
            speed = car.speed_km_h / 3.6
            # 2. decide: images in, steering and gas out
            if student:
                steer, gas, path = student.act(img, look_right(env), car.speed_km_h, kmh)
            else:
                # speed and steering are the car's own, like a real speedometer and steering sensor
                turned = speed * 0.1 * np.tan(steer * MAX_STEER) / WHEELBASE
                # find the lane in this image, starting from where we expect it
                finder.update(img, speed * 0.1, turned)
                lost += finder.lost > 0
                # too slow: gas. Too fast: brake
                gas = float(np.clip((safe_speed(finder, kmh) - car.speed_km_h) * 0.08, -0.6, 0.5))
                steer = steer_to(finder, speed)
            # 3. act: send steering and gas to the car, the simulator moves 0.1 s
            obs, _, done, cut, info = env.step([steer, gas])

            # 4. score: here we use the true position, the driver never sees it
            lane = car.navigation.current_ref_lanes[start_lane]
            off.append(lane.local_coordinates(car.position)[1])
            metres += car.speed_km_h / 3.6 * 0.1
            # only when making a video
            if on_frame:
                text = f"{car.speed_km_h:3.0f} km/h   {abs(off[-1]) * 100:3.0f} cm from lane centre"
                on_frame(draw_path(img, path, steer, gas, text) if student else draw(img, finder, text))
            # finished, crashed, off the road or out of time
            if done or cut:
                break
        off = np.abs(off)
        out = off > (LANE_WIDTH - CAR_WIDTH) / 2  # a wheel is over the line
        # turn the simulator's flags into one word
        end = ("finished" if info["arrive_dest"] else "crashed" if info["crash"] else
               "left the road" if info["out_of_road"] else "out of time" if cut or info.get("max_step") else "other")
        return dict(seed=seed, end=end, finished=end == "finished", metres=round(metres),
                    kmh=round(metres / len(off) / 0.1 * 3.6, 1), mean_cm=round(float(off.mean()) * 100, 1), worst_cm=round(off.max() * 100),
                    out_of_lane_pct=round(float(out.mean()) * 100, 1), lost_pct=round(100 * lost / len(off), 1))
    finally:
        env.close()
