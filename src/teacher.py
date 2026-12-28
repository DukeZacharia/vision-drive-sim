"""The driver the network learns from.

It is MetaDrive's IDM driver with one thing added: it watches the lane next to it. The plain
IDM driver only reacts to a car once that car is in its own lane, which is too late when a
slow car pulls out right in front of it. This one brakes when a car starts to move over, and
it never stays right next to a moving car. It has to be careful enough to stay safe when
the network copies it a bit late and a bit too gently. The teacher reads exact positions from the
simulator. The network never gets those, only the camera image.
"""
import numpy as np
from metadrive.component.vehicle.base_vehicle import BaseVehicle
from metadrive.policy.idm_policy import IDMPolicy

LOOK = 3.0          # seconds we look ahead for a car moving over
PASS = 8 / 3.6      # how much faster than a slow neighbour we dare to pass, m/s
BEHIND = 2.0        # metres we stay behind a moving car in the next lane
BRAKE = 2.0         # gentle braking, so it still works when the network copies it a bit late


class Teacher:
    def __init__(self, env, kmh):
        self.env, self.limit = env, kmh / 3.6
        # MetaDrive's own driver does the steering and follows the car in front
        self.idm = IDMPolicy(env.agent, env.current_seed)
        self.idm.enable_lane_change = False
        self.idm.NORMAL_SPEED = self.idm.target_speed = float(kmh)

    def act(self):
        steer, gas = self.idm.act()
        # our addition: go slower if a neighbour could be a danger
        want = self.safe_speed()
        if want < self.limit:
            gas = min(gas, (want - self.env.agent.speed_km_h / 3.6) * 0.4)
        return float(np.clip(steer, -1, 1)), float(np.clip(gas, -1, 1))

    def safe_speed(self):
        car = self.env.agent
        lane = car.lane
        s0, lat0 = lane.local_coordinates(car.position)
        mine = car.speed_km_h / 3.6
        best = self.limit
        self.near = []
        # look at every other vehicle within 40 m
        for o in self.env.engine.get_objects(lambda o: isinstance(o, BaseVehicle)).values():
            if o is car or np.hypot(*(np.array(o.position) - car.position)) > 40:
                continue
            # its place along the lane and across it, compared with us
            s, lat = lane.local_coordinates(o.position)
            ahead, side = s - s0, lat - lat0
            v = o.speed_km_h / 3.6
            # which way it points compared with the lane
            turn = np.arctan2(np.sin(o.heading_theta - lane.heading_theta_at(s)), np.cos(o.heading_theta - lane.heading_theta_at(s)))
            self.near.append((ahead, side, v, turn, o.LENGTH, o.WIDTH))
            # free space between the bumpers
            gap = ahead - (o.LENGTH + car.LENGTH) / 2
            # more than one lane away or well behind us: ignore
            if abs(side) > 5.5 or ahead < -6:
                continue
            # free space sideways
            room = abs(side) - (o.WIDTH + car.WIDTH) / 2
            # local_coordinates: positive is right on these roads, a positive turn is to the left
            closing = np.sin(turn) * np.sign(side) * max(v, 2.5)
            # will it be in our lane within 3 seconds?
            moving_in = closing > 0.1 and room - closing * LOOK < 0.3
            if ahead < -1:
                # behind our middle: only matters if it is overtaking us and moving in, then let it go first
                if moving_in and room > 0 and v > mine:
                    best = min(best, max(0, mine - 2))
            elif room < 0.2 or moving_in:    # in our way, or about to be
                best = min(best, np.sqrt((gap - 4) * 2 * BRAKE + (v * np.cos(turn)) ** 2) if gap > 4 else max(0, min(v - 1.5, gap)))
            elif v > 0.5 and ahead > 0.5:    # do not drive right next to a moving car: hang back
                best = min(best, np.sqrt(v ** 2 + (gap - BEHIND) * 2 * BRAKE) if gap > BEHIND else max(0, v - 1.5))
            else:                                       # let it drop behind us, but do not rush past
                best = min(best, np.sqrt((v + PASS) ** 2 + max(0, gap - 2) * 2 * BRAKE))
        return best
