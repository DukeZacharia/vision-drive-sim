"""A small network: camera images and speed in, steering, gas and planned path out."""
from collections import deque

import cv2
import numpy as np
import torch
from torch import nn

SKY = 110           # rows cut off at the top, only sky there
FRONT, SIDE = (256, 100), (128, 100)
BACK = 3            # the network also gets the images from 0.3 s ago, they show how the others move
STEPS = (5, 10, 15, 20)    # planned path: where the car will be in 0.5, 1, 1.5 and 2 s


def shrink(front, side):
    """Both cameras next to each other in one small image."""
    return np.hstack([cv2.resize(front[SKY:], FRONT, interpolation=cv2.INTER_AREA), cv2.resize(side, SIDE, interpolation=cv2.INTER_AREA)])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        # one layer: small filters slide over the image, step s makes it smaller
        def block(a, b, k, s):
            return nn.Sequential(nn.Conv2d(a, b, k, s, k // 2), nn.BatchNorm2d(b), nn.ReLU())
        # the eyes: 6 channels in (2 images x 3 colours), 160 numbers out
        self.see = nn.Sequential(block(6, 24, 5, 2), block(24, 36, 5, 2), block(36, 48, 3, 2), block(48, 64, 3, 2),
                                 block(64, 64, 3, 1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64 * 7 * 24, 160), nn.ReLU())
        # the decision: those 160 numbers + speed + limit in, steer, gas and 4 path points out
        self.decide = nn.Sequential(nn.Linear(162, 96), nn.ReLU(), nn.Linear(96, 2 + 2 * len(STEPS)))

    def forward(self, image, speed):
        """image: uint8 N x 100 x 384 x 6 (now, 0.3 s ago), speed: N x 2 (km/h now, km/h allowed)"""
        # pixels 0..255 become -1..1, which is easier to learn from
        x = self.see(image.permute(0, 3, 1, 2).float() / 127.5 - 1)
        out = self.decide(torch.cat([x, speed / 50], 1))
        return out[:, :2], out[:, 2:]    # (steer * 10, gas), path / 10


class Student:
    def __init__(self, weights):
        # one thread each, because we run several simulators at once
        torch.set_num_threads(1)
        self.net = Net()
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        # driving mode, no learning
        self.net.eval()
        # remembers the last few images
        self.last = deque(maxlen=BACK + 1)

    def act(self, front, side, kmh, limit):
        self.last.append(shrink(front, side))
        # the image from now and the one from 0.3 s ago
        both = np.concatenate([self.last[-1], self.last[0]], 2)
        with torch.no_grad():
            do, path = self.net(torch.from_numpy(both)[None], torch.tensor([[kmh, limit]], dtype=torch.float32))
        # steer was trained 10 times bigger, so divide it back
        steer, gas = do[0].tolist()
        return float(np.clip(steer / 10, -1, 1)), float(np.clip(gas, -1, 1)), path[0].numpy().reshape(-1, 2) * 10
