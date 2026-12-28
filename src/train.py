"""Train the network on the recorded drives.

python src/train.py model.pt 12              from scratch
python src/train.py model.pt 12 old.pt       starting from an earlier version
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from model import BACK, STEPS, Net

out, epochs = sys.argv[1], int(sys.argv[2])
torch.manual_seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"


# read the drives: X images, B image from before, S speed, A teacher's answer, P real path, M which path points exist
def load(files):
    X, B, S, A, P, M = [], [], [], [], [], []
    for f in files:
        d = np.load(f)
        r, ends = d["rows"], np.cumsum(d["sizes"])
        B.append(len(X) + np.maximum(np.arange(len(r)) - BACK, 0))    # the image from 0.3 s before
        X += np.split(d["jpg"], ends[:-1])    # stay compressed, all images unpacked would need several GB
        n = len(r)
        S.append(r[:, :2])
        A.append(np.stack([r[:, 2] * 10, r[:, 3]], 1))
        # where was the car 0.5, 1, 1.5 and 2 s later? That is the path to learn
        ahead = np.arange(n)[:, None] + np.array(STEPS)
        move = r[np.minimum(ahead, n - 1), 4:6] - r[:, None, 4:6]
        # turn it so it is seen from the car, not from the map
        c, s = np.cos(r[:, 6])[:, None], np.sin(r[:, 6])[:, None]
        # x to the right, y ahead, in units of 10 m
        P.append(np.stack([move[..., 0] * s - move[..., 1] * c, move[..., 0] * c + move[..., 1] * s], -1).reshape(n, -1) / 10)
        M.append(np.repeat(ahead < n, 2, axis=1))
    t = lambda a: torch.from_numpy(np.concatenate(a).astype(np.float32))
    return (X, np.concatenate(B)), t(S), t(A), t(P), t(M)


threads = ThreadPoolExecutor(4)


def pick(data, idx):
    X, before = data[0]
    images = threads.map(lambda i: np.concatenate([cv2.imdecode(X[j], cv2.IMREAD_COLOR) for j in (i, before[i])], 2), idx.tolist())
    return [torch.from_numpy(np.stack(list(images))).to(dev)] + [d[idx].to(dev) for d in data[1:]]


files = sorted(Path("data").glob("????.npz"))
# every tenth road
held = files[::10]    # whole roads the network never trains on
train, val = load([f for f in files if f not in held]), load(held)
print(f"{len(train[1])} training images, {len(val[1])} to check on, {dev}", flush=True)

net = Net().to(dev)
if len(sys.argv) > 3:
    net.load_state_dict(torch.load(sys.argv[3], map_location=dev, weights_only=True))
# learn from 256 images at a time
batch = 256
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(train[1]) // batch))
weigh = torch.tensor([1.0, 2.0], device=dev)    # braking in time matters most
# the error we want to make small, it does not overreact to single bad values
huber = torch.nn.SmoothL1Loss(reduction="none")
t0 = time.time()
for e in range(epochs):
    net.train()
    # all images in a random order
    for idx in torch.randperm(len(train[1]))[: len(train[1]) // batch * batch].split(batch):
        x, s, a, p, m = pick(train, idx)
        # make images a bit darker or lighter, so brightness does not matter
        light = torch.empty(len(idx), 1, 1, 1, device=dev).uniform_(0.8, 1.2)
        x = (x.float() * light).clamp(0, 255)
        do, path = net(x, s)
        # how wrong were steering, gas and path?
        loss = (huber(do, a) * weigh).mean() + (huber(path, p) * m).mean()
        # change the network a little so it is less wrong next time
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    # check on the roads it never trained on
    net.eval()
    with torch.no_grad():
        err = torch.cat([torch.cat([(do - a).abs(), ((path - p).abs() * m)], 1).cpu() for idx in torch.arange(len(val[1])).split(128)
                         for x, s, a, p, m in [pick(val, idx)] for do, path in [net(x, s)]]).mean(0)
    print(f"round {e + 1}: steering off by {err[0] / 10:.4f}, gas off by {err[1]:.3f}, path off by {err[2:].mean() * 10:.2f} m, {time.time() - t0:.0f} s", flush=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out + ".part")
Path(out + ".part").rename(out)    # only a finished training gets the real name
