"""Drive many random roads and write the scores.

python src/evaluate.py tune               roads used while building this
python src/evaluate.py test               roads kept aside for the final score of the first version
python src/evaluate.py stereo             new roads kept aside for the version with stereo
python src/evaluate.py tune other.pt      try another network
"""
import sys
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from drive import run

ROADS = ["SCS", "SCCS", "CSC", "SCSCS", "CCCS"]
SEEDS = {"tune": range(2000, 2030), "test": range(3000, 3050), "stereo": range(4000, 4050)}

DRIVERS = {"opencv": "opencv", "stereo": "stereo", "network": "model.pt"}
KMH = 40


def one(job):
    name, traffic, road, seed = job
    return dict(driver=name, traffic=traffic, road=road, **run(road, seed, KMH, driver=DRIVERS.get(name, name), traffic=traffic))


if __name__ == "__main__":
    which = out = sys.argv[1]
    names = list(DRIVERS)
    if len(sys.argv) > 2:
        names = [sys.argv[2]]
        out += "_" + Path(sys.argv[2]).stem
    jobs = [(name, traffic, ROADS[i % len(ROADS)], seed) for name in names for traffic in (0.0, 0.2) for i, seed in enumerate(SEEDS[which])]
    with get_context("spawn").Pool(3, maxtasksperchild=1) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(f"results/{out}.csv", index=False)
    by = ["driver", "traffic"]
    print(df.groupby(by + ["end"]).size().unstack(fill_value=0).to_string(), "\n")
    print(df.groupby(by).agg(km=("metres", lambda m: m.sum() / 1000), avg_kmh=("kmh", "mean"), mean_cm=("mean_cm", "mean"),
                             typical_cm=("mean_cm", "median"), worst_cm=("worst_cm", "max"), out_of_lane_pct=("out_of_lane_pct", "mean")).round(1).to_string())
