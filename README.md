# vision-drive-sim

A simulated car that drives itself using only cameras.

![The car driving in traffic](media/drive.gif)

*Left: the car from behind. Right: its front camera. The blue strip is the path it plans for the next 2 seconds.
[Full video](media/drive.mp4)*

There are two drivers in this repo:

- **OpenCV driver.** Finds the painted lines, works out the lane in metres and steers with pure pursuit. No learning. It can't see other cars.
- **Network driver.** A small neural network that goes straight from camera images to steering, gas and brake. It is inspired by the camera-only, end-to-end approach used in some real cars, at a much smaller scale.

Neither driver gets the car's true position. That is only used for the score.

## Results

50 random roads that were kept aside until the end and driven once, with a 40 km/h limit.

| Driver | Traffic | Finished | Crashed | Out of time | Typical distance from lane centre | Average speed |
|---|---|---:|---:|---:|---:|---:|
| Network | none | 50 / 50 | 0 | 0 | 4.6 cm | 37 km/h |
| Network | yes | 47 / 50 | 0 | 3 | 5.4 cm | 20 km/h |
| OpenCV | none | 49 / 50 | 1 | 0 | 15.1 cm | 34 km/h |
| OpenCV | yes | 0 / 50 | 50 | 0 | 17.3 cm | 28 km/h |

The fair comparison is the empty road, because the OpenCV driver has no way to see cars.
The network never put a wheel over the line in these 100 drives. Every drive is in [results/test.csv](results/test.csv).

## How the network learned

1. A teacher that knows the exact road and traffic drives 150 roads. The network learns to copy it from the images.
2. The network drives, and the teacher records what it would have done instead. Then the network trains again. This was done three times, 80 roads each (this is called DAgger).

That gave about 200,000 images. The network sees the front camera and a camera on the right side, now and 0.3 seconds ago, plus its own speed and the speed limit.

### Fixing the crashes

I compared versions on 60 drives in traffic, on 30 practice roads:

| Version | Finished | Crashed | Out of time |
|---|---:|---:|---:|
| One camera | 54 | 5 | 1 |
| Added a right-side camera | 50 | 8 | 2 |
| Changed the teacher | 58 | 0 | 2 |

I expected the side camera to help, because cars were pulling in from the blind spot. On its own it didn't.
The bigger problem was the teacher: it drove right beside other cars and braked late, which leaves no room for a copy that is slightly off.
The new teacher hangs back, and the network learned that too.

## Limits

- Simulation only. Nothing here has been near a real car.
- It stays in one lane. No overtaking, junctions, traffic lights or pedestrians.
- It is slow in traffic, about half the limit. Three drives ran out of time, and one of those only got 149 m.
- No crashes in 50 traffic drives doesn't mean it can't crash. The real rate could still be up to about 6%.
- The simulator does not repeat a drive exactly, above all with traffic, so your numbers will differ a little.

## Run it

Python 3.12. The videos also need ffmpeg. I only ran this on a Mac (M1 Pro).

```
pip install -r requirements.txt
mkdir -p out
python src/make_video.py SCS 3000 40 model.pt 0.2    # network, with traffic
python src/make_video.py SCS 3000 40                 # OpenCV, empty road
python src/evaluate.py test                          # the results table, about 35 minutes
```

The trained network is included as `model.pt`. `learn.sh` does all the recording and training again. It takes several hours, expects the packages in `.venv`, and skips `model.pt` if it is already there.

## What is where

```
src/
  lane.py         finds the lane with OpenCV
  drive.py        the car, its cameras, steering and scoring
  draw.py         draws the lane, the planned path and the pedals
  model.py        the network
  teacher.py      the driver the network learns from, only used for training
  collect.py      records drives for training
  train.py        trains the network
  evaluate.py     the results table
  make_video.py   records a video
learn.sh          the full recording and training, start to finish
model.pt          the trained network
results/          every scored drive
media/            GIF and video
```

## Built with

[MetaDrive](https://github.com/metadriverse/metadrive) (simulator, Apache 2.0), [OpenCV](https://opencv.org) and [PyTorch](https://pytorch.org).
