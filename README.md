# vision-drive-sim

A simulated car that drives itself using only cameras.

![The car lets a truck in](media/stereo.gif)

*The stereo driver in traffic, 1.5 times normal speed. A truck cuts in, the car stops and lets it go first. Top: the car from behind, and its camera
with the lane, the cars it recognises and their distance. Bottom: the distance picture, and the road from above.
[Full video](media/stereo.mp4)*

There are three drivers in this repo:

- **OpenCV driver.** Finds the painted lines, works out the lane in metres and steers with pure pursuit. No learning. It can't see other cars.
- **Stereo driver.** The same driver with a second front camera. OpenCV works out the distance to everything from the two images, and the car brakes for whatever is in its way. No learning either.
- **Network driver.** A small neural network that goes straight from camera images to steering, gas and brake. It is inspired by the camera-only, end-to-end approach used in some real cars, at a much smaller scale. [Video](media/drive.mp4)

None of them gets the car's true position. That is only used for the score.

## Results

50 random roads that were kept aside until the end, with a 40 km/h limit. Each driver drove each road once empty and once with traffic.

| Driver | Traffic | Finished | Crashed | Out of time | Typical distance from lane centre | Average speed |
|---|---|---:|---:|---:|---:|---:|
| OpenCV | none | 50 / 50 | 0 | 0 | 14.9 cm | 34 km/h |
| OpenCV | yes | 1 / 50 | 49 | 0 | 13.4 cm | 30 km/h |
| Stereo | none | 50 / 50 | 0 | 0 | 14.8 cm | 34 km/h |
| Stereo | yes | 46 / 50 | 2 | 2 | 9.7 cm | 20 km/h |
| Network | none | 50 / 50 | 0 | 0 | 5.0 cm | 37 km/h |
| Network | yes | 46 / 50 | 1 | 3 | 6.2 cm | 20 km/h |

Seeing distance is what makes the difference in traffic: 49 crashes without it, 2 with it.
The stereo driver and the network do about equally well there. The network drives smoother and never put a wheel over the line. The stereo driver did for a moment in 13 of its 100 drives.

Every drive is in [results/stereo.csv](results/stereo.csv). An earlier test on 50 other roads, before the stereo driver existed, is in [results/test.csv](results/test.csv). The network had no crashes there.

## How the stereo driver sees

A near car moves a lot between the two images, a far one hardly moves. That shift gives the distance: `Z = f * b / d`.

I checked it against the true distance on 30 practice roads, for cars that are fully visible:

| Distance | Typical error | 95% within |
|---|---:|---:|
| under 10 m | 0.02 m | 0.11 m |
| 10-20 m | 0.06 m | 0.19 m |
| 20-30 m | 0.15 m | 0.42 m |
| 30-40 m | 0.30 m | 0.71 m |
| 40-60 m | 0.55 m | 1.28 m |

A real car would not get this. In the simulator both cameras are perfectly lined up, with no dirt, blur or glare.

Three problems took most of the work:

- **White trucks.** The side of a white truck is blank, so there is nothing to compare and the distance was a guess. Now blank areas count as unknown, and the wheels and edges are used instead.
- **White cars looked like lane paint.** The car followed them into the wrong lane. Stereo knows what stands up from the road, so the lane finder skips those pixels.
- **Shadows and hidden lines.** With the white dashes covered, the lane slid sideways. The yellow line is always on the left, so it is now the anchor.

The names in the video ("car", "truck") come from YOLOX, a ready-made network that was trained on real photos. On 126 simulator pictures it found all cars closer than 10 m, about 85% between 10 and 30 m and fewer further away. It sometimes mixes up car and truck. It is only used for the labels, the braking uses stereo alone.

## How it fits together

Ten times a second the car looks, decides and acts. The three drivers share the same loop and only differ in how they decide.

```mermaid
flowchart LR
    SIM["MetaDrive simulator"] --> FRONT["Front camera"]
    SIM --> PAIR["Two sharp front cameras"]
    SIM --> SIDE["Right-side camera"]

    subgraph CV["OpenCV and stereo drivers"]
        LANE["lane.py<br/>find the lane"] --> STEER["Steer to a point ahead"]
        DEPTH["stereo.py<br/>distance per pixel"] --> OBST["obstacles.py<br/>what is in the way"]
        DEPTH -->|"hide the cars"| LANE
        LANE --> OBST
        OBST --> SPEED["Safe speed"]
    end

    subgraph NN["Network driver"]
        NET["model.py<br/>small neural network"]
    end

    FRONT --> LANE
    PAIR --> DEPTH
    FRONT --> NET
    SIDE --> NET

    STEER --> CAR["Steering, gas and brake"]
    SPEED --> CAR
    NET --> CAR
    CAR -->|"0.1 s later"| SIM
```

The OpenCV driver is the same as the stereo driver without `stereo.py` and `obstacles.py`.
YOLO is not in the drawing because it only labels the video.

How the network is trained:

```mermaid
flowchart LR
    T["Teacher drives<br/>150 roads"] --> D["Images and<br/>the teacher's answers"]
    D --> N["Train the network"]
    N --> S["The network drives<br/>80 roads"]
    S --> C["The teacher writes down<br/>what it would have done"]
    C -->|"three times"| D
```

## How it grew

| Step | What I tried | What happened |
|---|---|---|
| 1 | Find the lane with OpenCV and steer | Good on empty roads, crashed in all 50 drives with traffic |
| 2 | Train a network to copy a teacher | Handled traffic, but still crashed now and then |
| 3 | Give the network a side camera | No clear improvement |
| 4 | Make the teacher more careful | 0 crashes in 60 practice drives |
| 5 | Give the OpenCV driver a second camera for distance | Accurate to a few centimetres up close, after fixing blank truck sides |
| 6 | Brake for what is in the way | 3 of 6 practice drives finished, it kept losing the lane in traffic |
| 7 | Hide the cars from the lane finder, hold on to the yellow line | 27 of 30 practice drives finished |
| 8 | Final test on 50 new roads | Stereo and network both finished 46 of 50 in traffic |

Steps 1 to 4 were done before the first commit. From step 5 on, the [commits](../../commits) follow along.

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
- It is slow in traffic, about half the limit, and a few drives ran out of time.
- The front cameras can't see next to the car. I replayed both stereo crashes. Every time it crashed again, a car beside us had moved into our lane.
- One or two crashes in 50 drives is a small sample, so the difference between stereo and the network means nothing.
- The simulator does not repeat a drive exactly, above all with traffic, so your numbers will differ a little.

## Run it

Python 3.12. The videos also need ffmpeg. I only ran this on a Mac (M1 Pro).

```
pip install -r requirements.txt
mkdir -p out
python src/make_video.py SCS 4000 40 stereo 0.2      # stereo, with traffic
python src/make_video.py SCS 3000 40 model.pt 0.2    # network, with traffic
python src/make_video.py SCS 3000 40                 # OpenCV, empty road
python src/check_depth.py                            # the distance table, about 15 minutes
python src/evaluate.py stereo                        # the results table, about 2 hours
```

For the YOLO labels, put [yolox_s.onnx](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx) (36 MB) in a folder called `models`. Without it the video has no labels.

The trained network is included as `model.pt`. `learn.sh` does all the recording and training again. It takes several hours, expects the packages in `.venv`, and skips `model.pt` if it is already there.

## What is where

```
src/
  lane.py         finds the lane with OpenCV
  drive.py        the car, its cameras, steering and scoring
  stereo.py       distance from two cameras
  obstacles.py    finds what is in the way and picks a safe speed
  detect.py       names the cars with YOLOX
  draw.py         draws the lane, the boxes, the planned path and the view from above
  model.py        the network
  teacher.py      the driver the network learns from, only used for training
  collect.py      records drives for training
  train.py        trains the network
  evaluate.py     the results table
  check_depth.py  how exact the stereo distance is
  make_video.py   records a video
learn.sh          the full recording and training, start to finish
model.pt          the trained network
results/          every scored drive
media/            GIF and video
```

## Built with

[MetaDrive](https://github.com/metadriverse/metadrive) (simulator, Apache 2.0), [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache 2.0), [OpenCV](https://opencv.org) and [PyTorch](https://pytorch.org).
