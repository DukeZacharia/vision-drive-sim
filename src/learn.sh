#!/bin/zsh
# The full training of model.pt. Run it from the project folder: src/learn.sh
# Record and train in rounds. Every step is skipped if its result exists, so it can carry on after a stop.
set -e
mkdir -p out
P=.venv/bin/python
step() { [ -f "$1" ] || "${@:2}" }
record() { [ -f out/recorded_$1 ] || { $P src/collect.py "$@"; touch out/recorded_$1 } }
record 0 150
step out/r1.pt $P src/train.py out/r1.pt 10
record 200 80 out/r1.pt
step out/r2.pt $P src/train.py out/r2.pt 6 out/r1.pt
record 300 80 out/r2.pt
step out/r3.pt $P src/train.py out/r3.pt 6 out/r2.pt
record 400 80 out/r3.pt
step model.pt $P src/train.py model.pt 12 out/r3.pt
