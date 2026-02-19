#!/usr/bin/env bash
set -euo pipefail

uv run cyclist_moving_viz.py

dst_dir="figs/8"
mkdir -p "$dst_dir"

cp moving_simulator_cyclist.png "$dst_dir/"
