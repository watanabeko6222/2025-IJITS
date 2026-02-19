#!/usr/bin/env bash
set -euo pipefail

uv run plot_kashiwa.py

mkdir -p figs/17

cp plot/kashiwa/map0_selected.png figs/17/kashiwa.png
