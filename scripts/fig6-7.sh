#!/usr/bin/env bash
set -euo pipefail

uv run plot_map.py

mkdir -p figs/6 figs/7

cp grid_map.png figs/6/
cp kashiwa_map.png figs/7/
