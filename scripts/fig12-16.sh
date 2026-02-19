#!/usr/bin/env bash
set -euo pipefail

uv run plot_50.py
uv run plot_100.py
uv run plot_150.py

mkdir -p figs/12 figs/13 figs/14 figs/15 figs/16

# Fig.12: Pareto fronts
cp plot/50/pareto_front.png figs/12/50.png
cp plot/100/pareto_front.png figs/12/100.png
cp plot/150/pareto_front.png figs/12/150.png

# Fig.13: Stacked bar charts
cp plot/50/stacked_bar.png figs/13/50.png
cp plot/100/stacked_bar.png figs/13/100.png
cp plot/150/stacked_bar.png figs/13/150.png

# Fig.14-16: Selected map (one each)
cp plot/50/map0_selected.png figs/14/50.png
cp plot/100/map0_selected.png figs/15/100.png
cp plot/150/map0_selected.png figs/16/150.png
