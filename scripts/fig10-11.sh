#!/usr/bin/env bash
set -euo pipefail

uv run case-a.py
uv run case-b.py
uv run case-c.py
uv run case-d.py

mkdir -p figs/10 figs/11

cp plot/case-a/map_zoomed.png figs/10/a.png
cp plot/case-b/map_zoomed.png figs/10/b.png
cp plot/case-c/map_zoomed.png figs/10/c.png
cp plot/case-d/map_zoomed.png figs/10/d.png

cp plot/case-a/existance_prob.png figs/11/a.png
cp plot/case-b/existance_prob.png figs/11/b.png
cp plot/case-c/existance_prob.png figs/11/c.png
cp plot/case-d/existance_prob.png figs/11/d.png
