import os
from dataclasses import dataclass
from copy import copy

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from core.kalman_filter import KalmanFilter
from core.map_constructor import BaseMap, GridMap, MipMap, Point, Link, Node
from core.moving_generator import MovingSimulator, TP_State
from core.sensor import GNSS, LiDAR, Camera, RadarWithCAN, Radar, WheelVel

from base_trial import BaseTrial, SensorPlacement

plt.style.use("default")
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 20
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.color'] = 'black'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.linewidth'] = 0.5
plt.rcParams['legend.framealpha'] = 0
plt.rcParams.update({'mathtext.default': 'default',
                     'mathtext.fontset': 'stix',
                     'font.family': 'Times New Roman'})
from matplotlib import _mathtext as mathtext
mathtext.FontConstantsBase = mathtext.ComputerModernFontConstants


if __name__ == "__main__":
    seed = 42
    np.random.seed(seed)
    plt.clf()
    
    map = GridMap(50.0, 5.5, 3, 3)
    route_list = [2, 5, 8]
    start_node: Node = map.nodes[route_list[0]]
    m = MovingSimulator(
        map=map,
        dt=0.1,
        init_state=TP_State(start_node.center.x, start_node.center.y, 0, 0),
        node_id_list=route_list,
        tp_type="pedestrian",
        is_dangerous=False,
        is_connected=False,
    )
    s = [
        SensorPlacement(type_name="Camera", node_id=5, angle=np.pi),
        ]
    exp = BaseTrial(m, s, target_node_id=5)
    # exp.visualize_map(draw_result=False)
    save_dir = os.path.join("plot", os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(save_dir, exist_ok=True)
    exp.run()
    exp.plot_all(save_dir=save_dir, show=False)
    plt.rcParams["font.size"] = 14
    exp.visualize_map(
        draw_result=False,
        show=False,
        save_dir=save_dir,
        node_link_color="#808080",
        ylim=(40, 60),
        xlim=(-25, 125),
        save_filename="map_zoomed.png",
    )
    plt.rcParams["font.size"] = 20

    print(exp.metrics["prob_error"])
    txt_path = os.path.join(save_dir, "prob_error.txt")
    with open(txt_path, "w") as f:
        f.write(str(exp.metrics["prob_error"]))
