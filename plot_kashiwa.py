import os
import argparse
from pathlib import Path
from copy import copy
import dill

import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np

from base_trial import BaseTrial, SensorPlacement
from core.map_constructor import BaseMap, GridMap, MipMap, Node, Link
from core.moving_generator import MovingSimulator, TP_State
from core.sensor import Camera, LiDAR, RadarWithCAN
from select_route import GridMapRouteGenerator, MipMapRouteGenerator

plt.style.use("default")
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 17
plt.tight_layout()

HISTORY = {
    "F": [],
    "X": [],
}


class BinaryEncoder:
    def __init__(
        self,
        map: BaseMap,
        route_generator: GridMapRouteGenerator | MipMapRouteGenerator,
        compute_cost: int,
        batch_size: int = 10,
        sensor_cost: dict[str, float] = {"LiDAR": 50, "Camera": 10, "Radar": 10},
    ):
        self.map = map
        self.route_generator = route_generator
        self.compute_cost = compute_cost
        self.node_id_list = self.map.nodes.keys()
        self.batch_size = batch_size
        self.sensor_cost = sensor_cost

        self.num_iter = 0
        self._generate_index_mapping()

    def _generate_index_mapping(self) -> None:
        """generate mapping from binary index to node id, sensor type and angle"""
        self.index_mapping: list[dict[str, int | SensorPlacement]] = []
        current_index = 0

        for node_id in self.node_id_list:
            node: Node = self.map.nodes[node_id]

            self.index_mapping.append(
                {
                    "index": current_index,
                    "sensor_placement": SensorPlacement(type_name="LiDAR", node_id=node_id, angle=0),
                }
            )
            current_index += 1

            for entrance_point in node.entrance_point_list:
                center2ep_angle = np.arctan2(entrance_point.y - node.center.y, entrance_point.x - node.center.x)
                self.index_mapping.append(
                    {
                        "index": current_index,
                        "sensor_placement": SensorPlacement(type_name="Camera", node_id=node_id, angle=center2ep_angle)
                    }
                )
                current_index += 1
                self.index_mapping.append(
                    {
                        "index": current_index,
                        "sensor_placement": SensorPlacement(type_name="Radar", node_id=node_id, angle=center2ep_angle)
                    }
                )
                current_index += 1

        self.n_vars = len(self.index_mapping)

    def _encode_binary(self, x: np.ndarray, num_samples: int) -> list[BaseTrial]:
        """encode binary input to trial environment

        Args:
            x (np.ndarray): binary vector of shape (n_vars, )

        Returns:
            BaseTrial: trial environment
        """
        assert x.shape[0] == self.n_vars, "The number of nodes does not match."
        sensor_placement_list = []

        for i, bit in enumerate(x):
            if bit == 1:
                sensor_placement_list.append(self.index_mapping[i]["sensor_placement"])

        trials = []
        for _ in range(num_samples):
            route_list, target_node_id = self.route_generator.route_generate()
            start_node: Node = self.map.nodes[route_list[0]]
            tp_type = ["automobile", "pedestrian", "cyclist"][num_samples % 3]
            tp_is_dangerous = np.random.choice([True, False])
            simulator = MovingSimulator(
                map=self.map,
                dt=0.1,
                init_state=TP_State(start_node.center.x, start_node.center.y, 0, 0),
                node_id_list=route_list,
                tp_type=tp_type,
                is_dangerous=tp_is_dangerous,
                is_connected=False,
            )
            trials.append(BaseTrial(simulator, sensor_placement_list, target_node_id=target_node_id))

        return trials

    def _encode_binary_to_cost(self, x: np.ndarray):
        """encode binary input to trial environment

        Args:
            x (np.ndarray): binary vector of shape (n_vars, )

        Returns:
            cost: cost of trial environment
        """
        assert x.shape[0] == self.n_vars, "The number of nodes does not match."
        cost = 0

        for i, bit in enumerate(x):
            if bit == 1:
                cost += self.sensor_cost[self.index_mapping[i]["sensor_placement"].type_name]
        return cost
    
    def get_number_sensors(self, x: np.ndarray):
        c = 0
        r = 0
        l = 0
        for i, bit in enumerate(x):
            if bit == 1:
                if self.index_mapping[i]["sensor_placement"].type_name == "Camera":
                    c += 1
                elif self.index_mapping[i]["sensor_placement"].type_name == "Radar":
                    r += 1
                elif self.index_mapping[i]["sensor_placement"].type_name == "LiDAR":
                    l += 1
        return c, r, l

    def viz_result(self, x: np.ndarray, save_dir: str):
        """visualize the result

        Args:
            x_opt (np.ndarray): best input of shape (n_vars, )
        """
        fig, ax = plt.subplots(figsize=(10, 10))
        trials = self._encode_binary(x, num_samples=1)
        trial = trials[0]
        for link in self.map.links.values():
            link: Link
            r = link.corner.viz_poly
            r = copy(r)
            r.set_color("black")
            ax.add_patch(r)
            # ax.plot(
            #     [link.entrance_point.x, link.exit_point.x],
            #     [link.entrance_point.y, link.exit_point.y],
            #     color="black",
            #     marker="o",
            #     markersize=3,
            #     linestyle="dotted",
            # )
        for node in self.map.nodes.values():
            node: Node
            r = node.corner.viz_poly
            r = copy(r)
            r.set_color("black")
            ax.text(node.center.x, node.center.y, node.id, color="blue", fontsize=10, ha="center", va="center")
            ax.add_patch(r)
        for sensor in trial.infos:
            if isinstance(sensor, LiDAR) or isinstance(sensor, Camera) or isinstance(sensor, RadarWithCAN):
                r = patches.Wedge(
                    (sensor.x, sensor.y),
                    sensor.fov_range,
                    np.rad2deg(sensor.angle - sensor.fov_angle / 2),
                    np.rad2deg(sensor.angle + sensor.fov_angle / 2),
                    color=sensor.color,
                    alpha=0.2,
                )
                r = copy(r)
                ax.add_patch(r)
        ax.grid(linestyle="dotted", linewidth=1, color="k")
        ax.set_aspect("equal")
        ax.set_xlim(-25, 120)
        ax.set_ylim(-25, 125)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")

        plt.savefig(os.path.join(save_dir, f"map.png"))
        plt.close("all")

    def viz_result2(self, X: np.ndarray, save_dir: str):
        # visualize map
        plot_num = X.shape[0]
        fig, axes = plt.subplots(plot_num // 2, 2, figsize=(10, 15))
        
        axes = axes.flatten()
        for ax, x in zip(axes, X):
            trials = self._encode_binary(x, num_samples=1)
            trial = trials[0]
            
            for link in self.map.links.values():
                link: Link
                r = link.corner.viz_poly
                r = copy(r)
                r.set_color("black")
                ax.add_patch(r)
                # ax.plot(
                #     [link.entrance_point.x, link.exit_point.x],
                #     [link.entrance_point.y, link.exit_point.y],
                #     color="black",
                #     marker="o",
                #     markersize=3,
                #     linestyle="dotted",
                # )
            for node in self.map.nodes.values():
                node: Node
                r = node.corner.viz_poly
                r = copy(r)
                r.set_color("black")
                ax.text(node.center.x, node.center.y, node.id, color="blue", fontsize=10, ha="center", va="center")
                ax.add_patch(r)

            for sensor in trial.infos:
                if isinstance(sensor, LiDAR) or isinstance(sensor, Camera) or isinstance(sensor, RadarWithCAN):
                    r = patches.Wedge(
                        (sensor.x, sensor.y),
                        sensor.fov_range,
                        np.rad2deg(sensor.angle - sensor.fov_angle / 2),
                        np.rad2deg(sensor.angle + sensor.fov_angle / 2),
                        color=sensor.color,
                        alpha=0.2,
                    )
                    r = copy(r)
                    ax.add_patch(r)

            ax.grid(linestyle="dotted", linewidth=1, color="k")
            ax.set_aspect("equal")
            ax.set_xlim(25, 350)
            ax.set_ylim(25, 350)
            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
        
        plt.savefig(os.path.join(save_dir, "map.png"))
        plt.show()

    def viz_result3(self, all_X: np.ndarray, save_dir: str):
        # visualize map
        plot_num = all_X.shape[0]
        for i in range(plot_num // 8 + 1):
            fig, axes = plt.subplots(2, 4, figsize=(22, 11))
            axes = axes.flatten()
            X = all_X[i*8:(i+1)*8]
            
            for j, (ax, x) in enumerate(zip(axes, X)):
                if x is None:
                    continue
                trials = self._encode_binary(x, num_samples=1)
                trial = trials[0]
                
                for node in self.map.nodes.values():
                    node: Node
                    if node.id == 1:
                        r = node.corner.viz_poly
                        xy = r.xy
                        mean_xy = np.mean(xy, axis=0)
                        offset_x = mean_xy[0]
                        offset_y = mean_xy[1]
                        offset_x2 = node.center.x
                        offset_y2 = node.center.y
                        break

                for link in self.map.links.values():
                    link: Link
                    r = link.corner.viz_poly
                    r = copy(r)
                    r.xy -= np.array([offset_x, offset_y])
                    r.set_color("black")
                    ax.add_patch(r)
                    # ax.plot(
                    #     [link.entrance_point.x, link.exit_point.x],
                    #     [link.entrance_point.y, link.exit_point.y],
                    #     color="black",
                    #     marker="o",
                    #     markersize=3,
                    #     linestyle="dotted",
                    # )
                for node in self.map.nodes.values():
                    node: Node
                    r = node.corner.viz_poly
                    r = copy(r)
                    r.xy -= np.array([offset_x, offset_y])
                    r.set_color("black")
                    # ax.text(node.center.x, node.center.y, node.id, color="blue", fontsize=10, ha="center", va="center")
                    ax.add_patch(r)

                for sensor in trial.infos:
                    if isinstance(sensor, LiDAR) or isinstance(sensor, Camera) or isinstance(sensor, RadarWithCAN):
                        r = patches.Wedge(
                            (sensor.x - offset_x2, sensor.y - offset_y2),
                            sensor.fov_range,
                            np.rad2deg(sensor.angle - sensor.fov_angle / 2),
                            np.rad2deg(sensor.angle + sensor.fov_angle / 2),
                            color=sensor.color,
                            alpha=0.2,
                        )
                        r = copy(r)
                        ax.add_patch(r)

                ax.grid(linestyle="dotted", linewidth=1, color="k")
                ax.set_aspect("equal")
                ax.set_xlim(-25, 200)
                ax.set_ylim(-50, 100)
                ax.set_xlabel("x [m]")
                ax.set_ylabel("y [m]")
                ax.set_title(f"Index: {i*8 + j + 1}")

            plt.savefig(os.path.join(save_dir, f"map{i+1}.png"))
            plt.close("all")
        
    def viz_result4(self, sample_index: list[int], all_X: np.ndarray, all_value: np.ndarray, save_dir: str):
        # visualize map
        plt.rcParams.update({'mathtext.default': 'default',
                     'mathtext.fontset': 'stix',
                     'font.family': 'Times New Roman'})
        plot_num = len(sample_index)
        for i in range(plot_num // 4 + 1):
            fig, axes = plt.subplots(4, 1, figsize=(6, 22))
            axes = axes.flatten()
            idxs = sample_index[i*8:(i+1)*8]
            
            for ax, idx in zip(axes, idxs):
                x = all_X[idx-1]
                if x is None:
                    continue
                trials = self._encode_binary(x, num_samples=1)
                trial = trials[0]
                
                for node in self.map.nodes.values():
                    node: Node
                    if node.id == 1:
                        r = node.corner.viz_poly
                        xy = r.xy
                        mean_xy = np.mean(xy, axis=0)
                        offset_x = mean_xy[0]
                        offset_y = mean_xy[1]
                        offset_x2 = node.center.x
                        offset_y2 = node.center.y
                        break

                for link in self.map.links.values():
                    link: Link
                    r = link.corner.viz_poly
                    r2 = copy(r)
                    r2.xy -= np.array([offset_x, offset_y])
                    r2.set_color("black")
                    ax.add_patch(r2)
                    # ax.plot(
                    #     [link.entrance_point.x, link.exit_point.x],
                    #     [link.entrance_point.y, link.exit_point.y],
                    #     color="black",
                    #     marker="o",
                    #     markersize=3,
                    #     linestyle="dotted",
                    # )
                for node in self.map.nodes.values():
                    node: Node
                    r = node.corner.viz_poly
                    r3 = copy(r)
                    r3.xy -= np.array([offset_x, offset_y])
                    r3.set_color("black")
                    # ax.text(node.center.x, node.center.y, node.id, color="blue", fontsize=10, ha="center", va="center")
                    ax.add_patch(r3)

                for sensor in trial.infos:
                    if isinstance(sensor, LiDAR) or isinstance(sensor, Camera) or isinstance(sensor, RadarWithCAN):
                        r4 = patches.Wedge(
                            (sensor.x - offset_x2, sensor.y - offset_y2),
                            sensor.fov_range,
                            np.rad2deg(sensor.angle - sensor.fov_angle / 2),
                            np.rad2deg(sensor.angle + sensor.fov_angle / 2),
                            color=sensor.color,
                            alpha=0.2,
                        )
                        r4 = copy(r4)
                        ax.add_patch(r4)

                ax.grid(linestyle="dotted", linewidth=1, color="k")
                ax.set_aspect("equal")
                ax.set_xlim(-25, 200)
                ax.set_ylim(-50, 100)
                ax.set_xlabel("x [m]")
                ax.set_ylabel("y [m]")
                ax.set_title(
                             r"$F_{1}$" + f": {all_value[idx-1][1]:.1f}" + r" [${\times}$ $10^{6}$ JPY]"
                             ", " + r"$F_{2}$" + f": {all_value[idx-1][0]:.3f}")

            plt.savefig(os.path.join(save_dir, f"map{i}_selected.png"))
            plt.close("all")

def get_knee_point(opt_solutions):
    def calc_slope(p1, p2):
        slope = 180 - np.rad2deg(np.arctan2(p2[0] - p1[0], p2[1] - p1[1]))
        return slope
    slopes = []
    for i in range(len(opt_solutions) - 1):
        slopes.append(calc_slope(opt_solutions[i], opt_solutions[i+1]))
    slopes = np.array(slopes)
    knee_idx = np.argmax(slopes) + 1
    return knee_idx

def get_knee_point2(opt_solution):
    opt_solutions = copy(opt_solution)
    scale_factor0 = 1 / (np.max(opt_solutions[:, 0]) - np.min(opt_solutions[:, 0]))
    scale_factor1 = 1 / (np.max(opt_solutions[:, 1]) - np.min(opt_solutions[:, 1]))
    opt_solutions[:, 0] *= scale_factor0
    opt_solutions[:, 1] *= scale_factor1
    utopia_point = np.array([np.min(opt_solutions[:, 0]), np.min(opt_solutions[:, 1])])
    euclidean_distance = np.linalg.norm(opt_solutions - utopia_point, axis=1)
    knee_idx = np.argmin(euclidean_distance)
    return knee_idx

def get_knee_point3(opt_solution, all_solution):
    opt_solutions = copy(opt_solution)
    scale_factor0 = 1 / (np.max(all_solution[:, 0]) - np.min(all_solution[:, 0]))
    scale_factor1 = 1 / (np.max(all_solution[:, 1]) - np.min(all_solution[:, 1]))
    opt_solutions[:, 0] *= scale_factor0
    opt_solutions[:, 1] *= scale_factor1
    utopia_point = np.array([np.min(opt_solutions[:, 0]), np.min(opt_solutions[:, 1])])
    euclidean_distance = np.linalg.norm(opt_solutions - utopia_point, axis=1)
    knee_idx = np.argmin(euclidean_distance)
    return knee_idx

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", "-i", type=str, default="results/ga_exp_kashiwa")
    args = parser.parse_args()
    
    base_dir = Path(args.result_dir)
    road_length = 150
    
    map = MipMap(config_dir_path="/home/iml-n-5/sim_2dEKF/core/config/kashiwa_3x3", link_width=5.5)
    route_generator = GridMapRouteGenerator(1, 3)
    # map = MipMap(config_dir_path="core/config/kashiwa")
    # route_generator = MipMapRouteGenerator(map=map)
    pop_size = 64
    n_gen = 100
    compute_cost = pop_size * n_gen
    batch_size = 15
    assert batch_size % 3 == 0, "batch_size must be a multiple of 3."
    
    # === don't change below ===
    
    encoder = BinaryEncoder(
        map=map,
        route_generator=route_generator,
        batch_size=batch_size,
        compute_cost=compute_cost,
    )
    n_vars = encoder.n_vars
    
    with open("results/ga_exp_kashiwa/ga_exp_kashiwa/20241121_130859/gen_101_algorithm.pkl", "rb") as f:
        algorithm = dill.load(f)
    
    res = algorithm.result()
    
    opt_solution = res.X
    opt_value = res.F

    # save the result
    # all_solution = np.load(base_dir / "all_solutions.pkl", allow_pickle=True)
    # all_value = np.load(base_dir / "all_values.pkl", allow_pickle=True)
    # opt_solution = np.load(base_dir / "opt_solutions.pkl", allow_pickle=True)
    # opt_value = np.load(base_dir / "opt_values.pkl", allow_pickle=True)
    
    history_dir = Path("results/ga_exp_kashiwa/ga_exp_kashiwa/20241121_130859")
    solution_path_list = list(history_dir.glob("gen_*_solutions.pkl"))
    value_path_list = list(history_dir.glob("gen_*_values.pkl"))
    
    all_solution = np.load(solution_path_list[0], allow_pickle=True)
    all_value = np.load(value_path_list[0], allow_pickle=True)
    for solution_path, value_path in zip(solution_path_list[1:], value_path_list[1:]):
        all_solution = np.concatenate([all_solution, np.load(solution_path, allow_pickle=True)])
        all_value = np.concatenate([all_value, np.load(value_path, allow_pickle=True)])
    
    print(all_solution.shape)
    
    save_dir = Path("plot") / "kashiwa"
    
    # sort by cost
    sorted_idx = np.argsort(opt_value[:, 1])
    opt_value = opt_value[sorted_idx]

    opt_solution = opt_solution[sorted_idx]
    sorted_idx2 = np.argsort(all_value[:, 1])
    all_solution = all_solution[sorted_idx2]
    
    # sample_solution = all_solution[387:387+8]
    opt_value[:, 1] /= 100
    all_value[:, 1] /= 100
    
    opt_solution = opt_solution[opt_value[:, 1] > 0]
    opt_value = opt_value[opt_value[:, 1] > 0]
    print(opt_value)
    
    os.makedirs(save_dir, exist_ok=True)
    
    knee_idx = get_knee_point2(opt_value)
    print("Knee Point Index:", knee_idx + 1)
    print(opt_value[knee_idx])
    
    print("Start Plot")
    encoder.viz_result3(opt_solution, save_dir=save_dir)
    sample_index = [5, 11, 15, 22]
    # sample_value = opt_value[sample_index]
    # print(sample_value)
    encoder.viz_result4(sample_index, opt_solution, opt_value, save_dir=save_dir)
    
    plt.rcParams.update({'mathtext.default': 'default',
                         'mathtext.fontset': 'stix',
                         'font.family': 'Times New Roman'})
    from matplotlib import _mathtext as mathtext
    mathtext.FontConstantsBase = mathtext.ComputerModernFontConstants
    plt.figure(figsize=(8, 6))
    plt.grid(linestyle="dotted", linewidth=1, color="k")
    plt.gca().yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    plt.gca().xaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    plt.scatter(all_value[:, 1], all_value[:, 0], label="Dominated Solution")
    plt.scatter(opt_value[:, 1], opt_value[:, 0], label="Pareto Solution")
    # plt.scatter(opt_value[knee_idx][1], opt_value[knee_idx][0], label="Selected Solution", marker="*", color="red", s=100)
    plt.ylabel(r"$F_{2}$", fontname="Times New Roman")
    plt.xlabel(r"$F_{1}$ [${\times}$ $10^{6}$ JPY]", fontname="Times New Roman")
    # plt.legend(loc="lower center", bbox_to_anchor = (0.5 , 0.95), ncol=3, frameon=False)
    plt.legend(frameon=False, framealpha=0)
    plt.xlim(0.0, 9.0)
    plt.ylim(0.0, 1.0)
    plt.title(f"Road Length: {road_length} m")
    plt.savefig(os.path.join(save_dir, "pareto_front.png"))
    plt.close("all")
    
    # make stacked bar plot
    plt.figure(figsize=(8, 6))
    plt.grid(linestyle="dotted", linewidth=1, color="k")
    for i, x in enumerate(opt_solution):
        i += 1
        bottom = 0
        c, r, l = encoder.get_number_sensors(x)
        plt.bar(i, c * 0.1, color="red")
        bottom += c * 0.1
        plt.bar(i, r * 0.1, bottom=bottom, color="blue")
        bottom += r * 0.1
        plt.bar(i, l * 0.5, bottom=bottom, color="green")
    # show decimal in y-axis
    plt.gca().yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    plt.ylabel(r"$F_{1}$ [${\times}$ $10^{6}$ JPY]", fontname="Times New Roman")
    plt.xlabel("Index", fontname="Times New Roman")
    plt.xticks(np.arange(1, len(opt_solution)+1, 5))
    plt.legend(["Camera", "Radar", "LiDAR"], frameon=False, framealpha=0)
    plt.title(f"Road Length: {road_length} m")
    plt.savefig(os.path.join(save_dir, "stacked_bar.png"))
    plt.close("all")
    
    # make stacked plot
    plt.figure(figsize=(8, 6))
    plt.grid(linestyle="dotted", linewidth=1, color="k")
    x_array = opt_value[:, 1]
    y_array = []
    for i, x in enumerate(opt_solution):
        i += 1
        bottom = 0
        c, r, l = encoder.get_number_sensors(x)
        c *= 0.1
        r *= 0.1
        l *= 0.5
        summation = c + r + l
        c /= summation
        r /= summation
        l /= summation
        y_array.append([c, r, l])
    y_array = np.array(y_array)
    plt.stackplot(x_array, y_array.T, labels=["Camera", "Radar", "LiDAR"], colors=["red", "orange", "green"])
    plt.gca().xaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    plt.gca().yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    plt.ylabel("Cost ratio", fontname="Times New Roman")
    plt.xlabel(r"$F_{1}$ [${\times}$ $10^{6}$ JPY]", fontname="Times New Roman")
    plt.xlim(0.0, 8.0)
    plt.ylim(0.0, 1.4)
    plt.legend(["Camera", "Radar", "LiDAR"], frameon=False, framealpha=0)
    plt.title(f"Road Length: {road_length} m")
    plt.savefig(os.path.join(save_dir, "stacked.png"))
    plt.close("all")
    
