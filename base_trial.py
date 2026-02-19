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
from core.utils import is_within_confidence_interval_eig, plot_covariance_ellipse, integration_2d_gaussian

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


@dataclass
class SensorPlacement:
    type_name: str
    node_id: int
    angle: float


class BaseTrial:
    def __init__(
        self,
        moving_simulator: MovingSimulator,
        sensors: list[SensorPlacement],
        target_node_id: int,
        save_dir: str = None,
    ) -> None:
        self.time_step = 0.1
        self.filter = KalmanFilter()
        self.simulator = moving_simulator
        init_point = moving_simulator.init_point
        self.filter.X = np.array([[init_point.x], [init_point.y], [0], [0]])

        self.infos = [GNSS(pos_std=4.25, fps=1, do_calc_vel=False, do_clac_theta=False)]
        self.info_place_node_ids = [None]
        if self.simulator.tp_type == "automobile":
            self.infos.append(WheelVel(fps=10, vel_std=0.28))
            self.info_place_node_ids.append(None)
        self.set_sensor(sensors)
        self.target_node_id = target_node_id

        self.in_node_link_labels = []
        if save_dir is None:
            self.save_dir = os.path.join("plot", os.path.splitext(os.path.basename(__file__))[0])
        else:
            self.save_dir = save_dir

        self.existance_probs = {f"{time_ahead:.1f}s": [] for time_ahead in self.filter.ahead_times}
        self.existance_probs["true"] = []

        self.metrics = {
            "error": {
                "xy": 0,
                "theta": 0,
                "vel": 0,
            },
            "in_confidence_interval": {
                "xy": 0,
                "theta": 0,
                "vel": 0,
            },
            "prob_error": {f"{time_ahead:.1f}s": 0 for time_ahead in self.filter.ahead_times},
        }
        self.times = np.arange(0, len(self.simulator) * self.time_step, self.time_step)
        os.makedirs(self.save_dir, exist_ok=True)

    def set_sensor(self, sensor_placements: list[SensorPlacement]):
        for sensor_placement in sensor_placements:
            x = self.simulator.map.nodes[sensor_placement.node_id].center.x
            y = self.simulator.map.nodes[sensor_placement.node_id].center.y
            self.info_place_node_ids.append(sensor_placement.node_id)

            if sensor_placement.type_name == "LiDAR":
                self.infos.append(LiDAR(x=x, y=y, angle=sensor_placement.angle, do_calc_vel=False, do_clac_theta=False))
            elif sensor_placement.type_name == "Camera":
                self.infos.append(Camera(x=x, y=y, angle=sensor_placement.angle, do_calc_vel=False, do_clac_theta=False))
            elif sensor_placement.type_name == "Radar":
                self.infos.append(RadarWithCAN(x=x, y=y, angle=sensor_placement.angle, do_clac_theta=False))
            elif sensor_placement.type_name == "OldRadar":
                self.infos.append(Radar(x=x, y=y, angle=sensor_placement.angle, do_clac_theta=False))
            else:
                raise NotImplementedError

    def run(self):
        last_observed_i = 0
        if self.simulator.is_connected:
            sigma_aa = self.simulator.sigma_aa
        else:
            sigma_aa = 1.0

        for i in range(len(self.simulator)):
            # === start t = i update === #
            now_true_state = self.simulator.state_list[i]
            now_true_X = np.array(
                [[now_true_state.x], [now_true_state.y], [now_true_state.theta], [now_true_state.vel]]
            )
            now_true_U = np.array([[now_true_state.accel], [now_true_state.yaw_rate]])
            # sensor update
            for info, place_node_id in zip(self.infos, self.info_place_node_ids):
                if i % int(10 / info.fps) == 0:
                    occlusion_flag = False
                    if place_node_id is None:
                        occlusion_flag = True
                    else:
                        if now_true_state.in_node_idx != -1:  # in node
                            if now_true_state.in_node_idx == place_node_id:
                                occlusion_flag = True
                            else:
                                occlusion_flag = self.simulator.map.is_node_visible_from_node(
                                    place_node_id, now_true_state.in_node_idx
                                )
                        elif now_true_state.in_link_idx != (-1, -1):  # in link
                            occlusion_flag = self.simulator.map.is_link_visible_from_node(
                                place_node_id, now_true_state.in_link_idx
                            )

                    if info.is_visible(now_true_state.x, now_true_state.y) and occlusion_flag:
                        X = now_true_X.copy()
                        info.observe(X, filter=self.filter)
                        self.filter.pin_state()
                        last_observed_i = i

                        if isinstance(info, LiDAR):
                            if self.simulator.tp_type == "pedestrian":
                                sigma_aa = 0.75 * 0.1 + 0.25 * 1.0
                        elif isinstance(info, Camera):
                            sigma_aa = self.simulator.sigma_aa
            # === end t = i update === #

            # === start t = i+1 predict === #
            dt = self.time_step * (i - last_observed_i + 1)
            if self.simulator.tp_type == "automobile":
                sigma_ww = 0.01
                sigma_aa = 0.04
                U = np.array([
                    [now_true_state.yaw_rate + np.random.randn() * sigma_ww],
                    [now_true_state.accel + np.random.randn() * sigma_aa]
                ])
                # print(now_true_state.yaw_rate)
                
                Q = np.array([[sigma_ww**2, 0], [0, sigma_aa**2]])
                self.filter.predict(dt, U, Q, Cs=0)
                self.filter.future_predict(dt, U, Q, Cs=0)
            else:
                U = np.array([[0], [0]])
                sigma_ww = 0.2
                Q = np.array([[sigma_ww**2, 0], [0, sigma_aa**2]])
                self.filter.predict(dt, U, Q, Cs=0)
                self.filter.future_predict(dt, U, Q, Cs=0)
            # === end t = i+1 predict === #

        self.post_process()
        self.calc_metrics()

    def post_process(self):
        time_aheads = self.filter.ahead_times
        self.in_node_link_labels = []

        target_node_id = self.target_node_id
        target_node = self.simulator.map.nodes[target_node_id]
        before_node_id = self.simulator.node_id_list[self.simulator.node_id_list.index(self.target_node_id) - 1]
        after_node_id = self.simulator.node_id_list[self.simulator.node_id_list.index(self.target_node_id) + 1]
        before_link_id = (
            (before_node_id, target_node_id) if before_node_id < target_node_id else (target_node_id, before_node_id)
        )
        after_link_id = (
            (target_node_id, after_node_id) if target_node_id < after_node_id else (after_node_id, target_node_id)
        )

        for i, true_state in enumerate(self.simulator.state_list):
            if true_state.in_link_idx == before_link_id:
                self.in_node_link_labels.append(1)
                self.existance_probs["true"].append(0)
            elif true_state.in_node_idx == target_node_id:
                self.in_node_link_labels.append(2)
                self.existance_probs["true"].append(1)
            elif true_state.in_link_idx == after_link_id:
                self.in_node_link_labels.append(3)
                self.existance_probs["true"].append(0)
            else:
                self.in_node_link_labels.append(0)
                continue

            for future_idx, time_ahead in enumerate(time_aheads):
                future_X = self.filter.future_X_memory[i][future_idx]
                future_P = self.filter.future_P_memory[i][future_idx]
                label = f"{time_ahead:.1f}s"

                integrate_method = integration_2d_gaussian
                prob = integrate_method(
                    lb=target_node.corner.lb,
                    rt=target_node.corner.rt,
                    mu=future_X[:2, 0],
                    Sigma=future_P[:2, :2],
                )

                self.existance_probs[label].append(prob)

        self.eval_start_idx = np.where(np.array(self.in_node_link_labels) != 0)[0][0]
        self.eval_end_idx = np.where(np.array(self.in_node_link_labels) != 0)[0][-1]
        self.eval_times = self.times[self.eval_start_idx : self.eval_end_idx + 1]

    def calc_metrics(self):
        # === prob metrics === #
        for time_ahead in self.filter.ahead_times:
            label = f"{time_ahead:.1f}s"
            trues = []
            preds = []
            for i in range(self.eval_end_idx - self.eval_start_idx + 1):
                try:
                    pred = self.existance_probs[label][i - int(time_ahead / self.time_step)]
                except IndexError:
                    break
                preds.append(pred)
                trues.append(self.existance_probs["true"][i])
            trues, preds = np.array(trues), np.array(preds)

            error1 = np.abs(trues[trues == 1] - preds[trues == 1])
            error2 = np.abs(trues[trues == 0] - preds[trues == 0])
            self.metrics["prob_error"][label] = (1/2) * np.mean(error1) + (1/2) * np.mean(error2)

        # === error and in confidence interval === #
        for i in range(self.eval_start_idx, self.eval_end_idx + 1):
            # xy
            Pxy = self.filter.P_memory[i][:2, :2]
            true_xy = np.array([self.simulator.state_list[i].x, self.simulator.state_list[i].y])
            estimate_xy = np.array([self.filter.X_memory[i][0, 0], self.filter.X_memory[i][1, 0]])
            if is_within_confidence_interval_eig(true_xy, estimate_xy, Pxy, alpha=0.95):
                self.metrics["in_confidence_interval"]["xy"] += 1
            error_xy = np.linalg.norm(true_xy - estimate_xy)
            self.metrics["error"]["xy"] += error_xy

            # theta
            Ptheta = self.filter.P_memory[i][2, 2]
            true_theta = np.arctan2(
                np.sin(self.simulator.state_list[i].theta), np.cos(self.simulator.state_list[i].theta)
            )
            estimate_theta = np.arctan2(np.sin(self.filter.X_memory[i][2, 0]), np.cos(self.filter.X_memory[i][2, 0]))
            if np.abs(true_theta - estimate_theta) <= 2 * np.sqrt(Ptheta):
                self.metrics["in_confidence_interval"]["theta"] += 1
            error_theta = np.abs(true_theta - estimate_theta)
            self.metrics["error"]["theta"] += error_theta

            # vel
            Pvel = self.filter.P_memory[i][3, 3]
            true_vel = self.simulator.state_list[i].vel
            estimate_vel = self.filter.X_memory[i][3, 0]
            if np.abs(true_vel - estimate_vel) <= 2 * np.sqrt(Pvel):
                self.metrics["in_confidence_interval"]["vel"] += 1
            error_vel = np.abs(true_vel - estimate_vel)
            self.metrics["error"]["vel"] += error_vel

        self.metrics["in_confidence_interval"]["xy"] /= len(self.eval_times)
        self.metrics["in_confidence_interval"]["theta"] /= len(self.eval_times)
        self.metrics["in_confidence_interval"]["vel"] /= len(self.eval_times)
        self.metrics["error"]["xy"] /= len(self.eval_times)
        self.metrics["error"]["theta"] /= len(self.eval_times)
        self.metrics["error"]["vel"] /= len(self.eval_times)

    # === visualization === #
    def visualize_map(
        self,
        draw_result=True,
        show=True,
        save_dir=None,
        node_link_color="black",
        ylim=None,
        xlim=None,
        save_filename="map.png",
    ):
        fig, ax = plt.subplots(figsize=(8, 4))
        plt.gca().set_aspect("equal")

        # visualize map
        for link in self.simulator.map.links.values():
            link: Link
            r = link.corner.viz_poly
            r = copy(r)
            r.set_color(node_link_color)
            ax.add_patch(r)
            # ax.plot(
            #     [link.entrance_point.x, link.exit_point.x],
            #     [link.entrance_point.y, link.exit_point.y],
            #     color="black",
            #     marker="o",
            #     markersize=3,
            #     linestyle="dotted",
            # )
        for node in self.simulator.map.nodes.values():
            node: Node
            r = node.corner.viz_poly
            r = copy(r)
            r.set_color(node_link_color)
            # ax.text(node.center.x, node.center.y, node.id, color="blue", fontsize=10, ha="center", va="center")
            ax.add_patch(r)
        for sensor in self.infos:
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
        
        if draw_result:
            # visualize moving trajectory
            ax.scatter(
                [X.x for X in self.simulator.state_list[::10]], [X.y for X in self.simulator.state_list[::10]], label="trajectory", s=5
            )

            if draw_result:
                ax.scatter(
                    [X[0] for X in self.filter.X_memory[::10]], [X[1] for X in self.filter.X_memory[::10]], label="estimate", s=10
                )
                # ax.scatter(
                #     [Z[0] for Z in self.filter.Z_memory],
                #     [Z[1] for Z in self.filter.Z_memory],
                #     label="observation",
                #     marker="x",
                #     s=10,
                # )
                for i in range(len(self.filter.X_memory)):
                    if i % 10 == 0:
                        c = 2.4477  # 95% confidence interval
                        confidence_ellipse = plot_covariance_ellipse(
                            self.filter.X_memory[i][:2, 0],
                            self.filter.P_memory[i][:2, :2],
                            edgecolor="blue",
                            alpha=0.2,
                            nstd=c,
                        )
                        confidence_ellipse = copy(confidence_ellipse)
                        ax.add_patch(confidence_ellipse)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        if ylim is not None:
            ax.set_ylim(ylim[0], ylim[1])
        if xlim is not None:
            ax.set_xlim(xlim[0], xlim[1])
        handles, labels = ax.get_legend_handles_labels()
        if len(handles) > 0:
            ax.legend()
        if save_dir is None:
            plt.savefig(os.path.join(self.save_dir, save_filename))
        else:
            plt.savefig(os.path.join(save_dir, save_filename))
        if show:
            plt.show()
        plt.close()

    def plot_existance_prob(self, show=True, save_dir=None):
        plt.figure(figsize=(8, 6))
        plt.xlabel("Time [s]")
        plt.ylabel("Certainty")
        for time_ahead in self.filter.ahead_times:
            label = f"{time_ahead:.1f}s"
            # plt.plot(self.eval_times - self.eval_times[0], self.existance_probs[label], color="red", label="Estimate")

        plt.ylim(-0.1, 1.1)
        ymin, ymax = plt.ylim()
        plt.grid(linestyle="dotted", linewidth=1, color="k")
        for label, node_link_label in zip(["target node"], [2]):
            true = np.zeros_like(self.eval_times - self.eval_times[0] - time_ahead)
            true[np.where(np.array(self.in_node_link_labels)[self.eval_start_idx : self.eval_end_idx + 1] == node_link_label)] = 1
            max_true_time = np.max(self.eval_times - self.eval_times[0] - time_ahead)
            true_x = self.eval_times - self.eval_times[0] - time_ahead
            true_x = true_x[true_x >= 0]
            true_y = true[len(true) - len(true_x) :]
            plt.plot(true_x, true_y, color="blue", linestyle="dashed", label="True")
            # plt.plot(self.eval_times - self.eval_times[0] - time_ahead, true, color="blue", linestyle="dashed", label="True")

        estimate_x = self.eval_times - self.eval_times[0]
        estimate_x = estimate_x[estimate_x <= max_true_time]
        estimate_y = self.existance_probs[f"{time_ahead:.1f}s"][: len(estimate_x)]
        plt.plot(estimate_x, estimate_y, color="red", label="Estimate")
        plt.legend()
        if save_dir is None:
            plt.savefig(os.path.join(self.save_dir, "existance_prob.png"))
        else:
            plt.savefig(os.path.join(save_dir, "existance_prob.png"))
        if show:
            plt.show()
        plt.close()

    def plot_state(self, state="x", show=True, save_dir=None):
        if state == "x":
            true = [X.x for X in self.simulator.state_list]
            estimate = [x[0, 0] for x in self.filter.X_memory]
            std = [np.sqrt(x[0, 0]) for x in self.filter.P_memory]
            obs = [z[0, 0] for z in self.filter.Z_memory]
            title = "x"
        elif state == "y":
            true = [X.y for X in self.simulator.state_list]
            estimate = [x[1, 0] for x in self.filter.X_memory]
            std = [np.sqrt(x[1, 1]) for x in self.filter.P_memory]
            obs = [z[1, 0] for z in self.filter.Z_memory]
            title = "y"
        elif state == "theta":
            true = [np.arctan2(np.sin(X.theta), np.cos(X.theta)) for X in self.simulator.state_list]
            estimate = [np.arctan2(np.sin(x[2, 0]), np.cos(x[2, 0])) for x in self.filter.X_memory]
            std = [np.sqrt(x[2, 2]) for x in self.filter.P_memory]
            obs = [np.nan for z in self.filter.Z_memory]
            title = "theta"
        elif state == "velocity":
            true = [X.vel for X in self.simulator.state_list]
            estimate = [x[3, 0] for x in self.filter.X_memory]
            std = [np.sqrt(x[3, 3]) for x in self.filter.P_memory]
            obs = [z[2, 0] if z.shape[0] == 3 else np.nan for z in self.filter.Z_memory]
            title = "velocity"

        true = true[self.eval_start_idx : self.eval_end_idx + 1]
        estimate = estimate[self.eval_start_idx : self.eval_end_idx + 1]
        std = std[self.eval_start_idx : self.eval_end_idx + 1]
        obs = obs[self.eval_start_idx : self.eval_end_idx + 1]
        plt.figure(figsize=(10, 10))
        plt.title(title)
        plt.plot(self.eval_times, true, label="true", color="red")
        plt.plot(self.eval_times, estimate, label="estimate", color="blue")
        plt.fill_between(
            self.eval_times,
            np.array(estimate) - np.array(std),
            np.array(estimate) + np.array(std),
            alpha=0.2,
            label="1sigma",
            color="blue",
        )
        plt.fill_between(
            self.eval_times,
            np.array(estimate) - 2 * np.array(std),
            np.array(estimate) + 2 * np.array(std),
            alpha=0.2,
            label="2sigma",
            color="blue",
        )
        plt.scatter(self.eval_times, obs, label="observation", marker="x", color="green", s=10)

        plt.legend()
        if save_dir is None:
            plt.savefig(os.path.join(self.save_dir, f"{state}.png"))
        else:
            plt.savefig(os.path.join(save_dir, f"{state}.png"))
        if show:
            plt.show()
        plt.close()

    def plot_errors(self, state="x", show=True, save_dir=None):
        if state == "x":
            error = [X[0, 0] - true_state.x for X, true_state in zip(self.filter.X_memory, self.simulator.state_list)]
            std = [np.sqrt(x[0, 0]) for x in self.filter.P_memory]
            obs = [z[0, 0] - true_state.x if z.shape[0] == 3 else np.nan for z, true_state in zip(self.filter.Z_memory, self.simulator.state_list)]
            title = "x error"
        elif state == "y":
            error = [X[1, 0] - true_state.y for X, true_state in zip(self.filter.X_memory, self.simulator.state_list)]
            std = [np.sqrt(x[1, 1]) for x in self.filter.P_memory]
            obs = [z[1, 0] - true_state.y if z.shape[0] == 3 else np.nan for z, true_state in zip(self.filter.Z_memory, self.simulator.state_list)]
            title = "y error"
        elif state == "theta":
            error = [
                X[2, 0] - np.arctan2(np.sin(true_state.theta), np.cos(true_state.theta))
                for X, true_state in zip(self.filter.X_memory, self.simulator.state_list)
            ]
            std = [np.sqrt(x[2, 2]) for x in self.filter.P_memory]
            obs = [np.nan for z in self.filter.Z_memory]
            title = "theta error"
        elif state == "velocity":
            error = [X[3, 0] - true_state.vel for X, true_state in zip(self.filter.X_memory, self.simulator.state_list)]
            std = [np.sqrt(x[3, 3]) for x in self.filter.P_memory]
            obs = [(z[2, 0] - true_state.vel) if z.shape[0] == 3 else np.nan for z, true_state in zip(self.filter.Z_memory, self.simulator.state_list)]
            title = "velocity error"

        error = error[self.eval_start_idx : self.eval_end_idx + 1]
        std = std[self.eval_start_idx : self.eval_end_idx + 1]
        obs = obs[self.eval_start_idx : self.eval_end_idx + 1]

        plt.figure(figsize=(10, 10))
        plt.title(title)
        plt.xlabel("time [s]")
        plt.hlines(0, self.eval_times[0], self.eval_times[-1], color="black", linestyle="dashed")
        plt.plot(self.eval_times, error, label="error", color="blue")
        plt.scatter(self.eval_times, obs, label="observation", marker="x", color="green", s=10)
        plt.fill_between(
            self.eval_times,
            np.array(error) - np.array(std),
            np.array(error) + np.array(std),
            alpha=0.2,
            label="1sigma",
            color="blue",
        )
        plt.fill_between(
            self.eval_times,
            np.array(error) - 2 * np.array(std),
            np.array(error) + 2 * np.array(std),
            alpha=0.2,
            label="2sigma",
            color="blue",
        )

        plt.legend()
        if save_dir is None:
            plt.savefig(os.path.join(self.save_dir, f"{state}_error.png"))
        else:
            plt.savefig(os.path.join(save_dir, f"{state}_error.png"))
        if show:
            plt.show()
        plt.close()

    def plot_sigmas(self, show=True, save_dir=None):
        plt.figure(figsize=(10, 10))
        plt.title("Sigmas")
        plt.plot(
            self.eval_times,
            [np.sqrt(x[0, 0]) for x in self.filter.Q_memory][self.eval_start_idx : self.eval_end_idx + 1],
            label="sigma_ww",
        )
        plt.plot(
            self.eval_times,
            [np.sqrt(x[1, 1]) for x in self.filter.Q_memory][self.eval_start_idx : self.eval_end_idx + 1],
            label="sigma_aa",
        )

        ymin, ymax = plt.ylim()
        for label, node_link_label in zip(["before link", "target node", "after link"], [1, 2, 3]):
            plt.fill_between(
                self.eval_times,
                ymin,
                ymax,
                where=(
                    np.array(self.in_node_link_labels)[self.eval_start_idx : self.eval_end_idx + 1] == node_link_label
                ),
                alpha=0.2,
                label=f"in {label}",
            )
        plt.legend()
        if save_dir is None:
            plt.savefig(os.path.join(self.save_dir, "sigmas.png"))
        else:
            plt.savefig(os.path.join(save_dir, "sigmas.png"))
        if show:
            plt.show()
        plt.close()

    def plot_covariance(self, show=True, save_dir=None):
        plt.figure(figsize=(10, 10))
        plt.title("Covariance")
        plt.plot(
            self.eval_times,
            [np.sqrt(x[0, 0]) for x in self.filter.P_memory][self.eval_start_idx : self.eval_end_idx + 1],
            label="x",
        )
        plt.plot(
            self.eval_times,
            [np.sqrt(x[1, 1]) for x in self.filter.P_memory][self.eval_start_idx : self.eval_end_idx + 1],
            label="y",
        )
        plt.plot(
            self.eval_times,
            [np.sqrt(x[2, 2]) for x in self.filter.P_memory][self.eval_start_idx : self.eval_end_idx + 1],
            label="theta",
        )
        plt.plot(
            self.eval_times,
            [np.sqrt(x[3, 3]) for x in self.filter.P_memory][self.eval_start_idx : self.eval_end_idx + 1],
            label="velocity",
        )

        ymin, ymax = plt.ylim()
        for label, node_link_label in zip(["before link", "target node", "after link"], [1, 2, 3]):
            plt.fill_between(
                self.eval_times,
                ymin,
                ymax,
                where=(
                    np.array(self.in_node_link_labels)[self.eval_start_idx : self.eval_end_idx + 1] == node_link_label
                ),
                alpha=0.2,
                label=f"in {label}",
            )

        plt.legend()
        if save_dir is None:
            plt.savefig(os.path.join(self.save_dir, "covariance.png"))
        else:
            plt.savefig(os.path.join(save_dir, "covariance.png"))
        if show:
            plt.show()
        plt.close()

    def plot_all(self, show=False, save_dir=None):
        self.visualize_map(show=show, save_dir=save_dir, draw_result=True)
        self.plot_existance_prob(show=show, save_dir=save_dir)
        self.plot_errors("x", show=show, save_dir=save_dir)
        self.plot_errors("y", show=show, save_dir=save_dir)
        self.plot_state("theta", show=show, save_dir=save_dir)
        self.plot_state("velocity", show=show, save_dir=save_dir)
        self.plot_sigmas(show=show, save_dir=save_dir)
        self.plot_covariance(show=show, save_dir=save_dir)


if __name__ == "__main__":
    seed = 42
    np.random.seed(seed)
    plt.clf()
    
    map = MipMap(config_dir_path="/home/iml-n-5/sim_2dEKF/core/config/kashiwa_3x3", link_width=5.5)
    route_list = [1, 4, 5, 8, 9]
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
        # SensorPlacement(type_name="Camera", node_id=2, angle=2 *np.pi),
        # SensorPlacement(type_name="Camera", node_id=5, angle=np.pi),
        # SensorPlacement(type_name="Radar", node_id=5, angle=np.pi),
        SensorPlacement(type_name="LiDAR", node_id=5, angle=np.pi),
        # SensorPlacement(type_name="LiDAR", node_id=5, angle=np.pi),
    ]
    exp = BaseTrial(m, s, target_node_id=5)
    # exp.visualize_map(draw_result=False)
    save_dir = os.path.join("plot", os.path.splitext(os.path.basename(__file__))[0])
    os.makedirs(save_dir, exist_ok=True)
    exp.run()
    exp.plot_all(save_dir=save_dir, show=False)

    print(exp.metrics["prob_error"])
