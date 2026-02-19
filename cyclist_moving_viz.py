import bisect
from copy import copy
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from core.map_constructor import BaseMap, GridMap, Link, Node, Point

from select_route import GridMapRouteGenerator

plt.style.use("default")
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 24
plt.rcParams['axes.axisbelow'] = True
plt.tight_layout()


np.random.seed(0)

@dataclass
class TP_State:
    x: float
    y: float
    theta: float
    vel: float
    accel: float = 0.0
    yaw_rate: float = 0.0
    in_node_idx: int = -1
    in_link_idx: tuple[int, int] = (-1, -1)


@dataclass(init=False)
class StraightLine:
    start: Point
    goal: Point
    theta: float
    length: float
    in_node_idx: int = -1
    in_link_idx: tuple[int, int] = (-1, -1)

    def __init__(self, start: Point, goal: Point, in_node_idx: int = -1, in_link_idx: tuple[int, int] = (-1, -1)):
        self.start = start
        self.goal = goal
        self.theta = np.arctan2(goal.y - start.y, goal.x - start.x)
        self.length = np.linalg.norm(np.array([start.x, start.y]) - np.array([goal.x, goal.y]))
        self.in_node_idx = in_node_idx
        self.in_link_idx = in_link_idx

    def calc_point_from_length(self, length: float):
        assert length >= 0, "length should be positive"
        assert length <= self.length, "length should be smaller than line length"
        return TP_State(
            self.start.x + length * np.cos(self.theta), self.start.y + length * np.sin(self.theta), self.theta, None, None, 0
        )


@dataclass(init=False)
class Arc:
    start: Point
    theta1: float
    goal: Point
    theta2: float
    center: Point
    radius: float
    length: float
    in_node_idx: int = -1
    in_link_idx: tuple[int, int] = (-1, -1)

    def __init__(
        self,
        start: Point,
        goal: Point,
        opposite_center: Point,
        in_node_idx: int = -1,
        in_link_idx: tuple[int, int] = (-1, -1),
    ):
        self.start = start
        self.goal = goal
        
        # get arc center from opposite center (node center)
        oc2s = np.array([start.x - opposite_center.x, start.y - opposite_center.y])
        oc2g = np.array([goal.x - opposite_center.x, goal.y - opposite_center.y])
        oc2c = oc2s + oc2g
        
        self.center = Point(opposite_center.x + oc2c[0], opposite_center.y + oc2c[1])
        self.theta1 = np.arctan2(start.y - self.center.y, start.x - self.center.x)
        self.theta2 = np.arctan2(goal.y - self.center.y, goal.x - self.center.x)
        self.radius = np.linalg.norm(np.array([start.x, start.y]) - np.array([self.center.x, self.center.y]))
        self.length = self.radius * (abs(self.theta2 - self.theta1) % np.pi)
        self.in_node_idx = in_node_idx
        self.in_link_idx = in_link_idx

    def calc_point_from_angle(self, delta_theta: float):
        assert delta_theta >= 0, "delta_theta should be positive"
        assert (
            delta_theta <= abs(self.theta2 - self.theta1) % np.pi
        ), "delta_theta should be smaller than abs(theta2 - theta1)"
        if abs(self.theta2 - self.theta1) < np.pi:
            if self.theta1 < self.theta2:
                theta = self.theta1 + delta_theta
                tp_theta = theta + np.pi / 2
                return TP_State(
                    self.center.x + self.radius * np.cos(theta),
                    self.center.y + self.radius * np.sin(theta),
                    tp_theta,
                    None,
                    accel=None,
                    yaw_rate= 1 / self.radius,
                )
            else:
                theta = self.theta1 - delta_theta
                tp_theta = theta - np.pi / 2
                return TP_State(
                    self.center.x + self.radius * np.cos(theta),
                    self.center.y + self.radius * np.sin(theta),
                    tp_theta,
                    None,
                    accel=None,
                    yaw_rate= - 1 / self.radius,
                )
        else:
            if self.theta1 < self.theta2:
                theta = self.theta1 - delta_theta
                tp_theta = theta - np.pi / 2
                return TP_State(
                    self.center.x + self.radius * np.cos(theta),
                    self.center.y + self.radius * np.sin(theta),
                    tp_theta,
                    None,
                    accel=None,
                    yaw_rate= - 1 / self.radius,
                )
            else:
                theta = self.theta1 + delta_theta
                tp_theta = theta + np.pi / 2
                return TP_State(
                    self.center.x + self.radius * np.cos(theta),
                    self.center.y + self.radius * np.sin(theta),
                    tp_theta,
                    None,
                    accel=None,
                    yaw_rate= 1 / self.radius,
                )

    def calc_point_from_length(self, length: float):
        assert length >= 0, "length should be positive"
        assert length <= self.length, "length should be smaller than radius * abs(theta2 - theta1)"
        delta_theta = length / self.radius
        return self.calc_point_from_angle(delta_theta)


def get_color_division(num_colors: int):
    """
    Get a list of colors for plotting.
    :param num_colors: Number of colors to generate.
    :return: List of colors.
    """
    color_list = []
    for i in range(num_colors):
        # rainbow
        color = plt.cm.hsv(i / num_colors)
        color_list.append(color)
    return color_list


class MovingSimulator:
    def __init__(
        self,
        map: BaseMap,
        dt: float,
        init_state: TP_State,
        node_id_list: list[int],
        tp_type: str,
        is_dangerous: bool,
        is_connected: bool,
    ):
        self.dt = dt
        self.map = map
        self.init_point = Point(init_state.x, init_state.y)
        self.state_list = [init_state]
        self.node_id_list = node_id_list
        self.tp_type = tp_type
        self.is_connected = is_connected
        
        if tp_type == "pedestrian":
            self.desired_vel = 6.0 * (1000 / 3600)
            self.desired_accel = 1.0
            self.desired_decel = 1.0
            self.sigma_aa = 0.1
            self.enter_node_vel = self.desired_vel
            self.length = 0.5
        elif tp_type == "cyclist":
            self.desired_vel = 15.0 * (1000 / 3600)
            self.desired_accel = 0.3
            self.desired_decel = 0.4
            self.sigma_aa = 1.0
            self.length = 1.5
            if is_dangerous:
                self.enter_node_vel = self.desired_vel
            else:
                self.enter_node_vel = 3.0
        elif tp_type == "automobile":
            self.desired_vel = 30.0 * (1000 / 3600)
            self.desired_accel = 0.65
            self.desired_decel = 0.95
            self.sigma_aa = 1.0
            self.length = 4.0
            if is_dangerous:
                self.enter_node_vel = self.desired_vel
            else:
                self.enter_node_vel = 3.0
        else:
            raise ValueError("tp_type should be pedestrian, cyclist or automobile")
        
        self.generate_trajectory()
        self.generate_state_timestamp()

    def generate_trajectory(self):
        self.trajectory_list = []
        self.trajectory_offset_list = [0]
        last_goal = None
        last_angle = None
        for i in range(len(self.node_id_list) - 1):
            current_node: Node = self.map.nodes[self.node_id_list[i]]
            next_node: Node = self.map.nodes[self.node_id_list[i + 1]]
            senior2junior = current_node.id < next_node.id
            
            # trajectory in node
            if i == 0:
                if senior2junior:
                    goal = self.map.links[(current_node.id, next_node.id)].entrance_point
                else:
                    goal = self.map.links[(next_node.id, current_node.id)].exit_point
                trajectory = StraightLine(self.init_point, goal, in_node_idx=current_node.id)
                self.trajectory_list.append(trajectory)
                self.trajectory_offset_list.append(trajectory.length)

            else:
                if senior2junior:
                    start = last_goal
                    goal = self.map.links[(current_node.id, next_node.id)].entrance_point
                else:
                    start = last_goal
                    goal = self.map.links[(next_node.id, current_node.id)].exit_point
                # check straight or curve
                angle = np.arctan2(goal.y - start.y, goal.x - start.x)
                if (abs((angle % np.pi) - (last_angle % np.pi)) % np.pi < (10 /180) * np.pi):
                    trajectory = StraightLine(start, goal, in_node_idx=current_node.id)
                else:
                    trajectory = Arc(start, goal, current_node.center, in_node_idx=current_node.id)
                self.trajectory_list.append(trajectory)
                self.trajectory_offset_list.append(self.trajectory_offset_list[-1] + trajectory.length)

            # trajectory in link
            if senior2junior:
                start = self.map.links[(current_node.id, next_node.id)].entrance_point
                goal = self.map.links[(current_node.id, next_node.id)].exit_point
                trajectory = StraightLine(start, goal, in_link_idx=(current_node.id, next_node.id))
            else:
                start = self.map.links[(next_node.id, current_node.id)].exit_point
                goal = self.map.links[(next_node.id, current_node.id)].entrance_point
                trajectory = StraightLine(start, goal, in_link_idx=(next_node.id, current_node.id))
            self.trajectory_list.append(trajectory)
            self.trajectory_offset_list.append(self.trajectory_offset_list[-1] + trajectory.length)
            last_goal = goal
            last_angle = trajectory.theta

    def generate_state_timestamp(self):
        max_offset = self.trajectory_offset_list[-1]
        now_offset = 1e-17
        last_X = self.state_list[-1]
        # FIXME: for journal
        last_X.vel = self.desired_vel
        last_X.accel = 0
        last_X.yaw_rate = 0
        self.state_list[-1] = last_X
        
        while now_offset < max_offset:
            now_offset += self.dt * last_X.vel
            now_component_idx = bisect.bisect_left(self.trajectory_offset_list, now_offset)
            if now_component_idx > len(self.trajectory_list):
                break
            now_component = self.trajectory_list[now_component_idx - 1]
            if now_component_idx == len(self.trajectory_list):
                next_component = None
            else:
                next_component = self.trajectory_list[now_component_idx]
            
            now_X = now_component.calc_point_from_length(
                now_offset - self.trajectory_offset_list[now_component_idx - 1]
            )
            now_X: TP_State
            
            # calc accel
            # if next_component is not None:
            #     if now_component.in_node_idx != -1:  # now in node
            #         if last_X.vel < self.desired_vel:
            #             acc = self.desired_accel
            #         else:
            #             acc = 0
            #     else:  # now in link
            #         necessary_dist_for_decel = (last_X.vel ** 2 - self.enter_node_vel ** 2) / (2 * self.desired_decel)
            #         dist_to_next = self.trajectory_offset_list[now_component_idx] - now_offset
            #         if dist_to_next < necessary_dist_for_decel:
            #             acc = -self.desired_decel
            #         else:
            #             if last_X.vel < self.desired_vel:
            #                 acc = self.desired_accel
            #             else:
            #                 acc = 0
            # else:
            #     if last_X.vel < self.desired_vel:
            #         acc = self.desired_accel
            #     else:
            #         acc = 0
            # 
            # now_X.vel = last_X.vel + acc * self.dt
            
            # FIXME: for journal
            now_X.vel = self.desired_vel
            now_X.accel = 0
            now_X.yaw_rate *= self.desired_vel
            if (now_X.theta - last_X.theta) > np.pi:
                now_X.yaw_rate = (now_X.theta - last_X.theta - 2 * np.pi) / self.dt
            elif (now_X.theta - last_X.theta) < -np.pi:
                now_X.yaw_rate = (now_X.theta - last_X.theta + 2 * np.pi) / self.dt
            else:
                now_X.yaw_rate = (now_X.theta - last_X.theta) / self.dt
            
            # debug
            # if now_component.in_node_idx != -1:
            #     print(now_X.theta, (now_X.theta - last_X.theta) / self.dt, now_X.yaw_rate)
            
            if now_component.in_node_idx == -1:
                now_X.in_link_idx = now_component.in_link_idx
            else:
                now_X.in_node_idx = now_component.in_node_idx
            self.state_list.append(now_X)
            last_X = now_X

    def __len__(self):
        return len(self.state_list)

    def plot_random_walk_xy(self):
        fig, ax = plt.subplots(figsize=(10, 10))
        plt.gca().set_aspect("equal", adjustable="datalim")
        for link in self.map.links.values():
            link: Link
            r = link.corner.viz_poly
            r.set_color("blue")
            r = copy(r)
            ax.add_patch(r)
        for node in self.map.nodes.values():
            node: Node
            r = node.corner.viz_poly
            r.set_color("red")
            r = copy(r)
            # plt.text(node.center.x, node.center.y, node.id, color="blue", fontsize=10, ha="center", va="center")
            ax.add_patch(r)
        # try:
        #     ax.set_title(
        #         f"{self.map.y_num}x{self.map.x_num} Grid Map\nLink Length={self.map.link_length}, Link Width={self.map.link_width}"
        #     )
        # except AttributeError:
        #     ax.set_title("Mip Map")
        plt.grid()
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        # plot arrow
        r = GridMapRouteGenerator(3, 3)
        colors = get_color_division(10)
        for _ in range(10):
            route_list, target_node = r.route_generate()
            self.node_id_list = route_list
            print(route_list)
            init_state = TP_State(
                x=self.map.nodes[route_list[0]].center.x,
                y=self.map.nodes[route_list[0]].center.y,
                theta=0,
                vel=0,
                in_node_idx=route_list[0],
                in_link_idx=(-1, -1),
            )
            self.state_list = [init_state]
            self.init_point = Point(init_state.x, init_state.y)
            self.generate_trajectory()
            self.generate_state_timestamp()
            
            print(len(self.state_list))
            
            color = colors[_]

            for i in range(len(self.state_list) - 1)[::5]:
                X = self.state_list[i]
                next_X = self.state_list[i + 1]
                plt.arrow(
                    X.x,
                    X.y,
                    (next_X.x - X.x) * 0.9,
                    (next_X.y - X.y) * 0.9,
                    head_width=1.5,
                    head_length=1.5,
                    fc=color,
                    ec=color
                )

        plt.savefig("random_walk.png", dpi=300)
        plt.close()

    def plot_xy(self):
        fig, ax = plt.subplots(figsize=(10, 10))
        plt.gca().set_aspect("equal", adjustable="datalim")
        for link in self.map.links.values():
            link: Link
            r = link.corner.viz_poly
            r.set_color("blue")
            r = copy(r)
            ax.add_patch(r)
        for node in self.map.nodes.values():
            node: Node
            r = node.corner.viz_poly
            r.set_color("red")
            r = copy(r)
            # plt.text(node.center.x, node.center.y, node.id, color="blue", fontsize=10, ha="center", va="center")
            ax.add_patch(r)
        # try:
        #     ax.set_title(
        #         f"{self.map.y_num}x{self.map.x_num} Grid Map\nLink Length={self.map.link_length}, Link Width={self.map.link_width}"
        #     )
        # except AttributeError:
        #     ax.set_title("Mip Map")
        plt.grid()
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        # plot arrow
        for i in range(len(self.state_list) - 1)[::5]:
            X = self.state_list[i]
            next_X = self.state_list[i + 1]
            plt.arrow(
                X.x,
                X.y,
                (next_X.x - X.x) * 0.9,
                (next_X.y - X.y) * 0.9,
                width=0.3,
                head_width=1.0,
                head_length=1.0,
                fc="k",
                ec="k",
            )
        # plt.show()
        # plt.grid()
        plt.xticks(np.arange(0, 80, 10))
        plt.yticks(np.arange(0, 80, 10))
        plt.xlim(30, 70)
        plt.ylim(30, 70)
        plt.savefig(f"moving_simulator_{self.tp_type}.png", dpi=300)
        plt.close()
    
    def plot_vel(self):
        plt.figure(figsize=(10, 10))
        ax = plt.axes()
        ax.set_title("Velocity")
        ax.set_xlabel("time [s]")
        ax.set_ylabel("velocity [m/s]")
        plt.plot([self.dt * i for i in range(len(self.state_list))], [X.vel for X in self.state_list])
        plt.show()


if __name__ == "__main__":
    map = GridMap(50.0, 5.5, 3, 3)
    route = [1, 4, 5, 8]
    tp_type = "cyclist"
    simulator = MovingSimulator(
        map=map,
        dt=0.1,
        init_state=TP_State(x=map.nodes[route[0]].center.x, y=map.nodes[route[0]].center.y, theta=0, vel=0),
        node_id_list=route,
        tp_type=tp_type,
        is_dangerous=False,
        is_connected=True,
    )
    
    simulator.plot_xy()
    # simulator.plot_vel()
    # simulator.plot_random_walk_xy()
