import os
import json
from copy import copy
from dataclasses import dataclass

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
try:
    from core.enu_transformation import ENU
except ModuleNotFoundError:
    from enu_transformation import ENU

plt.style.use("ggplot")
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 14


@dataclass
class Point:
    x: float
    y: float

    def __add__(self, other):
        return Point(self.x + other.x, self.y + other.y)

    def __sub__(self, other):
        return Point(self.x - other.x, self.y - other.y)


def check_intersection(p1: Point, p2: Point, p3: Point, p4: Point):
    tc1 = (p1.x - p2.x) * (p3.y - p1.y) + (p1.y - p2.y) * (p1.x - p3.x)
    tc2 = (p1.x - p2.x) * (p4.y - p1.y) + (p1.y - p2.y) * (p1.x - p4.x)
    td1 = (p3.x - p4.x) * (p1.y - p3.y) + (p3.y - p4.y) * (p3.x - p1.x)
    td2 = (p3.x - p4.x) * (p2.y - p3.y) + (p3.y - p4.y) * (p3.x - p2.x)
    return tc1 * tc2 < 0 and td1 * td2 < 0


@dataclass(init=False)
class Corner:
    lb: Point
    lt: Point
    rt: Point
    rb: Point

    def __init__(self, lb: Point, lt: Point, rt: Point, rb: Point) -> None:
        self.lb = lb
        self.lt = lt
        self.rt = rt
        self.rb = rb
        pts = np.array([[self.lb.x, self.lb.y], [self.lt.x, self.lt.y], [self.rt.x, self.rt.y], [self.rb.x, self.rb.y]])
        self.viz_poly = patches.Polygon(pts, color="red", alpha=0.2)

    def in_corner(self, x, y):
        """
        check if the point is in the corner using cross product
        """
        lb = np.array([self.lb.x, self.lb.y, 0])
        lt = np.array([self.lt.x, self.lt.y, 0])
        rt = np.array([self.rt.x, self.rt.y, 0])
        rb = np.array([self.rb.x, self.rb.y, 0])
        p = np.array([x, y, 0])

        v1 = np.cross(lb - lt, p - lt)
        v2 = np.cross(lt - rt, p - rt)
        v3 = np.cross(rt - rb, p - rb)
        v4 = np.cross(rb - lb, p - lb)
        return (v1[2] >= 0 and v2[2] >= 0 and v3[2] >= 0 and v4[2] >= 0) or (
            v1[2] <= 0 and v2[2] <= 0 and v3[2] <= 0 and v4[2] <= 0
        )


@dataclass
class Node:
    id: int
    center: Point
    corner: Corner
    entrance_point_list: list[Point]


@dataclass(init=False)
class Link:
    senior_node: Node
    entrance_point: Point
    junior_node: Node
    exit_point: Point
    id: tuple[int, int]
    corner: Corner
    theta: float
    base_waypoints: list[Point]

    def __init__(self, senior_node: Node, junior_node: Node, id: tuple[int, int]) -> None:
        self.senior_node = senior_node
        self.junior_node = junior_node
        self.id = id
        self.entrance_point = Point(0, 0)
        self.exit_point = Point(0, 0)

        # get link corner from inward node corner
        tmp_corner = []
        for corner, buf_point in zip([senior_node.corner, junior_node.corner], [self.entrance_point, self.exit_point]):
            for p1, p2 in zip(
                [corner.lb, corner.lt, corner.rt, corner.rb], [corner.lt, corner.rt, corner.rb, corner.lb]
            ):
                if check_intersection(p1, p2, senior_node.center, junior_node.center):
                    tmp_corner.append(p1)
                    tmp_corner.append(p2)
                    buf_point.x = (p1.x + p2.x) / 2
                    buf_point.y = (p1.y + p2.y) / 2
                    break
        # sort corners as clockwise
        tmp_corner.sort(key=lambda x: np.arctan2(x.y - junior_node.center.y, x.x - junior_node.center.x))
        self.corner = Corner(tmp_corner[0], tmp_corner[1], tmp_corner[2], tmp_corner[3])
        # append node entrance point
        senior_node.entrance_point_list.append(self.entrance_point)
        junior_node.entrance_point_list.append(self.exit_point)
        # calculate link theta from entrance point to exit point
        self.theta = np.arctan2(self.exit_point.y - self.entrance_point.y, self.exit_point.x - self.entrance_point.x)
        # calc base waypoints
        self.base_waypoints = []
        link_length = np.sqrt(
            (self.exit_point.x - self.entrance_point.x) ** 2 + (self.exit_point.y - self.entrance_point.y) ** 2
        )
        unit_vec = Point(np.cos(self.theta), np.sin(self.theta))
        for i in range(int(link_length * 10)):
            point = self.entrance_point + Point(unit_vec.x * i / 10, unit_vec.y * i / 10)
            self.base_waypoints.append(point)


class BaseMap:
    def __init__(self) -> None:
        pass

    def find_nearest_link(self, point: Point) -> Link:
        pass

    def find_nearest_node(self, point: Point) -> Node:
        pass

    def is_node_visible_from_node(self, from_node_id: int, to_node_id: int) -> bool:
        pass

    def is_link_visible_from_node(self, from_node_id: int, to_link_id: tuple[int, int]) -> bool:
        pass

    def visualize(self):
        pass


class GridMap(BaseMap):
    def __init__(self, link_length, link_width, x_num, y_num):
        self.link_length = link_length
        self.link_width = link_width
        self.x_num = x_num
        self.y_num = y_num
        self.links = {}
        self.nodes = {}

        # add nodes
        # first
        # current_index = 0
        # center = Point(0, -100)
        # corner = Corner(
        #     lb=Point(-self.link_width / 2, -100 - self.link_width / 2),
        #     lt=Point(-self.link_width / 2, -100 + self.link_width / 2),
        #     rt=Point(self.link_width / 2, -100 + self.link_width / 2),
        #     rb=Point(self.link_width / 2, -100 - self.link_width / 2),
        # )
        # current_node = Node(current_index, center, corner)
        # self.nodes[current_index] = current_node

        for i in range(self.x_num):
            for j in range(self.y_num):
                current_index = i * self.y_num + j + 1
                center = Point(i * self.link_length, j * self.link_length)
                corner = Corner(
                    lb=Point(i * self.link_length - self.link_width / 2, j * self.link_length - self.link_width / 2),
                    lt=Point(i * self.link_length - self.link_width / 2, j * self.link_length + self.link_width / 2),
                    rt=Point(i * self.link_length + self.link_width / 2, j * self.link_length + self.link_width / 2),
                    rb=Point(i * self.link_length + self.link_width / 2, j * self.link_length - self.link_width / 2),
                )
                current_node = Node(current_index, center, corner, [])
                self.nodes[current_index] = current_node

        # add links
        # self.links[(0, 1)] = Link(
        #     self.nodes[0], self.nodes[1], (0, 1)
        # )
        for i in range(self.x_num):
            for j in range(self.y_num):
                current_index = i * self.y_num + j + 1
                current_node = self.nodes[current_index]
                # add link to the upper node
                if j < self.y_num - 1:
                    upper_node = self.nodes[current_index + 1]
                    self.links[(current_index, current_index + 1)] = Link(
                        current_node, upper_node, (current_index, current_index + 1)
                    )
                # add link to the right node
                if i < self.x_num - 1:
                    right_node = self.nodes[current_index + self.y_num]
                    self.links[current_index, current_index + self.y_num] = Link(
                        current_node, right_node, (current_index, current_index + self.y_num)
                    )

        # generate all base_waypoints
        self.base_waypoints: list[Point] = []
        self.base_waypoints_labels: list[tuple[int, int]] = []
        for link in self.links.values():
            link: Link
            self.base_waypoints += link.base_waypoints
            self.base_waypoints_labels += [link.id] * len(link.base_waypoints)
        self.base_waypoints = np.array([[point.x, point.y] for point in self.base_waypoints])

        # generate all node centers
        self.node_centers: list[Point] = []
        for node in self.nodes.values():
            node: Node
            self.node_centers.append(node.center)
        self.node_centers = np.array([[point.x, point.y] for point in self.node_centers])

    def find_nearest_link(self, point: Point) -> Link:
        """
        find the nearest link from the point
        """
        pt = np.array([point.x, point.y])
        dist = np.linalg.norm(self.base_waypoints - pt, axis=1)
        min_dist = np.min(dist)
        nearest_index = np.argmin(dist)
        return self.links[tuple(self.base_waypoints_labels[nearest_index])], min_dist

    def find_nearest_node(self, point: Point) -> Node:
        """
        find the nearest node from the point
        """
        pt = np.array([point.x, point.y])
        dist = np.linalg.norm(self.node_centers - pt, axis=1)
        min_dist = np.min(dist)
        nearest_index = np.argmin(dist)
        return self.nodes[nearest_index + 1], min_dist

    def is_node_visible_from_node(self, from_node_id: int, to_node_id: int) -> bool:
        """
        check if the node is visible from the node
        """
        from_node = self.nodes[from_node_id]
        to_node = self.nodes[to_node_id]
        if from_node.center.x == to_node.center.x or from_node.center.y == to_node.center.y:
            return True
        else:
            return False

    def is_link_visible_from_node(self, from_node_id: int, to_link_id: tuple[int, int]) -> bool:
        """
        check if the link is visible from the node
        """
        from_node = self.nodes[from_node_id]
        to_link = self.links[to_link_id]
        if from_node.center.x == to_link.entrance_point.x or from_node.center.y == to_link.entrance_point.y:
            return True
        else:
            return False

    def visualize(self):
        plt.figure(figsize=(10, 10))
        ax = plt.axes()
        plt.gca().set_aspect("equal", adjustable="datalim")
        for link in self.links.values():
            link: Link
            r = link.corner.viz_poly
            r = copy(r)
            ax.add_patch(r)
            plt.plot(
                [link.entrance_point.x, link.exit_point.x],
                [link.entrance_point.y, link.exit_point.y],
                color="black",
                marker="o",
                markersize=1,
                linestyle="dotted",
            )
        for node in self.nodes.values():
            node: Node
            r = node.corner.viz_poly
            r.set_color("blue")
            r = copy(r)
            plt.text(node.center.x, node.center.y, node.id, color="blue", fontsize=10, ha="center", va="center")
            for entrance_point in node.entrance_point_list:
                plt.scatter(entrance_point.x, entrance_point.y, color="black", marker="*", s=50)
            ax.add_patch(r)
        ax.set_title(
            f"{self.y_num}x{self.x_num} One-way Map" #\nLink Length={self.link_length}, Link Width={self.link_width}"
        )
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        plt.savefig("grid_map.png")
        plt.show()
        plt.close()


class MipMap(BaseMap):
    def __init__(self, config_dir_path: str, link_width: float = 4.5) -> None:
        self.link_width = link_width

        orig_pts_path = os.path.join(config_dir_path, "origin_point.csv")
        with open(orig_pts_path, "r") as f:
            orig_pts = map(float, f.readline().split(","))  # lon, lat, alt, geoid_height
        enu_transformer = ENU(*orig_pts)

        # add nodes
        self.nodes: dict[int, Node] = {}
        node_pts_path = os.path.join(config_dir_path, "node_position.csv")
        with open(node_pts_path, "r") as f:
            for line in f.readlines():
                node_id, lon, lat, alt, other = line.split(",")
                node_id = int(node_id)
                lon = float(lon)
                lat = float(lat)
                alt = float(alt)
                x, y, z = enu_transformer.in_trans(lon, lat, alt)
                center = Point(x, y)
                corner = Corner(
                    lb=Point(x - self.link_width / 2, y - self.link_width / 2),
                    lt=Point(x - self.link_width / 2, y + self.link_width / 2),
                    rt=Point(x + self.link_width / 2, y + self.link_width / 2),
                    rb=Point(x + self.link_width / 2, y - self.link_width / 2),
                )  # temporary
                current_node = Node(node_id, center, corner, [])
                self.nodes[node_id] = current_node

        # add links
        self.links: dict[tuple[int, int], Link] = {}
        link_pts_path = os.path.join(config_dir_path, "link_info.csv")
        with open(link_pts_path, "r") as f:
            for line in f.readlines():
                link_id, senior_node_id, junior_node_id, *others = line.split(",")
                link_id = int(link_id)
                senior_node_id = int(senior_node_id)
                junior_node_id = int(junior_node_id)

                tmp_theta = np.arctan2(
                    self.nodes[junior_node_id].center.y - self.nodes[senior_node_id].center.y,
                    self.nodes[junior_node_id].center.x - self.nodes[senior_node_id].center.x,
                )

                # re-calculate node corners
                for node_id in [senior_node_id, junior_node_id]:
                    old_node = self.nodes[node_id]
                    # calc new node corner
                    c1 = Point(
                        old_node.center.x + np.cos(tmp_theta + np.pi / 4) * self.link_width / 2,
                        old_node.center.y + np.sin(tmp_theta + np.pi / 4) * self.link_width / 2,
                    )
                    c2 = Point(
                        old_node.center.x + np.cos(tmp_theta + np.pi / 2 + np.pi / 4) * self.link_width / 2,
                        old_node.center.y + np.sin(tmp_theta + np.pi / 2 + np.pi / 4) * self.link_width / 2,
                    )
                    c3 = Point(
                        old_node.center.x + np.cos(tmp_theta + np.pi + np.pi / 4) * self.link_width / 2,
                        old_node.center.y + np.sin(tmp_theta + np.pi + np.pi / 4) * self.link_width / 2,
                    )
                    c4 = Point(
                        old_node.center.x + np.cos(tmp_theta + np.pi * 3 / 2 + np.pi / 4) * self.link_width / 2,
                        old_node.center.y + np.sin(tmp_theta + np.pi * 3 / 2 + np.pi / 4) * self.link_width / 2,
                    )
                    tmp_corner = [c1, c2, c3, c4]
                    # sort corners as clockwise
                    tmp_corner.sort(key=lambda x: np.arctan2(x.y - old_node.center.y, x.x - old_node.center.x))
                    # update node corner
                    self.nodes[node_id].corner = Corner(tmp_corner[0], tmp_corner[1], tmp_corner[2], tmp_corner[3])

                self.links[(senior_node_id, junior_node_id)] = Link(
                    self.nodes[senior_node_id], self.nodes[junior_node_id], (senior_node_id, junior_node_id)
                )

        # read visibility info
        visibility_path = os.path.join(config_dir_path, "visible_info.json")
        with open(visibility_path, "r") as f:
            visibility_info = json.load(f)
            self.visibility_info_list = visibility_info["info"]

        # generate all base_waypoints
        self.base_waypoints: list[Point] = []
        self.base_waypoints_labels: list[tuple[int, int]] = []
        for link in self.links.values():
            link: Link
            self.base_waypoints += link.base_waypoints
            self.base_waypoints_labels += [link.id] * len(link.base_waypoints)
        self.base_waypoints = np.array([[point.x, point.y] for point in self.base_waypoints])

        # generate all node centers
        self.node_centers: list[Point] = []
        self.node_centers_labels: list[int] = []
        for node in self.nodes.values():
            node: Node
            self.node_centers.append(node.center)
            self.node_centers_labels.append(node.id)
        self.node_centers = np.array([[point.x, point.y] for point in self.node_centers])

    def find_nearest_link(self, point: Point) -> Link:
        """
        find the nearest link from the point
        """
        pt = np.array([point.x, point.y])
        dist = np.linalg.norm(self.base_waypoints - pt, axis=1)
        min_dist = np.min(dist)
        nearest_index = np.argmin(dist)
        return self.links[tuple(self.base_waypoints_labels[nearest_index])], min_dist

    def find_nearest_node(self, point: Point) -> Node:
        """
        find the nearest node from the point
        """
        pt = np.array([point.x, point.y])
        dist = np.linalg.norm(self.node_centers - pt, axis=1)
        min_dist = np.min(dist)
        nearest_index = np.argmin(dist)
        nearest_node_id = self.node_centers_labels[nearest_index]
        
        return self.nodes[nearest_node_id], min_dist

    def is_node_visible_from_node(self, from_node_id: int, to_node_id: int) -> bool:
        """
        check if the node is visible from the node
        """
        for visible_info in self.visibility_info_list:
            if visible_info["node_id"] == from_node_id:
                return to_node_id in visible_info["visible_node_ids"]

        raise ValueError(f"from_node_id={from_node_id} is not found in visibility_info_list")

    def is_link_visible_from_node(self, from_node_id: int, to_link_id: tuple[int, int]) -> bool:
        """
        check if the link is visible from the node
        """
        to_link_id = list(to_link_id)
        for visible_info in self.visibility_info_list:
            if visible_info["node_id"] == from_node_id:
                return to_link_id in visible_info["visible_link_ids"]

        raise ValueError(f"from_node_id={from_node_id} is not found in visibility_info_list")

    def visualize(self):
        plt.figure(figsize=(10, 10))
        ax = plt.axes()
        plt.gca().set_aspect("equal", adjustable="datalim")
        for link in self.links.values():
            link: Link
            r = link.corner.viz_poly
            r = copy(r)
            ax.add_patch(r)
            plt.plot(
                [link.entrance_point.x, link.exit_point.x],
                [link.entrance_point.y, link.exit_point.y],
                color="black",
                marker="o",
                markersize=1,
                linestyle="dotted",
            )
        for node in self.nodes.values():
            node: Node
            r = node.corner.viz_poly
            r.set_color("blue")
            r = copy(r)
            plt.text(node.center.x, node.center.y, node.id, color="blue", fontsize=10, ha="center", va="center")
            for entrance_point in node.entrance_point_list:
                plt.scatter(entrance_point.x, entrance_point.y, color="black", marker="*", s=50)
            ax.add_patch(r)
        ax.set_title("Kashiwanoha 2-chome Map")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        plt.savefig("kashiwa_map.png")
        plt.show()
        plt.close()


if __name__ == "__main__":
    # grid_map = GridMap(50.0, 4.0, 1, 3)
    # grid_map.visualize()

    kashiwa_map = MipMap(config_dir_path="/home/iml-n-5/sim_2dEKF/core/config/kashiwa_3x3")
    kashiwa_map.visualize()
