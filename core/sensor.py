import numpy as np
try:
    from core.kalman_filter import KalmanFilter
except ModuleNotFoundError:
    from kalman_filter import KalmanFilter


class BaseInfo:
    def __init__(self) -> None:
        pass

    def is_visible(self, x, y):
        raise NotImplementedError

    def observe(self, X, filter: KalmanFilter):
        raise NotImplementedError


class LinkThetaInfo:
    def __init__(self) -> None:
        self.last_Z = None
        pass

    def set_info(self, theta_std, link_theta):
        self.theta_std = theta_std
        self.link_theta = link_theta

    def is_visible(self, x, y):
        return True

    def observe(self, X, filter: KalmanFilter):
        H = np.array([[0, 0, 1, 0]])
        R = np.array([[self.theta_std**2]])
        Z = np.array([[self.link_theta]])

        self.last_Z = Z
        filter.update(Z, R, H)


class BasePosSensor(BaseInfo):
    def __init__(self, pos_std, fps, do_calc_vel=True, do_clac_theta=True) -> None:
        self.pos_std = pos_std
        self.do_calc_vel = do_calc_vel
        self.do_calc_theta = do_clac_theta
        self.fps = fps
        self.last_Z = None

    def is_visible(self, x, y):
        raise NotImplementedError

    def observe(self, X, filter: KalmanFilter):
        if self.last_Z is None:
            H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
            R = np.array([[self.pos_std**2, 0], [0, self.pos_std**2]])
            Z = np.array([[X[0, 0] + np.random.randn() * self.pos_std], [X[1, 0] + np.random.randn() * self.pos_std]])
        
        else:
            calc_vel = np.linalg.norm([X[0, 0] - self.last_Z[0, 0], X[1, 0] - self.last_Z[1, 0]]) / (1 / self.fps)
            calc_theta = np.arctan2(X[1, 0] - self.last_Z[1, 0], X[0, 0] - self.last_Z[0, 0])
            if self.do_calc_vel and self.do_calc_theta:
                H = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
                R = np.array(
                    [
                        [self.pos_std**2, 0, 0, 0],
                        [0, self.pos_std**2, 0, 0],
                        [0, 0, 10**2, 0],
                        [0, 0, 0, (self.pos_std * self.fps) ** 2],
                    ]
                )
                Z = np.array(
                    [
                        [X[0, 0] + np.random.randn() * self.pos_std],
                        [X[1, 0] + np.random.randn() * self.pos_std],
                        [calc_theta],
                        [calc_vel],
                    ]
                )
            elif self.do_calc_vel:
                H = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
                R = np.array(
                    [[self.pos_std**2, 0, 0, ], [0, self.pos_std**2, 0], [0, 0, (self.pos_std * self.fps) ** 2]]
                )
                Z = np.array(
                    [[X[0, 0] + np.random.randn() * self.pos_std], [X[1, 0] + np.random.randn() * self.pos_std], [calc_vel]]
                )
            elif self.do_calc_theta:
                H = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
                R = np.array([[self.pos_std**2, 0, 0], [0, self.pos_std**2, 0], [0, 0, 10**2]])
                Z = np.array(
                    [
                        [X[0, 0] + np.random.randn() * self.pos_std],
                        [X[1, 0] + np.random.randn() * self.pos_std],
                        [calc_theta],
                    ]
                )
            else:
                H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
                R = np.array([[self.pos_std**2, 0], [0, self.pos_std**2]])
                Z = np.array([[X[0, 0] + np.random.randn() * self.pos_std], [X[1, 0] + np.random.randn() * self.pos_std]])

        self.last_Z = Z
        filter.update(Z, R, H)


class BaseVelSensor(BaseInfo):
    def __init__(self, vel_std, fps) -> None:
        self.vel_std = vel_std
        self.fps = fps
        self.last_Z = None

    def is_visible(self, x, y):
        raise NotImplementedError

    def observe(self, X, filter: KalmanFilter):
        if self.last_Z is None:
            H = np.array([[0, 0, 0, 1]])
            R = np.array([[self.vel_std**2]])
            Z = np.array([[X[3, 0] + np.random.randn() * self.vel_std]])
        else:
            H = np.array([[0, 0, 0, 1]])
            R = np.array([[self.vel_std**2]])
            Z = np.array([[X[3, 0] + np.random.randn() * self.vel_std]])

        self.last_Z = Z
        filter.update(Z, R, H)


class BasePosVelSensor(BaseInfo):
    def __init__(self, pos_std, vel_std, fps, do_calc_theta=True) -> None:
        self.pos_std = pos_std
        self.vel_std = vel_std
        self.do_calc_theta = do_calc_theta
        self.fps = fps
        self.last_Z = None

    def is_visible(self, x, y):
        raise NotImplementedError

    def observe(self, X, filter: KalmanFilter):
        if self.last_Z is None:
            H = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
            R = np.array([[self.pos_std**2, 0, 0], [0, self.pos_std**2, 0], [0, 0, self.vel_std**2]])
            Z = np.array(
                [
                    [X[0, 0] + np.random.randn() * self.pos_std],
                    [X[1, 0] + np.random.randn() * self.pos_std],
                    [X[3, 0] + np.random.randn() * self.vel_std],
                ]
            )
        else:
            calc_theta = np.arctan2(X[1, 0] - self.last_Z[1, 0], X[0, 0] - self.last_Z[0, 0])
            if self.do_calc_theta:
                H = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
                R = np.array(
                    [
                        [self.pos_std**2, 0, 0, 0],
                        [0, self.pos_std**2, 0, 0],
                        [0, 0, 10**2, 0],
                        [0, 0, 0, self.vel_std**2],
                    ]
                )
                Z = np.array(
                    [
                        [X[0, 0] + np.random.randn() * self.pos_std],
                        [X[1, 0] + np.random.randn() * self.pos_std],
                        [calc_theta],
                        [X[3, 0] + np.random.randn() * self.vel_std],
                    ]
                )
            else:
                H = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
                R = np.array([[self.pos_std**2, 0, 0], [0, self.pos_std**2, 0], [0, 0, self.vel_std**2]])
                Z = np.array(
                    [
                        [X[0, 0] + np.random.randn() * self.pos_std],
                        [X[1, 0] + np.random.randn() * self.pos_std],
                        [X[3, 0] + np.random.randn() * self.vel_std],
                    ]
                )

        self.last_Z = Z
        filter.update(Z, R, H)


class GNSS(BasePosSensor):
    def __init__(self, pos_std, fps, do_calc_vel=False, do_clac_theta=False) -> None:
        super().__init__(pos_std=4.5, fps=1, do_calc_vel=do_calc_vel, do_clac_theta=do_clac_theta)

    def is_visible(self, x, y):
        return True

    def observe(self, X, filter: KalmanFilter):
        super().observe(X, filter)


class WheelVel(BaseVelSensor):
    def __init__(self, vel_std, fps) -> None:
        super().__init__(vel_std, fps)

    def is_visible(self, x, y):
        return True

    def observe(self, X, filter: KalmanFilter):
        super().observe(X, filter)   


class LiDAR(BasePosSensor):
    def __init__(
        self,
        x,
        y,
        angle=0,
        fov_range=30,
        fov_angle=2 * np.pi,
        color="green",
        pos_std=0.10,
        det_prob=0.95,
        fps=10,
        do_calc_vel=False,
        do_clac_theta=False,
    ) -> None:
        super().__init__(pos_std, fps, do_calc_vel, do_clac_theta)
        self.x = x
        self.y = y
        self.angle = angle
        self.fov_range = fov_range
        self.fov_angle = fov_angle
        self.det_prob = det_prob
        self.color = color

    def is_visible(self, x, y):
        if np.random.rand() < self.det_prob:
            if np.linalg.norm([x - self.x, y - self.y]) < self.fov_range:
                return True
        return False

    def observe(self, X, filter: KalmanFilter):
        super().observe(X, filter)


class Camera(BasePosSensor):
    def __init__(
        self,
        x,
        y,
        angle,
        fov_range=20,
        fov_angle=np.pi/3,
        color="red",
        pos_std=0.75,
        det_prob=1.0,
        fps=10,
        do_calc_vel=False,
        do_clac_theta=False,
    ) -> None:
        super().__init__(pos_std, fps, do_calc_vel, do_clac_theta)
        self.x = x
        self.y = y
        self.angle = angle
        self.fov_range = fov_range
        self.fov_angle = fov_angle
        self.det_prob = det_prob
        self.color = color

    def is_visible(self, x, y):
        if np.random.rand() < self.det_prob:
            if np.linalg.norm([x - self.x, y - self.y]) < self.fov_range:
                sensor2tp = np.arctan2(y - self.y, x - self.x) % (np.pi*2)
                sensor_angle = self.angle % (np.pi*2)

                fov_theta1 = (sensor_angle - self.fov_angle / 2) % (np.pi*2)
                fov_theta2 = (sensor_angle + self.fov_angle / 2) % (np.pi*2)
                if fov_theta1 < fov_theta2:
                    if fov_theta1 < sensor2tp < fov_theta2:
                        return True
                else:
                    if fov_theta1 < sensor2tp or sensor2tp < fov_theta2:
                        return True
        return False

    def observe(self, X, filter: KalmanFilter):
        super().observe(X, filter)


class Radar(BasePosVelSensor):
    def __init__(
        self,
        x,
        y,
        angle,
        fov_range=70,
        fov_angle=(80 / 180) * np.pi,
        color="blue",
        pos_std=0.5,
        vel_std=0.3,
        det_prob=0.5,
        fps=10,
        do_clac_theta=False,
    ) -> None:
        super().__init__(pos_std, vel_std, fps, do_clac_theta)
        self.x = x
        self.y = y
        self.angle = angle
        self.fov_range = fov_range
        self.fov_angle = fov_angle
        self.det_prob = det_prob
        self.color = color

    def is_visible(self, x, y):
        if np.random.rand() < self.det_prob:
            if np.linalg.norm([x - self.x, y - self.y]) < self.fov_range:
                sensor2tp = np.arctan2(y - self.y, x - self.x) % (np.pi*2)
                sensor_angle = self.angle % (np.pi*2)

                fov_theta1 = (sensor_angle - self.fov_angle / 2) % (np.pi*2)
                fov_theta2 = (sensor_angle + self.fov_angle / 2) % (np.pi*2)
                if fov_theta1 < fov_theta2:
                    if fov_theta1 < sensor2tp < fov_theta2:
                        return True
                else:
                    if fov_theta1 < sensor2tp or sensor2tp < fov_theta2:
                        return True
        return False

    def observe(self, X, filter: KalmanFilter):
        super().observe(X, filter)

class RadarWithCAN(BasePosVelSensor):
    def __init__(
        self,
        x,
        y,
        angle,
        fov_range=70,
        fov_angle=(30 / 180) * np.pi,
        color="blue",
        pos_std=0.25,
        vel_std=0.03,
        vel_std_for_filter=0.125,
        pos_res=0.2,
        vel_res=0.25,
        det_prob=0.4,
        fps=10,
        do_clac_theta=False,
    ) -> None:
        super().__init__(pos_std, vel_std, fps, do_clac_theta)
        self.x = x
        self.y = y
        self.angle = angle
        self.fov_range = fov_range
        self.fov_angle = fov_angle
        self.vel_std_for_filter = vel_std_for_filter
        self.pos_res = pos_res
        self.vel_res = vel_res
        self.det_prob = det_prob
        self.color = color

    def is_visible(self, x, y):
        if np.random.rand() < self.det_prob:
            if np.linalg.norm([x - self.x, y - self.y]) < self.fov_range:
                sensor2tp = np.arctan2(y - self.y, x - self.x) % (np.pi*2)
                sensor_angle = self.angle % (np.pi*2)

                fov_theta1 = (sensor_angle - self.fov_angle / 2) % (np.pi*2)
                fov_theta2 = (sensor_angle + self.fov_angle / 2) % (np.pi*2)
                if fov_theta1 < fov_theta2:
                    if fov_theta1 < sensor2tp < fov_theta2:
                        return True
                else:
                    if fov_theta1 < sensor2tp or sensor2tp < fov_theta2:
                        return True
        return False

    def observe(self, X, filter: KalmanFilter):
        if self.last_Z is None:
            H = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
            R = np.array([[self.pos_std**2, 0, 0], [0, self.pos_std**2, 0], [0, 0, self.vel_std_for_filter**2]])
            Z = np.array(
                [
                    [np.round((X[0, 0] + np.random.randn() * self.pos_std) / self.pos_res) * self.pos_res],
                    [np.round((X[1, 0] + np.random.randn() * self.pos_std) / self.pos_res) * self.pos_res],
                    [np.round((X[3, 0] + np.random.randn() * self.vel_std) / self.vel_res) * self.vel_res],
                ]
            )
        else:
            calc_theta = np.arctan2(X[1, 0] - self.last_Z[1, 0], X[0, 0] - self.last_Z[0, 0])
            if self.do_calc_theta:
                H = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
                R = np.array(
                    [
                        [self.pos_std**2, 0, 0, 0],
                        [0, self.pos_std**2, 0, 0],
                        [0, 0, 10**2, 0],
                        [0, 0, 0, self.vel_std_for_filter**2],
                    ]
                )
                Z = np.array(
                    [
                        [np.round((X[0, 0] + np.random.randn() * self.pos_std) / self.pos_res) * self.pos_res],
                        [np.round((X[1, 0] + np.random.randn() * self.pos_std) / self.pos_res) * self.pos_res],
                        [calc_theta],
                        [np.round((X[3, 0] + np.random.randn() * self.vel_std) / self.vel_res) * self.vel_res],
                    ]
                )
            else:
                H = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
                R = np.array([[self.pos_std**2, 0, 0], [0, self.pos_std**2, 0], [0, 0, self.vel_std_for_filter**2]])
                Z = np.array(
                    [
                        [np.round((X[0, 0] + np.random.randn() * self.pos_std) / self.pos_res) * self.pos_res],
                        [np.round((X[1, 0] + np.random.randn() * self.pos_std) / self.pos_res) * self.pos_res],
                        [np.round((X[3, 0] + np.random.randn() * self.vel_std) / self.vel_res) * self.vel_res],
                    ]
                )

        self.last_Z = Z
        filter.update(Z, R, H)
