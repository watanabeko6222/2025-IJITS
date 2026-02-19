import matplotlib.patches as patches
import numpy as np
try:
    from core.map_constructor import Point
except ModuleNotFoundError:
    from map_constructor import Point
from scipy.integrate import nquad
from scipy.stats import chi2, multivariate_normal


# calc number of in confidence interval
def is_within_confidence_interval_eig(xy, mean, cov, alpha=0.95):
    eig_vals, eig_vecs = np.linalg.eig(cov)
    point_transformed = eig_vecs.T @ (xy - mean)
    distance_scaled = np.sum(point_transformed ** 2 / eig_vals)
    threshold = chi2.ppf(alpha, df=2)
    return distance_scaled <= threshold


def plot_covariance_ellipse(x, P, nstd=2, **kwargs):
    eigval, eigvec = np.linalg.eig(P)
    angle = np.degrees(np.arctan2(eigvec[1, 0], eigvec[0, 0]))
    width, height = 2 * nstd * np.sqrt(eigval)
    ellipse = patches.Ellipse(xy=(x[0], x[1]), width=width, height=height, angle=angle, **kwargs)
    return ellipse


# ===== integrate 2d gaussian =====
def quad_2d_gaussian(lb: Point, rt: Point, mu, Sigma):
    def f(x, y):
        return multivariate_normal.pdf([x, y], mean=mu, cov=Sigma)
    integral = nquad(
        f,
        [[lb.x, rt.x], [lb.y, rt.y]],
    )
    return integral[0]


def integration_2d_gaussian(lb: Point, rt: Point, mu, Sigma, sample_num=5000):
    samples = np.random.multivariate_normal(mu, Sigma, sample_num)
    integral = 0
    valid_samples = (lb.x < samples[:, 0]) & (samples[:, 0] < rt.x) & \
                    (lb.y < samples[:, 1]) & (samples[:, 1] < rt.y)
    integral = np.sum(valid_samples) / sample_num
    return integral
