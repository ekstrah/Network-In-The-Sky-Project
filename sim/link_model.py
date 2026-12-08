"""Link settings from the true distance between drones (D6).

The values in PLACEHOLDER are not measurements. Replace them with measured
characteristics of drone-to-drone links.
"""

import numpy as np

from network import Link

PLACEHOLDER = {"range_m": 150.0, "loss_near": 0.01, "loss_edge": 0.30,
               "delay_ms": 2.0, "jitter_ms": 1.0, "rate_mbit": 6.0}


def link_from_distance(d, params):
    """No link beyond range_m. Loss rises linearly from loss_near at 0 m to loss_edge at range_m."""
    link = None
    if params["range_m"] <= 0:
        raise ValueError("range_m must be above 0")
    if d <= params["range_m"]:
        loss = params["loss_near"] + (params["loss_edge"] - params["loss_near"]) * d / params["range_m"]
        loss = min(1.0, max(0.0, loss))   # rounding must not leave [0, 1]
        link = Link(params["delay_ms"], params["jitter_ms"], params["rate_mbit"], loss)
    return link


def positions_fixed(n, area_m, rng):
    """Drones that do not move: uniform in a cube of side area_m."""
    p = rng.uniform(0, area_m, size=(n, 3))
    return lambda t: p


def distance(positions, src, dst, t):
    p = positions(t)
    return float(np.linalg.norm(p[src] - p[dst]))


def link_at_from_positions(positions, params):
    return lambda src, dst, t: link_from_distance(distance(positions, src, dst, t), params)
