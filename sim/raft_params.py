"""Parameter checks shared by raftcheck.py and swarmcheck.py (the runner's --params JSON)."""

import math

from link_model import PLACEHOLDER


def is_int(v):
    return type(v) is int


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def is_times(v):
    """A list of times >= 0, or a single time (sweeps need scalar parameters)."""
    if is_num(v):
        return v >= 0
    return isinstance(v, list) and all(is_num(t) and t >= 0 for t in v)


def as_times(v):
    return [v] if is_num(v) else list(v)


RAFT_DEFAULTS = {"n": 17, "area_m": 100.0,
                 "election_min_ms": 150.0, "election_max_ms": 300.0, "heartbeat_ms": 50.0,
                 "prevote": True, "check_quorum": True,
                 "crash_leader_at_s": [], "down_s": None, **PLACEHOLDER}

# name -> (check, requirement shown in the error)
RAFT_CHECKS = {
    "n": (lambda v: is_int(v) and v >= 1, "an int >= 1"),
    "area_m": (lambda v: is_num(v) and v >= 0, "a number >= 0"),
    "election_min_ms": (lambda v: is_num(v) and v > 0, "a number > 0"),
    "election_max_ms": (lambda v: is_num(v) and v > 0, "a number > 0"),
    "heartbeat_ms": (lambda v: is_num(v) and v > 0, "a number > 0"),
    "prevote": (lambda v: type(v) is bool, "true or false"),
    "check_quorum": (lambda v: type(v) is bool, "true or false"),
    "crash_leader_at_s": (is_times, "a number >= 0 or a list of them"),
    "down_s": (lambda v: v is None or (is_num(v) and v >= 0), "null or a number >= 0"),
    "range_m": (lambda v: is_num(v) and v > 0, "a number > 0"),
    "rate_mbit": (lambda v: is_num(v) and v > 0, "a number > 0"),
    "delay_ms": (lambda v: is_num(v) and v >= 0, "a number >= 0"),
    "jitter_ms": (lambda v: is_num(v) and v >= 0, "a number >= 0"),
    "loss_near": (lambda v: is_num(v) and 0 <= v <= 1, "a number in [0, 1]"),
    "loss_edge": (lambda v: is_num(v) and 0 <= v <= 1, "a number in [0, 1]"),
}


def parse(raw, defaults, checks):
    """Defaults overlaid with raw, every value checked. Raises ValueError with the first problem."""
    if not isinstance(raw, dict):
        raise ValueError("params must be a JSON object")
    unknown = set(raw) - set(defaults)
    if unknown:
        raise ValueError(f"unknown parameters: {sorted(unknown)}")
    p = {**defaults, **raw}
    for name, (ok, need) in checks.items():
        if not ok(p[name]):
            raise ValueError(f"{name} must be {need}")
    if p["election_max_ms"] < p["election_min_ms"]:
        raise ValueError("election_max_ms must be >= election_min_ms")
    if p["heartbeat_ms"] >= p["election_min_ms"]:
        raise ValueError("heartbeat_ms must be < election_min_ms, or followers start elections between heartbeats")
    return p
