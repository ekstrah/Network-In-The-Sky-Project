"""Raft check: leader election on the simulated network, with optional leader crashes.

    python raftcheck.py --params '<json>' --seed <int> --out <csv>

Output: one row per change of a drone's Raft state (role or term), crash or
restart. Placement and message losses come from the same seed streams as
netcheck.py, so both see the same swarm for the same seed.
"""

import argparse
import json
from dataclasses import asdict

import pandas as pd

from link_model import link_at_from_positions, positions_fixed
from network import SimNetwork, seed_split
from raft_core import RaftConfig
from raft_node import Crash, RandomTimeouts, Timing, build_swarm, history
from raft_params import RAFT_CHECKS, RAFT_DEFAULTS, as_times, is_num, parse

DEFAULTS = {**RAFT_DEFAULTS, "duration_s": 10.0}
CHECKS = {**RAFT_CHECKS, "duration_s": (lambda v: is_num(v) and v > 0, "a number > 0")}
COLUMNS = ["t", "drone", "event", "term"]
FLOAT_FORMAT = "%.10g"


def parse_params(raw):
    return parse(raw, DEFAULTS, CHECKS)


def raft_setup(p):
    """Timeouts, clocks, switches and crashes from the parameters (shared with swarmcheck.py)."""
    selection = RandomTimeouts(p["election_min_ms"] / 1000, p["election_max_ms"] / 1000)
    timing = Timing(p["heartbeat_ms"] / 1000, p["election_min_ms"] / 1000, p["election_max_ms"] / 1000)
    config = RaftConfig(prevote=p["prevote"], check_quorum=p["check_quorum"])
    crashes = tuple(Crash(t, "leader", p["down_s"]) for t in as_times(p["crash_leader_at_s"]))
    return {"selection": selection, "timing": timing, "config": config, "crashes": crashes}


def simulate(p, seed):
    placement_rng, network_key = seed_split(seed)
    positions = positions_fixed(p["n"], p["area_m"], placement_rng)
    protocols = build_swarm(p["n"], seed, **raft_setup(p))
    SimNetwork(protocols, link_at_from_positions(positions, p), network_key).run(until_s=p["duration_s"])
    return history(protocols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=json.loads, required=True, help="JSON dict, see DEFAULTS")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, help="output CSV path")
    a = ap.parse_args()
    rows = [asdict(c) for c in simulate(parse_params(a.params), a.seed)]
    pd.DataFrame(rows, columns=COLUMNS).to_csv(a.out, index=False, float_format=FLOAT_FORMAT)


if __name__ == "__main__":
    main()
