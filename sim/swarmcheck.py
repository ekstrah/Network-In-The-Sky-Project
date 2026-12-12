"""Swarm check: SwarmRaft steps replicated with Raft on the simulated network.

    python swarmcheck.py --params '<json>' --seed <int> --out <csv>

Every step_ms each drone reports to the leader; the leader decides (with the
placeholder verifier TrustReports until Luís's verifier is plugged in) and
replicates the decision as one log entry. Output, one row each, ordered by time:

  Raft state changes   event = follower | pre_candidate | candidate | leader | crash | restart, with term
  application events   event = propose | apply | no_leader, with step, index (and error_m for apply)
  messages             event = send, with peer, kind (message type) and size in bytes (if log_messages)
"""

import argparse
import json

import numpy as np
import pandas as pd

from link_model import link_at_from_positions, positions_fixed
from network import SimNetwork, seed_split
from raft_node import build_swarm, history, messages
from raft_params import RAFT_CHECKS, RAFT_DEFAULTS, is_int, is_num, parse
from raftcheck import raft_setup
from swarm_app import SensorModel, StepClock, TrustReports, build_apps

SPOOF_STREAM = 5   # child of the run seed that picks the spoofed drones and their offsets
MAX_N = 40         # a step entry for 50 drones fills 1452 of the 1472 bytes a packet holds; 40 leaves a margin

DEFAULTS = {**RAFT_DEFAULTS, "steps": 50, "step_ms": 200.0, "collect_ms": 50.0, "tail_s": 1.0,
            "gnss_noise_m": 1.0, "ins_noise_m": 0.5, "range_noise_m": 0.2, "spoofed": 0, "spoof_m": 30.0,
            "log_messages": True}
CHECKS = {
    **RAFT_CHECKS,
    "n": (lambda v: is_int(v) and 1 <= v <= MAX_N, f"an int in [1, {MAX_N}]"),
    "steps": (lambda v: is_int(v) and v >= 0, "an int >= 0"),
    "step_ms": (lambda v: is_num(v) and v > 0, "a number > 0"),
    "collect_ms": (lambda v: is_num(v) and v > 0, "a number > 0"),
    "tail_s": (lambda v: is_num(v) and v >= 0, "a number >= 0"),
    "gnss_noise_m": (lambda v: is_num(v) and v >= 0, "a number >= 0"),
    "ins_noise_m": (lambda v: is_num(v) and v >= 0, "a number >= 0"),
    "range_noise_m": (lambda v: is_num(v) and v >= 0, "a number >= 0"),
    "spoofed": (lambda v: is_int(v) and v >= 0, "an int >= 0"),
    "spoof_m": (lambda v: is_num(v) and v >= 0, "a number >= 0"),
    "log_messages": (lambda v: type(v) is bool, "true or false"),
}
COLUMNS = ["t", "drone", "event", "term", "step", "index", "peer", "kind", "size", "error_m"]
FLOAT_FORMAT = "%.10g"


def parse_params(raw):
    p = parse(raw, DEFAULTS, CHECKS)
    if p["collect_ms"] >= p["step_ms"]:
        raise ValueError("collect_ms must be < step_ms")
    if p["spoofed"] > p["n"]:
        raise ValueError("spoofed must be <= n")
    return p


def spoof_offsets(p, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(SPOOF_STREAM + 1)[SPOOF_STREAM])
    drones = rng.choice(p["n"], size=p["spoofed"], replace=False)
    return {int(i): tuple(rng.uniform(-p["spoof_m"], p["spoof_m"], 3)) for i in sorted(drones)}


def simulate(p, seed):
    placement_rng, network_key = seed_split(seed)
    positions = positions_fixed(p["n"], p["area_m"], placement_rng)
    sensors = SensorModel(positions, p["gnss_noise_m"], p["ins_noise_m"], p["range_noise_m"], spoof_offsets(p, seed))
    clock = StepClock(p["step_ms"] / 1000, p["collect_ms"] / 1000, p["steps"])
    apps = build_apps(p["n"], seed, sensors, TrustReports(), clock, positions(0.0))
    protocols = build_swarm(p["n"], seed, apps=apps, **raft_setup(p))
    duration = p["steps"] * clock.step_s + p["tail_s"]
    SimNetwork(protocols, link_at_from_positions(positions, p), network_key).run(until_s=duration)
    return rows(protocols, apps, p["log_messages"])


def rows(protocols, apps, log_messages):
    out = [{"t": c.t, "drone": c.drone, "event": c.event, "term": c.term} for c in history(protocols)]
    out += [{"t": e.t, "drone": e.drone, "event": e.event, "step": e.step, "index": e.index, "error_m": e.error_m}
            for app in apps for e in app.rows]
    if log_messages:
        out += [{"t": m.t, "drone": m.drone, "event": "send", "peer": m.peer, "kind": m.kind, "size": m.size}
                for m in messages(protocols)]
    return sorted(out, key=lambda r: (r["t"], r["drone"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=json.loads, required=True, help="JSON dict, see DEFAULTS")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, help="output CSV path")
    a = ap.parse_args()
    df = pd.DataFrame(simulate(parse_params(a.params), a.seed), columns=COLUMNS)
    df = df.astype({c: "Int64" for c in ("term", "step", "index", "peer", "size")})
    df.to_csv(a.out, index=False, float_format=FLOAT_FORMAT)


if __name__ == "__main__":
    main()
