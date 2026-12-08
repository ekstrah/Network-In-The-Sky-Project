"""Network check (D13): in each round, every drone sends one message to every other drone.

    python netcheck.py --params '<json>' --seed <int> --out <csv>

Output: the event log (docs/network-layer-stage1-spec.md). distance_m is the
true distance at send time, on send rows only.
"""

import argparse
import json
import math

import pandas as pd

from link_model import PLACEHOLDER, distance, link_at_from_positions, positions_fixed
from network import MAX_PAYLOAD_BYTES, SimNetwork, payload_encode, seed_split

DEFAULTS = {"n": 17, "area_m": 100.0, "rounds": 20, "round_s": 1.0, "payload_bytes": 100, **PLACEHOLDER}
COLUMNS = ["t", "drone", "kind", "peer", "link_seq", "size", "payload_hash", "distance_m"]
FLOAT_FORMAT = "%.10g"


def _is_int(v):
    return type(v) is int


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# name -> (type check, range check, requirement shown in the error)
CHECKS = {
    "n": (_is_int, lambda v: v >= 1, "an int >= 1"),
    "rounds": (_is_int, lambda v: v >= 0, "an int >= 0"),
    "payload_bytes": (_is_int, lambda v: 0 <= v <= MAX_PAYLOAD_BYTES, f"an int in [0, {MAX_PAYLOAD_BYTES}]"),
    "round_s": (_is_num, lambda v: v > 0, "a number > 0"),
    "area_m": (_is_num, lambda v: v >= 0, "a number >= 0"),
    "range_m": (_is_num, lambda v: v > 0, "a number > 0"),
    "rate_mbit": (_is_num, lambda v: v > 0, "a number > 0"),
    "delay_ms": (_is_num, lambda v: v >= 0, "a number >= 0"),
    "jitter_ms": (_is_num, lambda v: v >= 0, "a number >= 0"),
    "loss_near": (_is_num, lambda v: 0 <= v <= 1, "a number in [0, 1]"),
    "loss_edge": (_is_num, lambda v: 0 <= v <= 1, "a number in [0, 1]"),
}


def parse_params(raw):
    if not isinstance(raw, dict):
        raise ValueError("params must be a JSON object")
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown parameters: {sorted(unknown)}")
    p = {**DEFAULTS, **raw}
    for name, (is_type, in_range, need) in CHECKS.items():
        if not (is_type(p[name]) and in_range(p[name])):
            raise ValueError(f"{name} must be {need}")
    return p


def netcheck_format_payload(round_number, payload_bytes):
    """A payload whose encoded size is payload_bytes (or the minimum, if that is larger)."""
    base = len(payload_encode({"pad": "", "round": round_number}))
    return {"pad": "x" * max(0, payload_bytes - base), "round": round_number}


class PingAll:
    def __init__(self, n, rounds, round_s, payload_bytes):
        self.n = n
        self.rounds = rounds
        self.round_s = round_s
        self.payload_bytes = payload_bytes

    def on_start(self, node):
        if self.rounds > 0:
            node.set_timer(0.0, 0)

    def on_timer(self, node, round_number):
        payload = netcheck_format_payload(round_number, self.payload_bytes)
        for dst in range(self.n):
            if dst != node.id:
                node.send(dst, payload)
        if round_number + 1 < self.rounds:
            # absolute schedule: round times do not drift
            node.set_timer((round_number + 1) * self.round_s - node.now, round_number + 1)

    def on_message(self, node, src, payload):
        pass


def simulate(p, seed):
    placement_rng, network_key = seed_split(seed)
    positions = positions_fixed(p["n"], p["area_m"], placement_rng)
    protocols = [PingAll(p["n"], p["rounds"], p["round_s"], p["payload_bytes"]) for _ in range(p["n"])]
    rows = SimNetwork(protocols, link_at_from_positions(positions, p), network_key).run()
    for row in rows:
        row["distance_m"] = distance(positions, row["drone"], row["peer"], row["t"]) if row["kind"] == "send" else None
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=json.loads, required=True, help="JSON dict, see DEFAULTS")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, help="output CSV path")
    a = ap.parse_args()
    rows = simulate(parse_params(a.params), a.seed)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(a.out, index=False, float_format=FLOAT_FORMAT)


if __name__ == "__main__":
    main()
