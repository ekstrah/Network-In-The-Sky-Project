"""Network check (D13): in each round, every drone sends one message to every other drone.

    python netcheck.py --params '<json>' --seed <int> --out <csv>

Output: the event log (docs/network-layer-stage1-spec.md). distance_m is the
true distance at send time, on send rows only.
"""

import argparse
import json

import pandas as pd

from link_model import PLACEHOLDER, distance, link_at_from_positions, positions_fixed
from network import MAX_PAYLOAD_BYTES, SimNetwork, payload_encode, seed_split

DEFAULTS = {"n": 17, "area_m": 100.0, "rounds": 20, "round_s": 1.0, "payload_bytes": 100, **PLACEHOLDER}
COLUMNS = ["t", "drone", "kind", "peer", "link_seq", "size", "payload_hash", "distance_m"]
FLOAT_FORMAT = "%.10g"


def parse_params(raw):
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown parameters: {sorted(unknown)}")
    p = {**DEFAULTS, **raw}
    if p["payload_bytes"] > MAX_PAYLOAD_BYTES:
        raise ValueError(f"payload_bytes above {MAX_PAYLOAD_BYTES}")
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
        node.set_timer(0.0, 0)

    def on_timer(self, node, round_number):
        payload = netcheck_format_payload(round_number, self.payload_bytes)
        for dst in range(self.n):
            if dst != node.id:
                node.send(dst, payload)
        if round_number + 1 < self.rounds:
            node.set_timer(self.round_s, round_number + 1)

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
