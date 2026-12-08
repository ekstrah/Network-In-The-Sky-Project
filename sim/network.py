"""Message network between drones on a simulated clock.

Spec: docs/network-layer-stage1-spec.md. Decisions: docs/network-layer-decisions.md.
"""

import hashlib
import heapq
import json
import math
from dataclasses import dataclass

import numpy as np

HEADER_BYTES = 28          # IPv4 + UDP headers, as on NixNet
MAX_PAYLOAD_BYTES = 1472   # one UDP packet without fragmentation on a 1500-byte MTU


@dataclass(frozen=True)
class Link:
    delay_ms: float
    jitter_ms: float
    rate_mbit: float
    loss: float

    def __post_init__(self):
        # a bad Link is a configuration error, not network input: raise
        values = (self.delay_ms, self.jitter_ms, self.rate_mbit, self.loss)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
            raise ValueError("Link fields must be finite numbers")
        if not (self.rate_mbit > 0 and self.delay_ms >= 0 and self.jitter_ms >= 0 and 0 <= self.loss <= 1):
            raise ValueError("Link needs rate_mbit > 0, delay_ms >= 0, jitter_ms >= 0, 0 <= loss <= 1")


def payload_encode(payload):
    """JSON bytes of a dict, or None if it cannot be encoded."""
    data = None
    if isinstance(payload, dict):
        try:
            # sort_keys: the same payload always gives the same bytes (and hash)
            data = json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
        except (TypeError, ValueError, RecursionError):
            data = None
    return data


def _reject_constant(name):
    raise ValueError(name)   # NaN, Infinity, -Infinity are not JSON


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(text)   # such as 1e999
    return value


def payload_decode(data):
    """Dict from JSON bytes, or None. Never raises: on NixNet anyone on a link can send bytes."""
    payload = None
    obj = None
    if isinstance(data, (bytes, bytearray)):
        try:
            obj = json.loads(data, parse_constant=_reject_constant, parse_float=_finite_float)
        except (ValueError, TypeError, RecursionError):
            obj = None
    if isinstance(obj, dict):
        payload = obj
    return payload


def seed_split(seed):
    """Placement generator and network key from one run seed (D16).

    SeedSequence children depend only on their index, so a third stream
    (flight) added later does not change these two.
    """
    placement, network = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(placement), int(network.generate_state(1)[0])


class Node:
    """What protocol code sees of the network."""

    def __init__(self, network, node_id):
        self._network = network
        self.id = node_id

    @property
    def now(self):
        return self._network.now

    def send(self, dst, payload):
        return self._network.send(self.id, dst, payload)

    def set_timer(self, delay_s, name):
        self._network.set_timer(self.id, delay_s, name)


class SimNetwork:
    """Runs one protocol object per drone on a simulated clock."""

    def __init__(self, protocols, link_at, network_key):
        self.now = 0.0
        self.protocols = protocols
        self.nodes = [Node(self, i) for i in range(len(protocols))]
        self.link_at = link_at
        self.network_key = network_key
        self.log = []
        self._events = []
        self._events_created = 0
        self._sent_on_link = {}   # (src, dst) -> next message number k
        self._busy_until = {}     # (src, dst) -> end of the current sending

    def send(self, src, dst, payload):
        ret = 0
        data = payload_encode(payload)
        if not (self._is_drone(src) and self._is_drone(dst)) or data is None or len(data) > MAX_PAYLOAD_BYTES:
            ret = -1
        else:
            k = self._sent_on_link.get((src, dst), 0)
            self._sent_on_link[(src, dst)] = k + 1
            self.log.append(self._log_row("send", src, dst, k, data))
            link = self.link_at(src, dst, self.now)
            if link is not None:
                # keyed by the message, not by draw order: same decisions as the NixNet runner (D17)
                u_loss, u_jitter = np.random.default_rng([self.network_key, src, dst, k]).random(2)
                if u_loss >= link.loss:
                    start = max(self.now, self._busy_until.get((src, dst), 0.0))
                    end = start + (len(data) + HEADER_BYTES) * 8 / (link.rate_mbit * 1e6)
                    self._busy_until[(src, dst)] = end
                    jitter_s = (2 * u_jitter - 1) * link.jitter_ms / 1000
                    self._push(max(end, end + link.delay_ms / 1000 + jitter_s), ("receive", dst, src, k, data))
        return ret

    def _is_drone(self, i):
        return type(i) is int and 0 <= i < len(self.protocols)

    def set_timer(self, node_id, delay_s, name):
        # a negative delay would move the clock backwards: fire now instead
        self._push(self.now + max(0.0, delay_s), ("timer", node_id, name))

    def run(self, until_s=None):
        for node, protocol in zip(self.nodes, self.protocols):
            protocol.on_start(node)
        while self._events and (until_s is None or self._events[0][0] <= until_s):
            t, _, event = heapq.heappop(self._events)
            self.now = t
            self._dispatch(event)
        return self.log

    def _push(self, t, event):
        # the creation count breaks ties: events at the same time run in creation order
        heapq.heappush(self._events, (float(t), self._events_created, event))
        self._events_created += 1

    def _dispatch(self, event):
        if event[0] == "timer":
            _, node_id, name = event
            self.protocols[node_id].on_timer(self.nodes[node_id], name)
        else:
            _, dst, src, k, data = event
            payload = payload_decode(data)
            if payload is not None:
                self.log.append(self._log_row("receive", dst, src, k, data))
                self.protocols[dst].on_message(self.nodes[dst], src, payload)

    def _log_row(self, kind, drone, peer, k, data):
        return {"t": self.now, "drone": drone, "kind": kind, "peer": peer, "link_seq": k,
                "size": len(data) + HEADER_BYTES, "payload_hash": hashlib.sha256(data).hexdigest()[:16]}
