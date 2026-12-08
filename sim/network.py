"""Message network between drones on a simulated clock.

Spec: docs/network-layer-stage1-spec.md. Decisions: docs/network-layer-decisions.md.
"""

import json
from dataclasses import dataclass

HEADER_BYTES = 28          # IPv4 + UDP headers, as on NixNet
MAX_PAYLOAD_BYTES = 1472   # one UDP packet without fragmentation on a 1500-byte MTU


@dataclass(frozen=True)
class Link:
    delay_ms: float
    jitter_ms: float
    rate_mbit: float
    loss: float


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


def payload_decode(data):
    """Dict from JSON bytes, or None. Never raises: on NixNet anyone on a link can send bytes."""
    payload = None
    try:
        obj = json.loads(data)
    except (ValueError, RecursionError):
        obj = None
    if isinstance(obj, dict):
        payload = obj
    return payload
