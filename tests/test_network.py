"""Tests for the network layer, stage 1 (docs/network-layer-stage1-spec.md).

Run: .venv/bin/python -m pytest tests -q
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

SIM = Path(__file__).resolve().parents[1] / "sim"
sys.path.insert(0, str(SIM))

from network import Link, payload_decode, payload_encode  # noqa: E402


def test_payload_round_trip():
    payload = {"round": 3, "pad": "xx", "nested": {"a": [1, 2]}}
    assert payload_decode(payload_encode(payload)) == payload


def deeply_nested(depth):
    payload = {}
    for _ in range(depth):
        payload = {"a": payload}
    return payload


@pytest.mark.parametrize("payload", [{"x": object()}, {"x": float("nan")}, ["not", "a", "dict"], "text", deeply_nested(100000)])
def test_payload_encode_returns_none_when_not_encodable(payload):
    assert payload_encode(payload) is None


@pytest.mark.parametrize("data", [b"\xff\xfe\x00garbage", b"not json", b"[1, 2]", b'"text"', b"", b"[" * 100000])
def test_payload_decode_returns_none_on_bad_input(data):
    assert payload_decode(data) is None


def test_link_is_immutable():
    link = Link(delay_ms=2.0, jitter_ms=1.0, rate_mbit=6.0, loss=0.1)
    with pytest.raises(AttributeError):
        link.loss = 0.2
