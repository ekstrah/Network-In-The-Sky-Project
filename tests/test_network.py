"""Tests for the network layer, stage 1 (docs/network-layer-stage1-spec.md).

Run: .venv/bin/python -m pytest tests -q
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SIM = Path(__file__).resolve().parents[1] / "sim"
sys.path.insert(0, str(SIM))

from network import HEADER_BYTES, MAX_PAYLOAD_BYTES, Link, SimNetwork, payload_decode, payload_encode  # noqa: E402
from link_model import PLACEHOLDER, distance, link_at_from_positions, link_from_distance, positions_fixed  # noqa: E402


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


@pytest.mark.parametrize("data", [b"\xff\xfe\x00garbage", b"not json", b"[1, 2]", b'"text"', b"", b"[" * 100000, None])
def test_payload_decode_returns_none_on_bad_input(data):
    assert payload_decode(data) is None


def test_link_is_immutable():
    link = Link(delay_ms=2.0, jitter_ms=1.0, rate_mbit=6.0, loss=0.1)
    with pytest.raises(AttributeError):
        link.loss = 0.2


FAST = Link(delay_ms=5.0, jitter_ms=0.0, rate_mbit=1.0, loss=0.0)


class Script:
    """Sends a fixed list of (time, src, dst, payload) and records what arrives."""

    def __init__(self, sends):
        self.sends = sends
        self.rets = []
        self.received = []   # (time, src, dst, payload)

    def on_start(self, node):
        for i, (t, src, _, _) in enumerate(self.sends):
            if src == node.id:
                node.set_timer(t, i)

    def on_timer(self, node, i):
        _, _, dst, payload = self.sends[i]
        self.rets.append(node.send(dst, payload))

    def on_message(self, node, src, payload):
        self.received.append((node.now, src, node.id, payload))


def run(sends, link_at, n=2, network_key=1):
    script = Script(sends)
    log = SimNetwork([script] * n, link_at, network_key).run()
    return script, log


def same_link(link):
    return lambda src, dst, t: link


def test_arrival_time_is_sending_time_plus_delay():
    script, _ = run([(0.0, 0, 1, {"a": 1})], same_link(FAST))
    size = len(payload_encode({"a": 1})) + HEADER_BYTES
    assert len(script.received) == 1
    assert script.received[0][0] == pytest.approx(size * 8 / 1e6 + 0.005)


def test_second_message_waits_for_the_link():
    sends = [(0.0, 0, 1, {"a": 1}), (0.0, 0, 1, {"a": 2}), (0.0, 0, 2, {"a": 3})]
    script, _ = run(sends, same_link(FAST), n=3)
    sending_s = (len(payload_encode({"a": 1})) + HEADER_BYTES) * 8 / 1e6
    arrival = {p["a"]: t for t, _, _, p in script.received}
    assert arrival[2] - arrival[1] == pytest.approx(sending_s)
    assert arrival[3] == pytest.approx(arrival[1])   # another link does not wait


@pytest.mark.parametrize("src,dst", [(0, 1), (1, 0)])
@pytest.mark.parametrize("loss,delivered", [(0.0, 20), (1.0, 0)])
def test_loss_zero_always_and_loss_one_never_delivers(src, dst, loss, delivered):
    link = Link(delay_ms=5.0, jitter_ms=0.0, rate_mbit=1.0, loss=loss)
    sends = [(0.01 * i, src, dst, {"i": i}) for i in range(20)]
    script, _ = run(sends, same_link(link))
    assert len(script.received) == delivered


def test_no_link_never_delivers_but_send_accepts():
    script, log = run([(0.0, 0, 1, {"a": 1})], lambda src, dst, t: None)
    assert script.received == []
    assert script.rets == [0]
    assert [row["kind"] for row in log] == ["send"]


@pytest.mark.parametrize("payload", [{"x": object()}, ["not", "a", "dict"], {"x": "y" * MAX_PAYLOAD_BYTES}])
def test_send_refuses_bad_or_large_payload(payload):
    script, log = run([(0.0, 0, 1, payload)], same_link(FAST))
    assert script.rets == [-1]
    assert log == []


def lossy_log(network_key):
    link = Link(delay_ms=5.0, jitter_ms=2.0, rate_mbit=1.0, loss=0.5)
    sends = [(0.01 * i, i % 3, (i + 1) % 3, {"i": i}) for i in range(60)]
    _, log = run(sends, same_link(link), n=3, network_key=network_key)
    return log


def test_same_key_same_log_and_different_key_different_log():
    assert lossy_log(1) == lossy_log(1)
    assert lossy_log(1) != lossy_log(2)


def test_traffic_on_other_links_does_not_change_losses():
    link = Link(delay_ms=5.0, jitter_ms=2.0, rate_mbit=1.0, loss=0.5)
    on_ab = [(0.01 * i, 0, 1, {"i": i}) for i in range(40)]
    other = [(0.005 + 0.01 * i, src, dst, {"j": i}) for i in range(40) for src, dst in [(2, 0), (0, 2)]]
    alone, _ = run(on_ab, same_link(link), n=3)
    mixed, _ = run(on_ab + other, same_link(link), n=3)

    def from_a(script):
        return sorted((p["i"], t) for t, src, dst, p in script.received if (src, dst) == (0, 1))

    assert from_a(alone) == from_a(mixed)
    assert 0 < len(from_a(alone)) < 40


class NegativeTimer:
    def __init__(self):
        self.times = []

    def on_start(self, node):
        node.set_timer(1.0, "first")

    def on_timer(self, node, name):
        self.times.append((name, node.now))
        if name == "first":
            node.set_timer(-5.0, "second")

    def on_message(self, node, src, payload):
        pass


def test_negative_timer_delay_fires_now_and_the_clock_never_goes_back():
    proto = NegativeTimer()
    SimNetwork([proto], same_link(FAST), 1).run()
    assert proto.times == [("first", 1.0), ("second", 1.0)]


def test_link_is_decided_when_the_message_is_sent():
    link_at = lambda src, dst, t: FAST if t < 1.0 else None   # noqa: E731  (drone 1 leaves range at 1 s)
    sends = [(0.999, 0, 1, {"a": "before"}), (1.1, 0, 1, {"a": "after"})]
    script, _ = run(sends, link_at)
    assert [p["a"] for _, _, _, p in script.received] == ["before"]   # arrives after 1 s, still delivered


def test_link_model_range_and_loss_at_both_ends():
    p = dict(PLACEHOLDER)
    assert link_from_distance(p["range_m"] + 0.1, p) is None
    assert link_from_distance(0.0, p).loss == pytest.approx(p["loss_near"])
    assert link_from_distance(p["range_m"], p).loss == pytest.approx(p["loss_edge"])


def test_link_at_uses_the_true_distance():
    positions = positions_fixed(3, 100.0, np.random.default_rng(0))
    link_at = link_at_from_positions(positions, PLACEHOLDER)
    d = distance(positions, 0, 2, 0.0)
    assert d == pytest.approx(float(np.linalg.norm(positions(0.0)[0] - positions(0.0)[2])))
    assert link_at(0, 2, 0.0) == link_from_distance(d, PLACEHOLDER)
    assert link_at(2, 0, 0.0) == link_at(0, 2, 0.0)   # both directions alike (D8)


COLUMNS = ["t", "drone", "kind", "peer", "link_seq", "size", "payload_hash", "distance_m"]


def run_netcheck(tmp_path, name, seed, params):
    out = tmp_path / name
    subprocess.run([sys.executable, "netcheck.py", "--params", json.dumps(params),
                    "--seed", str(seed), "--out", str(out)], cwd=SIM, check=True)
    return out


def test_netcheck_writes_the_event_log_and_same_seed_gives_same_file(tmp_path):
    params = {"n": 4, "rounds": 3}
    a = run_netcheck(tmp_path, "a.csv", 7, params)
    b = run_netcheck(tmp_path, "b.csv", 7, params)
    df = pd.read_csv(a)
    sends = df[df.kind == "send"]
    assert list(df.columns) == COLUMNS
    assert len(sends) == 4 * 3 * 3              # n drones x (n - 1) peers x rounds
    assert (sends["size"] == 100 + 28).all()    # default payload_bytes plus headers
    assert sends.distance_m.notna().all()
    assert df[df.kind == "receive"].distance_m.isna().all()
    assert a.read_bytes() == b.read_bytes()


def test_netcheck_rejects_unknown_parameters():
    from netcheck import parse_params
    with pytest.raises(ValueError):
        parse_params({"nodes": 5})


def test_netcheck_rejects_payload_over_the_maximum():
    from netcheck import parse_params
    with pytest.raises(ValueError):
        parse_params({"payload_bytes": MAX_PAYLOAD_BYTES + 1})
    assert parse_params({"payload_bytes": MAX_PAYLOAD_BYTES})["payload_bytes"] == MAX_PAYLOAD_BYTES


def test_netcheck_different_seed_gives_a_different_file(tmp_path):
    params = {"n": 4, "rounds": 3}
    a = run_netcheck(tmp_path, "a.csv", 7, params)
    b = run_netcheck(tmp_path, "b.csv", 8, params)
    assert a.read_bytes() != b.read_bytes()


def test_send_rows_join_receive_rows_on_sender_receiver_link_seq():
    from netcheck import parse_params, simulate
    p = parse_params({"n": 5, "rounds": 3, "loss_near": 0.3, "loss_edge": 0.6, "range_m": 1000.0})
    df = pd.DataFrame(simulate(p, 3))
    sends = df[df.kind == "send"].rename(columns={"drone": "sender", "peer": "receiver"})
    recvs = df[df.kind == "receive"].rename(columns={"drone": "receiver", "peer": "sender"})
    key = ["sender", "receiver", "link_seq"]
    assert not sends.duplicated(key).any()
    joined = recvs.merge(sends, on=key, how="left", suffixes=("_r", "_s"), validate="one_to_one")
    assert len(joined) == len(recvs)
    assert (joined.payload_hash_r == joined.payload_hash_s).all()
    assert (joined.size_r == joined.size_s).all()
    assert (joined.t_r > joined.t_s).all()
    assert 0 < len(recvs) < len(sends)           # some lost, some delivered
    assert sends.distance_m.notna().all()
    assert recvs.distance_m.isna().all()
