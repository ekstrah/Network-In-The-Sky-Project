"""Tests for SwarmRaft on top of Raft: reports, the verifier slot, one log entry per step.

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

from network import MAX_PAYLOAD_BYTES, Link, SimNetwork, payload_decode, payload_encode  # noqa: E402
from raft_node import Crash, build_swarm  # noqa: E402
from swarm_app import (  # noqa: E402
    Decision, Report, SensorModel, StepClock, TrustReports, build_apps, check_command, command_from_decision,
    report_from_payload, report_payload,
)

GOOD = Link(delay_ms=2.0, jitter_ms=1.0, rate_mbit=6.0, loss=0.0)
LOSSY = Link(delay_ms=2.0, jitter_ms=1.0, rate_mbit=6.0, loss=0.2)


def fixed(n, seed=0):
    p = np.random.default_rng(seed).uniform(0, 100, (n, 3))
    return lambda t: p


def run(n=5, seed=1, link=GOOD, steps=10, verifier=None, crashes=(), sensors=None, until_s=None):
    positions = fixed(n)
    sensors = sensors or SensorModel(positions)
    clock = StepClock(0.2, 0.05, steps)
    apps = build_apps(n, seed, sensors, verifier or TrustReports(), clock, positions(0.0))
    protocols = build_swarm(n, seed, apps=apps, crashes=crashes)
    SimNetwork(protocols, lambda s, d, t: link, network_key=seed).run(until_s=until_s or steps * 0.2 + 1.0)
    return protocols, apps


def applied(apps):
    """{step: set of drones that applied it}"""
    out = {}
    for app in apps:
        for e in app.rows:
            if e.event == "apply":
                out.setdefault(e.step, set()).add(e.drone)
    return out


# ---------------------------------------------------------------- end to end

def test_every_step_after_the_first_election_is_applied_by_every_drone():
    _, apps = run(n=5, steps=10)
    done = applied(apps)
    assert set(range(1, 10)) <= set(done)                  # step 0 starts before any leader exists
    assert all(drones == set(range(5)) for drones in done.values())


def test_all_drones_agree_on_the_same_positions():
    _, apps = run(n=5, steps=10, link=LOSSY)
    latest = [app.latest for app in apps]
    assert all(view == latest[0] for view in latest)


def test_trust_reports_puts_the_gnss_reports_in_the_log():
    sensors = SensorModel(fixed(4), gnss_noise_m=0.0)
    _, apps = run(n=4, steps=4, sensors=sensors)
    truth = fixed(4)(0.0)
    assert all(np.allclose(apps[0].latest[i], truth[i], atol=1e-3) for i in range(4))


class Spy:
    """A stand-in verifier that records what the leader hands it and flags drone 0."""

    def __init__(self):
        self.calls = []

    def decide(self, step, reports, previous):
        self.calls.append((step, dict(reports), dict(previous)))
        return Decision({i: r.gnss for i, r in reports.items()}, frozenset({0}))


def test_the_verifier_gets_every_report_and_the_last_agreed_positions():
    spy = Spy()
    _, apps = run(n=5, steps=5, verifier=spy)
    step, reports, previous = spy.calls[-1]
    assert set(reports) == set(range(5)) and set(previous) == set(range(5))
    assert all(isinstance(r, Report) and len(r.ranges) == 5 and r.ranges[i] is None for i, r in reports.items())
    assert len({c[0] for c in spy.calls}) == len(spy.calls)   # every step decided once


def test_a_leader_crash_loses_only_the_steps_around_it():
    _, apps = run(n=5, steps=20, link=LOSSY, crashes=(Crash(2.0, "leader", down_s=0.5),))
    done = applied(apps)
    lost = set(range(1, 20)) - set(done)
    assert len(lost) <= 3 and all(9 <= k <= 12 for k in lost)
    assert set(range(13, 20)) <= set(done)


def test_a_restarted_drone_rebuilds_the_agreed_positions_from_the_log():
    protocols, apps = run(n=5, steps=15, crashes=(Crash(1.0, 2, down_s=0.5),))
    assert apps[2].latest == apps[0].latest


@pytest.mark.parametrize("down_s", [0.05, 0.3])
def test_a_short_crash_does_not_start_a_second_step_clock(down_s):
    from raft_node import messages
    protocols, _ = run(n=5, steps=12, crashes=tuple(Crash(1.01, d, down_s=down_s) for d in range(5)))
    reports = [m for m in messages(protocols) if m.kind == "Report"]
    per_step = {}
    for m in reports:
        key = (m.drone, int(m.t / 0.2 + 1e-9))
        per_step[key] = per_step.get(key, 0) + 1
    assert reports and max(per_step.values()) == 1


def test_the_leader_proposes_each_step_once_and_entries_never_disagree():
    _, apps = run(n=5, steps=20, link=LOSSY, crashes=(Crash(1.5, "leader", down_s=0.3),))
    proposes = [(e.step, e.drone) for app in apps for e in app.rows if e.event == "propose"]
    steps = [s for s, _ in proposes]
    assert len(steps) == len(set(steps))
    index_of_step = {}
    for app in apps:
        for e in app.rows:
            if e.event == "apply":
                assert index_of_step.setdefault(e.step, e.index) == e.index


# ---------------------------------------------------------------- payloads and checks

def test_report_round_trip_fits_one_packet():
    report = SensorModel(fixed(40)).measure(3, 0.0, np.random.default_rng(1))
    data = payload_encode(report_payload(7, report))
    assert len(data) <= MAX_PAYLOAD_BYTES
    assert report_from_payload(payload_decode(data), 40) == (7, report)


@pytest.mark.parametrize("change", [
    {"k": -1}, {"k": 1.0}, {"gnss": [1, 2]}, {"ins": [1, 2, "x"]}, {"ranges": [1.0, None]},
    {"ranges": [1.0, None, -2.0]}, {"extra": 1},
])
def test_malformed_reports_are_ignored(change):
    payload = {**report_payload(1, Report((1.0, 2.0, 3.0), (1.0, 2.0, 3.0), (None, 1.0, 2.0))), **change}
    assert report_from_payload(payload, 3) is None


def test_command_from_decision_rounds_and_marks_missing_drones():
    cmd = command_from_decision(4, Decision({0: (1.23456, 2.0, 3.0), 2: (0.0, 0.0, 0.0)}, frozenset({2})), 3)
    assert cmd == {"k": 4, "pos": [[1.235, 2.0, 3.0], None, [0.0, 0.0, 0.0]], "faulty": [2]}
    assert check_command(cmd, 3) == cmd


def test_numpy_verifier_output_is_accepted():
    """Luís's LeaderNode returns NumPy arrays and may compute faulty ids with NumPy."""
    decision = Decision({0: np.array([1.23456, 2.0, 3.0]), 1: np.array([4.0, 5.0, 6.0], dtype=np.float32)},
                        frozenset({np.int64(1)}))
    cmd = command_from_decision(4, decision, 2)
    assert cmd == {"k": 4, "pos": [[1.235, 2.0, 3.0], [4.0, 5.0, 6.0]], "faulty": [1]}
    assert type(cmd["faulty"][0]) is int and type(cmd["pos"][0][0]) is float   # plain JSON types in the log
    assert check_command(cmd, 2) == cmd


@pytest.mark.parametrize("decision", [
    Decision({5: (1.0, 2.0, 3.0)}), Decision({0: (1.0, 2.0)}), Decision({0: (1.0, 2.0, float("nan"))}),
    Decision({}, frozenset({7})), Decision({0: np.array([1.0, 2.0])}), Decision({0: np.array([1.0, np.inf, 0.0])}),
    Decision({0: ("a", "b", "c")}), Decision({1.5: (1.0, 2.0, 3.0)}), Decision({True: (1.0, 2.0, 3.0)}),
])
def test_unusable_verifier_output_is_an_error(decision):
    with pytest.raises(ValueError):
        command_from_decision(0, decision, 3)


@pytest.mark.parametrize("command", [None, {"k": 0}, {"k": 0, "pos": [], "faulty": []},
                                     {"k": 0, "pos": [None, None, None], "faulty": [3]}])
def test_malformed_log_entries_are_an_error(command):
    with pytest.raises(ValueError):
        check_command(command, 3)


@pytest.mark.parametrize("args", [(0.2, 0.2, 5), (0.2, 0.0, 5), (0.2, 0.05, -1), (0.2, 0.05, 1.5)])
def test_step_clock_rejects_bad_settings(args):
    with pytest.raises(ValueError):
        StepClock(*args)


# ---------------------------------------------------------------- swarmcheck.py

COLUMNS = ["t", "drone", "event", "term", "step", "index", "peer", "kind", "size", "error_m"]


def run_swarmcheck(tmp_path, name, seed, params):
    out = tmp_path / name
    subprocess.run([sys.executable, "swarmcheck.py", "--params", json.dumps(params),
                    "--seed", str(seed), "--out", str(out)], cwd=SIM, check=True)
    return out


def test_swarmcheck_writes_one_file_and_same_seed_gives_same_file(tmp_path):
    params = {"n": 5, "steps": 10, "crash_leader_at_s": [1.0], "down_s": 0.3, "spoofed": 1}
    a = run_swarmcheck(tmp_path, "a.csv", 3, params)
    b = run_swarmcheck(tmp_path, "b.csv", 3, params)
    df = pd.read_csv(a)
    assert list(df.columns) == COLUMNS
    assert {"leader", "crash", "propose", "apply", "send"} <= set(df.event)
    assert set(df[df.event == "send"].kind) >= {"AppendEntries", "AppendReply", "Report"}
    assert a.read_bytes() == b.read_bytes()


def test_swarmcheck_without_message_rows(tmp_path):
    df = pd.read_csv(run_swarmcheck(tmp_path, "m.csv", 1, {"n": 3, "steps": 3, "log_messages": False}))
    assert "send" not in set(df.event)


@pytest.mark.parametrize("raw", [
    {"n": 41}, {"steps": -1}, {"step_ms": 0}, {"collect_ms": 200.0}, {"spoofed": 18}, {"spoofed": -1},
    {"gnss_noise_m": -1}, {"prevote": 1}, {"log_messages": "yes"}, {"tail_s": -1}, {"nope": 1},
    {"heartbeat_ms": 300.0}, {"verifier": "nope"}, {"verifier": "madhwal", "verifier_f": -1},
    {"n": 7, "verifier": "madhwal", "verifier_f": 4}, {"verifier_f": 1}, {"verifier": "paper", "verifier_f": 1},
    {"verifier": "madhwal", "gnss_noise_m": 0}, {"verifier": "hybrid", "gnss_noise_m": 0},
    {"verifier": "madhwal", "gnss_noise_m": 1e-200},   # its square is 0
])
def test_swarmcheck_rejects_bad_parameters(raw):
    from swarmcheck import parse_params
    with pytest.raises(ValueError):
        parse_params(raw)


def test_spoofed_drones_are_chosen_from_the_seed():
    from swarmcheck import parse_params, spoof_offsets
    p = parse_params({"n": 10, "spoofed": 3, "spoof_m": 30.0})
    a, b = spoof_offsets(p, 5), spoof_offsets(p, 5)
    assert a == b and len(a) == 3 and all(max(abs(x) for x in off) <= 30.0 for off in a.values())


def swarm_error(**params):
    from swarmcheck import parse_params, simulate
    df = pd.DataFrame(simulate(parse_params({"n": 7, "steps": 10, "log_messages": False, **params}), 1))
    applies = df[df.event == "apply"]
    assert len(applies) == 63   # every drone applies the 9 steps after the first election, whatever the verifier
    return applies.error_m.mean()


@pytest.mark.parametrize("verifier, leader", [("madhwal", "LeaderMadhwal"), ("paper", "LeaderPaper"),
                                              ("hybrid", "LeaderHybrid")])
def test_every_verifier_name_runs_its_own_leader_in_the_swarm(verifier, leader):
    from swarmcheck import make_verifier, parse_params
    assert type(make_verifier(parse_params({"verifier": verifier}))._make_leader([])).__name__ == leader
    # a different error than trusting every report shows the chosen verifier really ran
    assert swarm_error(spoofed=2, verifier=verifier) != pytest.approx(swarm_error(spoofed=2))


@pytest.mark.parametrize("verifier", ["madhwal", "paper", "hybrid"])
@pytest.mark.parametrize("n", [3, 4])
def test_every_verifier_survives_steps_with_few_reports(verifier, n):
    # after the leader crash the new leader decides some steps with only a few reports
    from swarmcheck import parse_params, simulate
    p = parse_params({"n": n, "steps": 8, "spoofed": 1, "crash_leader_at_s": [0.9], "down_s": 0.5,
                      "log_messages": False, "verifier": verifier})
    assert any(r["event"] == "apply" and r["t"] > 0.9 for r in simulate(p, 2))   # steps go on after the crash


@pytest.mark.parametrize("verifier", ["trust", "madhwal", "paper", "hybrid"])
def test_every_verifier_gives_the_same_run_for_the_same_seed(verifier):
    from swarmcheck import parse_params, simulate
    p = parse_params({"n": 7, "steps": 8, "spoofed": 2, "crash_leader_at_s": [0.9], "down_s": 0.5,
                      "verifier": verifier})
    assert pd.DataFrame(simulate(p, 4)).equals(pd.DataFrame(simulate(p, 4)))


@pytest.mark.parametrize("verifier", ["madhwal", "hybrid"])
def test_madhwal_and_hybrid_correct_spoofed_drones_in_the_swarm(verifier):
    trust, checked = swarm_error(spoofed=2), swarm_error(spoofed=2, verifier=verifier)
    assert trust > 5 and checked < trust * 0.7


def test_verifier_f_defaults_to_the_largest_f_with_n_at_least_2f_plus_1():
    from swarmcheck import make_verifier, parse_params
    assert make_verifier(parse_params({"n": 9, "verifier": "hybrid"}))._f == 4
    assert make_verifier(parse_params({"n": 9, "verifier": "hybrid", "verifier_f": 1}))._f == 1
