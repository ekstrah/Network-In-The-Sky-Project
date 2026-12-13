"""Tests for the leader classes in sim/leader_node.py, on their own and through the LeaderVerifier wrapper.

Run: .venv/bin/python -m pytest tests -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest

SIM = Path(__file__).resolve().parents[1] / "sim"
sys.path.insert(0, str(SIM))

from leader_node import LeaderHybrid, LeaderMadhwal, LeaderPaper  # noqa: E402
from leader_wrapper import DroneView, LeaderVerifier  # noqa: E402
from swarm_app import Report, command_from_decision  # noqa: E402

N = 9
SPOOFED = {2: np.array([25.0, -20.0, 30.0])}
CLASSES = [LeaderPaper, LeaderHybrid]


def swarm(n=N, spoofed=SPOOFED, gnss_m=0.0, ins_m=0.0, range_m=0.0, seed=3):
    """True positions plus what each drone reports: GNSS (spoofed for some), INS, ranges to the others."""
    rng = np.random.default_rng(seed)
    true = rng.uniform(0, 100, (n, 3))
    gnss = true + rng.normal(0, gnss_m, (n, 3)) if gnss_m else true.copy()
    for i, offset in spoofed.items():
        gnss[i] = gnss[i] + offset
    ins = true + rng.normal(0, ins_m, (n, 3)) if ins_m else true.copy()
    ranges = [[None if i == j else float(np.linalg.norm(true[i] - true[j]) + (rng.normal(0, range_m) if range_m else 0))
               for j in range(n)] for i in range(n)]
    return true, gnss, ins, ranges


def views(true, gnss, ins, ranges, skip=()):
    return [DroneView(i, gnss[i], ins[i], true[i], {j: d for j, d in enumerate(ranges[i]) if d is not None})
            for i in range(len(true)) if i not in skip]


@pytest.mark.parametrize("cls", CLASSES)
def test_finds_and_recovers_the_spoofed_drone(cls):
    true, gnss, ins, ranges = swarm()
    positions, faulty = cls(views(true, gnss, ins, ranges)).step_consensus(f=1)
    assert set(faulty) == {2}
    assert np.linalg.norm(np.asarray(positions[2]) - true[2]) < 0.01
    assert all(np.array_equal(positions[i], gnss[i]) for i in range(N) if i != 2)


@pytest.mark.parametrize("cls", CLASSES)
def test_flags_nobody_without_spoofing(cls):
    true, gnss, ins, ranges = swarm(spoofed={})
    positions, faulty = cls(views(true, gnss, ins, ranges)).step_consensus(f=1)
    assert set(faulty) == set()
    assert sorted(positions) == list(range(N))


@pytest.mark.parametrize("cls", CLASSES)
def test_works_when_a_report_is_missing(cls):
    true, gnss, ins, ranges = swarm()
    positions, faulty = cls(views(true, gnss, ins, ranges, skip={5})).step_consensus(f=1)
    assert set(faulty) == {2}
    assert sorted(positions) == [i for i in range(N) if i != 5]


@pytest.mark.parametrize("cls", CLASSES)
def test_runs_with_noisy_sensors(cls):
    true, gnss, ins, ranges = swarm(gnss_m=1.0, ins_m=0.5, range_m=0.2)
    positions, faulty = cls(views(true, gnss, ins, ranges)).step_consensus(f=1)
    assert sorted(positions) == list(range(N))
    assert all(np.isfinite(np.asarray(p, dtype=float)).all() for p in positions.values())


def test_hybrid_catches_spoofing_and_leaves_honest_drones_alone_with_noise():
    caught = 0
    for seed in range(20):
        true, gnss, ins, ranges = swarm(spoofed={2: np.array([30.0, -30.0, 30.0])},
                                        gnss_m=1.0, ins_m=0.5, range_m=0.2, seed=seed)
        positions, faulty = LeaderHybrid(views(true, gnss, ins, ranges)).step_consensus(f=(N - 1) // 2)
        assert set(faulty) <= {2}, f"seed {seed}: honest drone flagged"
        if 2 in faulty:
            caught += 1
            assert np.linalg.norm(np.asarray(positions[2]) - true[2]) < 3.0, f"seed {seed}"
    assert caught >= 16


@pytest.mark.parametrize("make", [LeaderPaper, LeaderHybrid, lambda d: LeaderMadhwal(d, alt_config=True)])
def test_plugs_into_the_verifier_slot(make):
    true, gnss, ins, ranges = swarm()
    reports = {i: Report(tuple(gnss[i]), tuple(ins[i]), tuple(ranges[i])) for i in range(N)}
    previous = {i: tuple(true[i]) for i in range(N)}
    decision = LeaderVerifier(make).decide(7, reports, previous)
    assert decision.faulty == frozenset({2})
    command = command_from_decision(7, decision, N)
    assert command["faulty"] == [2]
    # LeaderMadhwal keeps a small share of the spoofed GNSS in its estimate, so allow a tenth of the offset
    assert np.linalg.norm(np.array(command["pos"][2]) - true[2]) < 0.1 * np.linalg.norm(SPOOFED[2])
