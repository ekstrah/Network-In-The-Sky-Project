"""SwarmRaft on top of Raft: one log entry per time step.

At every step k (the workflow of the SwarmRaft paper, Section III.A):

  1. Sense      each drone measures its GNSS position, its INS estimate and its distances to the others.
  2. Inform     it sends this report to the leader it knows; the leader keeps its own.
  3. Decide     after collect_s the leader hands all reports to the Verifier, which returns the
                positions to use and the drones it considers faulty.  <- Luís's part plugs in here
  4. Replicate  the leader proposes the decision as one log entry; Raft copies it to a majority.
  5. Apply      every drone applies the committed entry: the swarm agrees on the positions of step k.

Until Luís's verifier exists, TrustReports stands in: it accepts every GNSS report and flags nobody.
The drones do not move yet (link_model.positions_fixed), so INS is the true position plus noise.
"""

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol

import numpy as np

from raft_params import is_num

DECIMALS = 3       # positions and ranges go over the network in millimetres: one step fits one packet
SENSOR_STREAM = 4  # child of the run seed for sensor noise (network uses 0 and 1, flight 2, raft_node 3)


def _vector(v):
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(is_num(x) for x in v)


@dataclass(frozen=True)
class Report:
    """What one drone measured at one step."""
    gnss: tuple[float, float, float]
    ins: tuple[float, float, float]
    ranges: tuple[float | None, ...]   # measured distance to every drone; None for itself


@dataclass(frozen=True)
class Decision:
    """The verifier's answer for one step."""
    positions: Mapping[int, tuple[float, float, float]]   # drone -> position the swarm should use
    faulty: frozenset[int] = frozenset()


class Verifier(Protocol):
    """What the leader runs on the reports of one step. Luís's LeaderNode goes behind this interface."""

    def decide(self, step: int, reports: Mapping[int, Report], previous: Mapping[int, tuple]) -> Decision:
        """reports: drone -> its report; drones whose report did not arrive are missing.
        previous: the positions the swarm agreed on last (the trusted start positions at first)."""


class TrustReports:
    """Placeholder until Luís's verifier: use every drone's GNSS report as it is, flag nobody."""

    def decide(self, step, reports, previous):
        return Decision({i: r.gnss for i, r in reports.items()})


@dataclass(frozen=True)
class SensorModel:
    """True positions plus Gaussian noise; spoofed drones add a fixed offset to their GNSS."""
    true_positions: Callable[[float], np.ndarray]   # t -> array (n, 3)
    gnss_noise_m: float = 1.0
    ins_noise_m: float = 0.5
    range_noise_m: float = 0.2
    spoof_offsets: Mapping[int, tuple] = field(default_factory=dict)   # drone -> GNSS offset in metres

    def measure(self, drone, t, rng):
        p = np.asarray(self.true_positions(t), dtype=float)
        offset = np.asarray(self.spoof_offsets.get(drone, (0.0, 0.0, 0.0)), dtype=float)
        gnss = p[drone] + rng.normal(0, self.gnss_noise_m, 3) + offset
        ins = p[drone] + rng.normal(0, self.ins_noise_m, 3)
        dist = np.linalg.norm(p - p[drone], axis=1) + rng.normal(0, self.range_noise_m, len(p))
        ranges = tuple(None if j == drone else max(0.0, float(d)) for j, d in enumerate(dist))
        return Report(_round(gnss), _round(ins), tuple(None if r is None else round(r, DECIMALS) for r in ranges))


def _round(v):
    return tuple(round(float(x), DECIMALS) for x in v)


# ---------------------------------------------------------------- payloads

def report_payload(step, report):
    return {"type": "Report", "k": step, "gnss": list(report.gnss), "ins": list(report.ins),
            "ranges": list(report.ranges)}


def report_from_payload(payload, n):
    """(step, Report) from a received payload, or None. Never raises: payloads are untrusted input."""
    if not (isinstance(payload, dict) and payload.keys() == {"type", "k", "gnss", "ins", "ranges"}):
        return None
    k, ranges = payload["k"], payload["ranges"]
    ok = (type(k) is int and k >= 0 and _vector(payload["gnss"]) and _vector(payload["ins"])
          and isinstance(ranges, list) and len(ranges) == n
          and all(r is None or (is_num(r) and r >= 0) for r in ranges))
    if not ok:
        return None
    return k, Report(tuple(payload["gnss"]), tuple(payload["ins"]), tuple(ranges))


def _drone_id(i, n):
    """i as a plain int if it names a drone (NumPy integers allowed), else None."""
    if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < n:
        return None
    return int(i)


def _position(p):
    """p as three rounded plain floats (list, tuple or NumPy array), else None."""
    try:
        v = np.asarray(p, dtype=float)
    except (TypeError, ValueError):
        return None
    return _round(v) if v.shape == (3,) and np.isfinite(v).all() else None


def command_from_decision(step, decision, n):
    """The log entry for one step. Raises ValueError if the verifier returned something unusable."""
    if None in [_drone_id(i, n) for i in [*decision.positions, *decision.faulty]]:
        raise ValueError(f"verifier returned drone ids that are not ints in 0..{n - 1}")
    positions = {int(i): _position(p) for i, p in decision.positions.items()}
    if None in positions.values():
        raise ValueError("verifier returned a position that is not three finite numbers")
    pos = [list(positions[i]) if i in positions else None for i in range(n)]
    return {"k": step, "pos": pos, "faulty": sorted({int(i) for i in decision.faulty})}


def check_command(command, n):
    """A committed entry must be a well-formed step: the leader built it, so anything else is a bug."""
    ok = (isinstance(command, dict) and command.keys() == {"k", "pos", "faulty"}
          and type(command["k"]) is int and isinstance(command["pos"], list) and len(command["pos"]) == n
          and all(p is None or _vector(p) for p in command["pos"])
          and isinstance(command["faulty"], list) and all(type(i) is int and 0 <= i < n for i in command["faulty"]))
    if not ok:
        raise ValueError(f"malformed SwarmRaft log entry: {command!r}")
    return command


# ---------------------------------------------------------------- the application

@dataclass(frozen=True)
class StepEvent:
    """One row of the application log."""
    t: float
    drone: int
    event: str           # propose, apply, no_leader
    step: int
    index: int | None    # log index of the entry
    error_m: float | None = None   # apply: mean distance between agreed and true positions


@dataclass(frozen=True)
class StepClock:
    step_s: float = 0.2      # one SwarmRaft step every 200 ms
    collect_s: float = 0.05  # the leader decides 50 ms after the step starts
    steps: int = 50

    def __post_init__(self):
        if not (is_num(self.step_s) and is_num(self.collect_s) and 0 < self.collect_s < self.step_s):
            raise ValueError("StepClock needs 0 < collect_s < step_s")
        if not (type(self.steps) is int and self.steps >= 0):
            raise ValueError("StepClock.steps must be an int >= 0")


class SwarmApp:
    """One drone's SwarmRaft application (a RaftApp, see raft_node.py)."""

    def __init__(self, n, sensors, verifier, rng, clock, start_positions):
        self.n = n
        self.rows = []                 # StepEvents; kept across restarts (they are measurements)
        self._sensors = sensors
        self._verifier = verifier
        self._rng = rng
        self._clock = clock
        self._start = {i: _round(p) for i, p in enumerate(start_positions)}
        self._life = 0                 # bumped on restart: timers set before a crash are ignored
        self._reset()

    def _reset(self):
        self.latest = dict(self._start)   # last agreed position per drone (volatile: rebuilt from the log)
        self._inbox = {}                  # leader: step -> {drone: Report}
        self._decided = frozenset()       # leader: steps already proposed

    # ------------------------------------------------ RaftApp

    def on_start(self, raft):
        if self._clock.steps > 0:
            self._set_timer(raft, 0.0, "step", 0)

    def on_restart(self, raft):
        self._reset()
        self._life += 1
        k = math.floor(raft.now / self._clock.step_s + 1e-9) + 1
        if k < self._clock.steps:
            self._set_timer(raft, k * self._clock.step_s - raft.now, "step", k)

    def on_timer(self, raft, name):
        kind, k, life = name
        if life != self._life:
            return
        if kind == "step":
            self._sense_and_inform(raft, k)
        elif kind == "decide":
            self._decide(raft, k)

    def on_message(self, raft, src, payload):
        parsed = report_from_payload(payload, self.n) if payload.get("type") == "Report" else None
        if parsed is not None and raft.is_leader and parsed[0] not in self._decided:
            self._store(parsed[0], src, parsed[1])

    def on_apply(self, raft, index, command):
        command = check_command(command, self.n)
        agreed = {i: tuple(p) for i, p in enumerate(command["pos"]) if p is not None}
        self.latest = {**self.latest, **agreed}
        self.rows.append(StepEvent(raft.now, raft.id, "apply", command["k"], index,
                                   self._error(command["k"], agreed)))

    # ------------------------------------------------ steps

    def _sense_and_inform(self, raft, k):
        report = self._sensors.measure(raft.id, raft.now, self._rng)
        if raft.is_leader:
            self._store(k, raft.id, report)
            self._set_timer(raft, self._clock.collect_s, "decide", k)
        elif raft.leader is not None:
            raft.send(raft.leader, report_payload(k, report))
        else:
            self.rows.append(StepEvent(raft.now, raft.id, "no_leader", k, None))
        if k + 1 < self._clock.steps:
            self._set_timer(raft, (k + 1) * self._clock.step_s - raft.now, "step", k + 1)   # absolute schedule

    def _set_timer(self, raft, delay_s, kind, k):
        raft.set_timer(delay_s, (kind, k, self._life))

    def _store(self, k, drone, report):
        self._inbox = {**self._inbox, k: {**self._inbox.get(k, {}), drone: report}}

    def _decide(self, raft, k):
        if not raft.is_leader or k in self._decided:
            return
        reports = self._inbox.get(k, {})
        self._inbox = {s: r for s, r in self._inbox.items() if s > k}
        self._decided = self._decided | {k}
        decision = self._verifier.decide(k, reports, dict(self.latest))
        index = raft.propose(command_from_decision(k, decision, self.n))
        if index is not None:
            self.rows.append(StepEvent(raft.now, raft.id, "propose", k, index))

    def _error(self, k, agreed):
        if not agreed:
            return None
        truth = np.asarray(self._sensors.true_positions(k * self._clock.step_s), dtype=float)
        return float(np.mean([np.linalg.norm(np.asarray(p) - truth[i]) for i, p in agreed.items()]))


def build_apps(n, seed, sensors, verifier, clock, start_positions):
    """One SwarmApp per drone, each with its own sensor-noise stream derived from the run seed."""
    streams = np.random.SeedSequence(seed).spawn(SENSOR_STREAM + 1)[SENSOR_STREAM].spawn(n)
    return [SwarmApp(n, sensors, verifier, np.random.default_rng(s), clock, start_positions) for s in streams]
"""
NOTE: verifier is now a lambda functio verifier=LeaderVerifier(lambda d: LeaderMadhwal(d, alt_config=True))
      that returns a LeaderVerifier object, created based on the LeaderMadhwak
"""

