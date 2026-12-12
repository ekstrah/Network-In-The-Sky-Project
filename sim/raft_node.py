"""Raft drones on the simulated network (network.py).

RaftProtocol is the protocol object that SimNetwork runs per drone. It keeps
the drone's RaftState, feeds timers and messages to the pure handlers in
raft_core.py, and carries out the effects they return. An application on top
(swarm_app.py) gets committed entries in order and can propose new ones.

Leader selection plugs in through LeaderSelection. Raft stays safe whatever
it returns (at most one leader per term), because it only decides *when* a
drone starts an election and *which* drone the leader hands over to; the
voting rules stay untouched. A bad selection can only cost time.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

import raft_core as core
from network import HEADER_BYTES, payload_encode
from raft_core import (
    HEARD_FROM_LEADER, RESET_ELECTION_TIMER, START_HEARTBEAT_TIMER, START_QUORUM_TIMER, Apply, RaftConfig,
    RaftState, Role, Send,
)
from raft_messages import MESSAGE_TYPES, from_payload, to_payload
from raft_params import is_num

# Child of the run seed for Raft's randomness. network.seed_split uses 0 and 1
# and plans 2 for the flight; SeedSequence children depend only on the index.
RAFT_STREAM = 3


class LeaderSelection(Protocol):
    """What the leader-selection part provides. It may keep references to anything it needs (positions, links)."""

    def election_timeout_s(self, node_id: int, rng: np.random.Generator) -> float:
        """How long drone node_id waits without hearing a leader before it starts an election."""

    def preferred_leader(self, leader_id: int, term: int, now: float) -> int | None:
        """Asked by the current leader on every heartbeat: the drone that should lead instead, or None."""


class RaftApp(Protocol):
    """An application on top of Raft (swarm_app.py). Each drone has its own instance."""

    def on_start(self, raft: "RaftHandle") -> None: ...
    def on_timer(self, raft: "RaftHandle", name) -> None: ...
    def on_message(self, raft: "RaftHandle", src: int, payload: dict) -> None: ...
    def on_apply(self, raft: "RaftHandle", index: int, command: dict | None) -> None: ...
    def on_restart(self, raft: "RaftHandle") -> None: ...


@dataclass(frozen=True)
class RandomTimeouts:
    """Plain Raft: uniform random election timeouts (150-300 ms as in the paper) and no preferred leader."""
    min_s: float = 0.150
    max_s: float = 0.300

    def __post_init__(self):
        if not (is_num(self.min_s) and is_num(self.max_s) and 0 < self.min_s <= self.max_s):
            raise ValueError("RandomTimeouts needs finite 0 < min_s <= max_s")

    def election_timeout_s(self, node_id, rng):
        return float(rng.uniform(self.min_s, self.max_s))

    def preferred_leader(self, leader_id, term, now):
        return None


@dataclass(frozen=True)
class Timing:
    """Raft's clocks, in seconds."""
    heartbeat_s: float = 0.050   # leader -> followers
    lease_s: float = 0.150       # after hearing the leader, refuse PreVotes this long (the minimum election timeout)
    quorum_s: float = 0.300      # CheckQuorum interval (the maximum election timeout)

    def __post_init__(self):
        if not all(is_num(v) and v > 0 for v in (self.heartbeat_s, self.lease_s, self.quorum_s)):
            raise ValueError("Timing values must be finite numbers > 0")


@dataclass(frozen=True)
class Crash:
    """Drone `who` (an id, or "leader": whoever leads at that moment) stops at at_s; restarts after down_s, or never."""
    at_s: float
    who: int | str
    down_s: float | None = None

    def __post_init__(self):
        if not (is_num(self.at_s) and self.at_s >= 0):
            raise ValueError("Crash.at_s must be a finite number >= 0")
        if not (self.who == "leader" or (type(self.who) is int and self.who >= 0)):
            raise ValueError('Crash.who must be a drone id or "leader"')
        if self.down_s is not None and not (is_num(self.down_s) and self.down_s >= 0):
            raise ValueError("Crash.down_s must be None or a finite number >= 0")


@dataclass(frozen=True)
class Change:
    """One row of the history: a drone changed role or term, crashed or restarted."""
    t: float
    drone: int
    event: str   # follower, pre_candidate, candidate, leader, crash, restart
    term: int


@dataclass(frozen=True)
class Sent:
    """One message a drone handed to the network."""
    t: float
    drone: int
    peer: int
    kind: str    # the payload's type (e.g. AppendEntries, Report); Heartbeat for an empty AppendEntries
    size: int    # bytes on the wire, headers included


class RaftHandle:
    """What the application sees of its drone: Raft's view, the clock, and its own messages and timers."""

    def __init__(self, protocol, node):
        self._protocol = protocol
        self._node = node

    @property
    def id(self):
        return self._protocol.state.id

    @property
    def now(self):
        return self._node.now

    @property
    def leader(self):
        return self._protocol.state.leader

    @property
    def is_leader(self):
        return self._protocol.state.role is Role.LEADER

    def send(self, dst, payload):
        if not isinstance(payload, dict) or payload.get("type") in MESSAGE_TYPES:
            raise ValueError("application payloads must be dicts whose type is not a Raft message")
        return self._protocol.send(self._node, dst, payload)

    def set_timer(self, delay_s, name):
        self._node.set_timer(delay_s, ("app", name))

    def propose(self, command):
        """Leader only: append command to the replicated log. Its log index, or None if not leader."""
        return self._protocol.propose(self._node, command)


class RaftProtocol:
    def __init__(self, node_id, n, rng, selection, timing, config, crashes=(), app=None):
        self.state = RaftState(id=node_id, n=n, config=config)
        self.up = True
        self.changes = []          # this drone's history, oldest first
        self.sent = []             # every message this drone sent
        self._rng = rng
        self._selection = selection
        self._timing = timing
        self._crashes = crashes
        self._app = app
        self._handle = None
        self._election_gen = 0     # timers cannot be cancelled: only the newest election timer counts
        self._last_leader_contact = None

    # ------------------------------------------------ called by SimNetwork

    def on_start(self, node):
        self._handle = RaftHandle(self, node)
        self._record(node, self.state.role.value)
        for i, crash in enumerate(self._crashes):
            if crash.who in ("leader", self.state.id):
                node.set_timer(crash.at_s, ("crash", i))
        self._apply(node, (self.state, (RESET_ELECTION_TIMER,)))
        if self._app is not None:
            self._app.on_start(self._handle)

    def on_timer(self, node, name):
        kind, arg = name
        if kind == "crash":
            self._crash(node, self._crashes[arg])
        elif kind == "restart":
            self._restart(node)
        elif not self.up:
            pass
        elif kind == "election" and arg == self._election_gen:
            self._apply(node, core.on_election_timeout(self.state))
        elif kind == "heartbeat" and arg == self.state.term:
            self._heartbeat(node)
        elif kind == "quorum" and arg == self.state.term:
            self._apply(node, core.on_quorum_timeout(self.state))
        elif kind == "app" and self._app is not None:
            self._app.on_timer(self._handle, arg)

    def on_message(self, node, src, payload):
        if not self.up:
            return
        msg = from_payload(payload)
        if msg is not None:
            self._apply(node, core.on_message(self.state, src, msg, self._in_lease(node)))
        elif (self._app is not None and isinstance(payload, dict) and isinstance(payload.get("type"), str)
              and payload["type"] not in MESSAGE_TYPES):
            self._app.on_message(self._handle, src, payload)

    # ------------------------------------------------ used by RaftHandle

    def send(self, node, dst, payload):
        ret = node.send(dst, payload)
        if ret == 0:
            size = len(payload_encode(payload)) + HEADER_BYTES
            kind = payload["type"]
            if kind == "AppendEntries" and not payload["entries"]:
                kind = "Heartbeat"   # an AppendEntries without entries
            self.sent.append(Sent(node.now, self.state.id, dst, kind, size))
        return ret

    def propose(self, node, command):
        if not self.up or self.state.role is not Role.LEADER:
            return None
        self._apply(node, core.propose(self.state, command))
        return len(self.state.log)

    # ------------------------------------------------ internals

    def _in_lease(self, node):
        if self.state.role is Role.LEADER:
            return True
        last = self._last_leader_contact
        return last is not None and node.now - last < self._timing.lease_s

    def _heartbeat(self, node):
        preferred = None
        if self.state.role is Role.LEADER:
            preferred = self._selection.preferred_leader(self.state.id, self.state.term, node.now)
        self._apply(node, core.on_heartbeat_timeout(self.state, preferred))

    def _crash(self, node, crash):
        if not self.up or (crash.who == "leader" and self.state.role is not Role.LEADER):
            return
        self.up = False
        self._record(node, "crash")
        if crash.down_s is not None:
            node.set_timer(crash.down_s, ("restart", None))

    def _restart(self, node):
        if self.up:
            return
        self.up = True
        self.state = core.recovered(self.state)
        self._last_leader_contact = None
        self._record(node, "restart")
        self._apply(node, (self.state, (RESET_ELECTION_TIMER,)))
        if self._app is not None:
            self._app.on_restart(self._handle)

    def _apply(self, node, step):
        new, effects = step
        changed = (new.role, new.term) != (self.state.role, self.state.term)
        self.state = new
        if changed:
            self._record(node, new.role.value)
        for effect in effects:
            self._execute(node, effect)

    def _execute(self, node, effect):
        if isinstance(effect, Send):
            if self.send(node, effect.dst, to_payload(effect.msg)) != 0:
                raise RuntimeError(f"network refused {type(effect.msg).__name__} to drone {effect.dst} "
                                   "(too large for one packet?)")
        elif isinstance(effect, Apply):
            if self._app is not None:
                self._app.on_apply(self._handle, effect.index, effect.entry.command)
        elif effect == RESET_ELECTION_TIMER:
            self._reset_election_timer(node)
        elif effect == START_HEARTBEAT_TIMER:
            node.set_timer(self._timing.heartbeat_s, ("heartbeat", self.state.term))
        elif effect == START_QUORUM_TIMER:
            node.set_timer(self._timing.quorum_s, ("quorum", self.state.term))
        elif effect == HEARD_FROM_LEADER:
            self._last_leader_contact = node.now
        else:
            raise TypeError(f"unknown effect {effect!r}")

    def _reset_election_timer(self, node):
        timeout = self._selection.election_timeout_s(self.state.id, self._rng)
        if not (is_num(timeout) and timeout >= 0):
            raise ValueError(f"election_timeout_s returned {timeout!r}; need a finite number >= 0")
        self._election_gen += 1
        node.set_timer(timeout, ("election", self._election_gen))

    def _record(self, node, event):
        self.changes.append(Change(node.now, self.state.id, event, self.state.term))


def build_swarm(n, seed, selection=None, crashes=(), apps=None, config=None, timing=None):
    """One RaftProtocol per drone, each with its own random stream derived from the run seed."""
    for crash in crashes:
        if crash.who != "leader" and crash.who >= n:
            raise ValueError(f"Crash of drone {crash.who}, but the swarm has drones 0..{n - 1}")
    if apps is not None and len(apps) != n:
        raise ValueError("apps needs one application per drone")
    timing = timing if timing is not None else Timing()
    selection = selection if selection is not None else RandomTimeouts()
    config = config if config is not None else RaftConfig()
    streams = np.random.SeedSequence(seed).spawn(RAFT_STREAM + 1)[RAFT_STREAM].spawn(n)
    return [RaftProtocol(i, n, np.random.default_rng(s), selection, timing, config, tuple(crashes),
                         apps[i] if apps is not None else None)
            for i, s in enumerate(streams)]


def history(protocols):
    """All drones' changes, ordered by time (and drone, for changes at the same time)."""
    return tuple(sorted((c for p in protocols for c in p.changes), key=lambda c: (c.t, c.drone)))


def messages(protocols):
    """All messages sent, ordered by time and drone."""
    return tuple(sorted((m for p in protocols for m in p.sent), key=lambda m: (m.t, m.drone)))


def leaders_by_term(changes):
    """{term: set of drones that became leader in it}. Election Safety: every set has one drone."""
    leaders = {}
    for c in changes:
        if c.event == "leader":
            leaders = {**leaders, c.term: leaders.get(c.term, frozenset()) | {c.drone}}
    return leaders
