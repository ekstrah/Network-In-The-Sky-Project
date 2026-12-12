"""Tests for Raft, step 1: leader election and heartbeats on the simulated network.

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
from raft_core import (  # noqa: E402
    RESET_ELECTION_TIMER, START_HEARTBEAT_TIMER, Entry, RaftConfig, RaftState, Role, Send,
    become_leader, on_election_timeout, on_heartbeat_timeout, on_message, recovered,
)
from raft_messages import (  # noqa: E402
    AppendEntries, AppendReply, RequestVote, TimeoutNow, VoteReply, from_payload, to_payload,
)
from raft_node import Crash, RandomTimeouts, build_swarm, history, leaders_by_term  # noqa: E402


def sends(effects):
    return [e for e in effects if isinstance(e, Send)]


def sent_to(effects):
    return sorted(e.dst for e in sends(effects))


NO_PREVOTE = RaftConfig(prevote=False)   # plain Raft elections, as in the paper


def leader_state(node_id=0, n=3, term=2):
    return become_leader(RaftState(id=node_id, n=n, term=term, voted_for=node_id))[0]


# ---------------------------------------------------------------- pure core: elections

def test_follower_timeout_starts_an_election_and_asks_everyone():
    s, eff = on_election_timeout(RaftState(id=0, n=5, config=NO_PREVOTE))
    assert (s.role, s.term, s.voted_for, s.votes) == (Role.CANDIDATE, 1, 0, frozenset({0}))
    assert sent_to(eff) == [1, 2, 3, 4]
    assert all(e.msg == RequestVote(term=1, last_log_index=0, last_log_term=0) for e in sends(eff))
    assert RESET_ELECTION_TIMER in eff


def test_a_single_drone_becomes_leader_on_its_first_timeout():
    s, eff = on_election_timeout(RaftState(id=0, n=1))
    assert (s.role, s.leader, s.term) == (Role.LEADER, 0, 1)
    assert START_HEARTBEAT_TIMER in eff


def test_a_leader_ignores_election_timeouts():
    leader = leader_state()
    assert on_election_timeout(leader) == (leader, ())


def test_one_vote_per_term():
    s, eff = on_message(RaftState(id=0, n=5), 1, RequestVote(1, 0, 0))
    assert (s.term, s.voted_for) == (1, 1)
    assert sends(eff) == [Send(1, VoteReply(1, True))] and RESET_ELECTION_TIMER in eff
    s, eff = on_message(s, 2, RequestVote(1, 0, 0))
    assert s.voted_for == 1
    assert sends(eff) == [Send(2, VoteReply(1, False))] and RESET_ELECTION_TIMER not in eff


def test_a_repeated_request_from_the_same_candidate_gets_the_vote_again():
    s, _ = on_message(RaftState(id=0, n=5), 1, RequestVote(1, 0, 0))
    _, eff = on_message(s, 1, RequestVote(1, 0, 0))   # the network may duplicate or the reply was lost
    assert sends(eff) == [Send(1, VoteReply(1, True))]


def test_a_stale_vote_request_is_refused_with_the_own_term():
    s0 = RaftState(id=0, n=5, term=3)
    s, eff = on_message(s0, 1, RequestVote(2, 0, 0))
    assert s == s0 and sends(eff) == [Send(1, VoteReply(3, False))]


@pytest.mark.parametrize("last_index, last_term, granted", [
    (5, 1, False),   # longer log, but its last entry is from an older term
    (1, 2, False),   # same last term, shorter log
    (2, 2, True),    # identical
    (1, 3, True),    # shorter log, but newer last term
])
def test_votes_only_for_candidates_whose_log_is_at_least_as_up_to_date(last_index, last_term, granted):
    s0 = RaftState(id=0, n=5, term=2, log=(Entry(1), Entry(2)))
    _, eff = on_message(s0, 1, RequestVote(3, last_index, last_term))
    assert sends(eff)[0].msg.granted is granted


def test_a_higher_term_turns_a_candidate_into_a_follower_and_clears_its_vote():
    candidate, _ = on_election_timeout(RaftState(id=0, n=5, config=NO_PREVOTE))
    s, _ = on_message(candidate, 3, VoteReply(term=4, granted=False))
    assert (s.role, s.term, s.voted_for, s.votes) == (Role.FOLLOWER, 4, None, frozenset())


def test_a_candidate_with_a_majority_becomes_leader_and_sends_heartbeats_at_once():
    s, _ = on_election_timeout(RaftState(id=0, n=5, config=NO_PREVOTE))
    s, eff = on_message(s, 1, VoteReply(1, True))
    assert s.role is Role.CANDIDATE and eff == ()
    s, eff = on_message(s, 2, VoteReply(1, True))
    assert (s.role, s.leader) == (Role.LEADER, 0)
    assert sent_to(eff) == [1, 2, 3, 4]
    assert all(isinstance(e.msg, AppendEntries) and e.msg.term == 1 for e in sends(eff))
    assert START_HEARTBEAT_TIMER in eff


def test_duplicate_vote_replies_count_once():
    s, _ = on_election_timeout(RaftState(id=0, n=5, config=NO_PREVOTE))
    s, _ = on_message(s, 1, VoteReply(1, True))
    s, _ = on_message(s, 1, VoteReply(1, True))
    assert s.role is Role.CANDIDATE


def test_vote_replies_from_an_older_term_are_ignored():
    s, _ = on_election_timeout(RaftState(id=0, n=3, term=4, config=NO_PREVOTE))
    assert on_message(s, 1, VoteReply(4, True)) == (s, ())


# ---------------------------------------------------------------- pure core: heartbeats

def test_a_follower_accepts_a_heartbeat_from_the_current_leader():
    s, eff = on_message(RaftState(id=0, n=5, term=2), 3, AppendEntries(2, 0, 0, 0))
    assert (s.role, s.leader) == (Role.FOLLOWER, 3)
    assert RESET_ELECTION_TIMER in eff and sends(eff) == [Send(3, AppendReply(2, True, 0, 0))]


def test_a_stale_heartbeat_is_rejected_and_does_not_reset_the_timer():
    s0 = RaftState(id=0, n=5, term=3)
    s, eff = on_message(s0, 3, AppendEntries(2, 0, 0, 0))
    assert s == s0 and RESET_ELECTION_TIMER not in eff and sends(eff) == [Send(3, AppendReply(3, False, 0, 0))]


def test_a_candidate_steps_down_on_a_heartbeat_of_its_own_term():
    s, _ = on_election_timeout(RaftState(id=0, n=5, config=NO_PREVOTE))
    s, _ = on_message(s, 2, AppendEntries(1, 0, 0, 0))
    assert (s.role, s.leader, s.term) == (Role.FOLLOWER, 2, 1)


def test_a_leader_that_steps_down_rearms_its_election_timer():
    s, eff = on_message(leader_state(term=2), 1, AppendReply(term=5, success=False, match_index=0, next_hint=0))
    assert (s.role, s.term) == (Role.FOLLOWER, 5) and RESET_ELECTION_TIMER in eff


def test_only_leaders_send_heartbeats():
    follower = RaftState(id=0, n=3)
    assert on_heartbeat_timeout(follower) == (follower, ())
    leader = leader_state()
    s, eff = on_heartbeat_timeout(leader)
    assert s == leader and sent_to(eff) == [1, 2] and START_HEARTBEAT_TIMER in eff


# ---------------------------------------------------------------- pure core: leadership transfer, input checks

def test_the_leader_asks_the_preferred_drone_to_take_over():
    _, eff = on_heartbeat_timeout(leader_state(term=2), preferred=2)
    assert Send(2, TimeoutNow(2)) in eff


@pytest.mark.parametrize("preferred", [None, 0, 3, -1, True, "1"])
def test_no_transfer_to_itself_nobody_or_an_invalid_drone(preferred):
    _, eff = on_heartbeat_timeout(leader_state(node_id=0, n=3), preferred=preferred)
    assert not any(isinstance(e.msg, TimeoutNow) for e in sends(eff))


def test_timeout_now_from_the_current_leader_starts_an_election_at_once():
    follower = RaftState(id=1, n=3, term=2, leader=0)
    s, _ = on_message(follower, 0, TimeoutNow(2))
    assert (s.role, s.term) == (Role.CANDIDATE, 3)


@pytest.mark.parametrize("src, term", [(2, 2), (0, 1)])   # not from the leader / stale
def test_other_timeout_now_messages_are_ignored(src, term):
    follower = RaftState(id=1, n=3, term=2, leader=0)
    assert on_message(follower, src, TimeoutNow(term)) == (follower, ())


@pytest.mark.parametrize("src", [0, 3, -1, True])
def test_messages_from_invalid_senders_are_ignored(src):
    s0 = RaftState(id=0, n=3)
    assert on_message(s0, src, RequestVote(1, 0, 0)) == (s0, ())


@pytest.mark.parametrize("kwargs", [{"id": 3, "n": 3}, {"id": 0, "n": 0}, {"id": -1, "n": 3}])
def test_state_rejects_bad_ids(kwargs):
    with pytest.raises(ValueError):
        RaftState(**kwargs)


def test_a_restart_keeps_term_vote_and_log_and_forgets_the_rest():
    s = RaftState(id=0, n=3, role=Role.LEADER, term=4, voted_for=0, leader=0,
                  votes=frozenset({0, 1}), log=(Entry(1),))
    assert recovered(s) == RaftState(id=0, n=3, term=4, voted_for=0, log=(Entry(1),))


# ---------------------------------------------------------------- payloads

ALL_MESSAGES = [RequestVote(1, 2, 3), VoteReply(4, True), AppendEntries(5, 6, 7, 8),
                AppendReply(9, False, 1, 2), TimeoutNow(10)]


@pytest.mark.parametrize("msg", ALL_MESSAGES)
def test_payload_round_trip_through_the_network_encoding(msg):
    data = payload_encode(to_payload(msg))
    assert data is not None and len(data) <= MAX_PAYLOAD_BYTES
    assert from_payload(payload_decode(data)) == msg


@pytest.mark.parametrize("payload", [
    None, [], {}, {"term": 1}, {"type": 5, "term": 1}, {"type": "Nope", "term": 1},
    {"type": "TimeoutNow"}, {"type": "TimeoutNow", "term": 1, "extra": 2},
    {"type": "TimeoutNow", "term": -1}, {"type": "TimeoutNow", "term": True},
    {"type": "TimeoutNow", "term": 1.0}, {"type": "VoteReply", "term": 1, "granted": 1},
])
def test_malformed_payloads_are_rejected(payload):
    assert from_payload(payload) is None


# ---------------------------------------------------------------- on the simulated network

GOOD = Link(delay_ms=2.0, jitter_ms=1.0, rate_mbit=6.0, loss=0.0)
LOSSY = Link(delay_ms=2.0, jitter_ms=1.0, rate_mbit=6.0, loss=0.2)


def simulate(n, seed, link=GOOD, until_s=3.0, **kwargs):
    protocols = build_swarm(n, seed, **kwargs)
    SimNetwork(protocols, lambda src, dst, t: link, network_key=seed).run(until_s=until_s)
    return protocols, history(protocols)


def events(h, kind, after=-1.0):
    return [r for r in h if r.event == kind and r.t > after]


@pytest.mark.parametrize("n", [1, 3, 5, 17])
def test_one_leader_emerges_and_everyone_follows_it(n):
    protocols, _ = simulate(n, seed=1, until_s=2.0)
    leaders = [p.state for p in protocols if p.state.role is Role.LEADER]
    assert len(leaders) == 1
    assert all((p.state.leader, p.state.term) == (leaders[0].id, leaders[0].term) for p in protocols)


@pytest.mark.parametrize("seed", range(20))
def test_never_two_leaders_in_one_term_with_loss_and_crashes(seed):
    crashes = (Crash(1.0, "leader", down_s=0.5), Crash(2.5, "leader", down_s=0.5))
    _, h = simulate(5, seed, link=LOSSY, until_s=5.0, crashes=crashes)
    assert all(len(ids) == 1 for ids in leaders_by_term(h).values())


def test_a_new_leader_follows_when_the_leader_crashes():
    _, h = simulate(5, seed=3, until_s=3.0, crashes=(Crash(1.0, "leader"),))
    crash = events(h, "crash")
    assert len(crash) == 1
    old_leader = [r for r in events(h, "leader") if r.t < 1.0][-1]
    assert crash[0].drone == old_leader.drone      # only the leader crashed
    new_leader = events(h, "leader", after=1.0)[0]
    assert new_leader.drone != old_leader.drone and new_leader.term > old_leader.term
    assert new_leader.t - 1.0 < 1.0


def test_no_new_leader_without_a_majority():
    crashes = tuple(Crash(1.0, i) for i in (0, 1, 2))   # 3 of 5 drones down for good
    _, h = simulate(5, seed=4, until_s=4.0, crashes=crashes)
    assert events(h, "leader", after=1.0) == []


def test_a_restarted_drone_comes_back_with_its_term():
    _, h = simulate(5, seed=5, until_s=3.0, crashes=(Crash(1.0, 2, down_s=0.5),))
    crash, restart = events(h, "crash")[0], events(h, "restart")[0]
    assert (crash.drone, restart.drone) == (2, 2)
    assert restart.t == pytest.approx(1.5) and restart.term == crash.term


def test_same_seed_same_history_and_different_seed_different_history():
    _, a = simulate(5, 7, link=LOSSY)
    _, b = simulate(5, 7, link=LOSSY)
    _, c = simulate(5, 8, link=LOSSY)
    assert a == b and a != c


class PreferDrone:
    """A stand-in for the leader-selection part: always prefers one drone."""

    def __init__(self, drone):
        self.drone = drone
        self.timeouts = RandomTimeouts()

    def election_timeout_s(self, node_id, rng):
        return self.timeouts.election_timeout_s(node_id, rng)

    def preferred_leader(self, leader_id, term, now):
        return self.drone


def test_the_preferred_drone_takes_over_and_keeps_the_lead():
    protocols, h = simulate(5, seed=2, until_s=3.0, selection=PreferDrone(3))
    assert protocols[3].state.role is Role.LEADER
    assert all(p.state.leader == 3 for p in protocols)
    assert len(events(h, "leader")) <= 2      # at most the first random leader, then drone 3


class Chaos:
    """A badly behaved leader selection: tiny timeouts and a random preference on every heartbeat."""

    def __init__(self, n, seed):
        self.n = n
        self.rng = np.random.default_rng(seed)

    def election_timeout_s(self, node_id, rng):
        return float(rng.uniform(0.001, 0.010))

    def preferred_leader(self, leader_id, term, now):
        return int(self.rng.integers(self.n))


@pytest.mark.parametrize("seed", range(10))
def test_no_leader_selection_can_break_election_safety(seed):
    _, h = simulate(5, seed, link=LOSSY, until_s=2.0, selection=Chaos(5, seed))
    assert all(len(ids) == 1 for ids in leaders_by_term(h).values())


@pytest.mark.parametrize("bad", [float("nan"), -0.1, float("inf")])
def test_an_invalid_election_timeout_from_the_selection_is_an_error(bad):
    class Bad(PreferDrone):
        def election_timeout_s(self, node_id, rng):
            return bad
    with pytest.raises(ValueError):
        simulate(3, seed=1, until_s=1.0, selection=Bad(0))


@pytest.mark.parametrize("args", [(0.3, 0.1), (0.0, 0.1), (-0.1, 0.1), (0.1, float("inf"))])
def test_random_timeouts_reject_bad_ranges(args):
    with pytest.raises(ValueError):
        RandomTimeouts(*args)


@pytest.mark.parametrize("crash", [
    lambda: Crash(-1.0, "leader"), lambda: Crash(1.0, "boss"), lambda: Crash(1.0, 0, down_s=-1.0),
    lambda: Crash(float("nan"), 0),
])
def test_crash_rejects_bad_settings(crash):
    with pytest.raises(ValueError):
        crash()


def test_build_swarm_rejects_a_crash_of_a_drone_that_does_not_exist():
    with pytest.raises(ValueError):
        build_swarm(3, seed=1, crashes=(Crash(1.0, 3),))


# ---------------------------------------------------------------- raftcheck.py

COLUMNS = ["t", "drone", "event", "term"]


def run_raftcheck(tmp_path, name, seed, params):
    out = tmp_path / name
    subprocess.run([sys.executable, "raftcheck.py", "--params", json.dumps(params),
                    "--seed", str(seed), "--out", str(out)], cwd=SIM, check=True)
    return out


def test_raftcheck_writes_the_timeline_and_same_seed_gives_same_file(tmp_path):
    params = {"n": 5, "duration_s": 2.0, "crash_leader_at_s": [1.0]}
    a = run_raftcheck(tmp_path, "a.csv", 7, params)
    b = run_raftcheck(tmp_path, "b.csv", 7, params)
    df = pd.read_csv(a)
    assert list(df.columns) == COLUMNS
    assert set(df.event) <= {"follower", "pre_candidate", "candidate", "leader", "crash", "restart"}
    assert (df.event == "crash").sum() == 1
    assert (df[df.t > 1.0].event == "leader").any()
    assert a.read_bytes() == b.read_bytes()


def test_raftcheck_uses_the_link_model(tmp_path):
    out = run_raftcheck(tmp_path, "far.csv", 1, {"n": 5, "duration_s": 2.0, "range_m": 1.0})
    df = pd.read_csv(out)
    assert not (df.event == "leader").any()   # no drone is within 1 m of another: nobody can win


@pytest.mark.parametrize("raw", [
    {"nope": 1}, {"n": 0}, {"n": 2.5}, {"duration_s": 0}, {"heartbeat_ms": 0},
    {"election_min_ms": 300.0, "election_max_ms": 150.0}, {"election_min_ms": 0},
    {"crash_leader_at_s": [-1.0]}, {"crash_leader_at_s": "1"}, {"crash_leader_at_s": [True]},
    {"crash_leader_at_s": -1.0}, {"prevote": "no"},
    {"down_s": -1.0}, {"loss_edge": 1.5}, [],
    {"heartbeat_ms": 150.0}, {"heartbeat_ms": 200.0},   # heartbeats must come before followers give up
])
def test_raftcheck_rejects_bad_parameters(raw):
    from raftcheck import parse_params
    with pytest.raises(ValueError):
        parse_params(raw)


def test_raftcheck_accepts_restarts_and_no_crashes():
    from raftcheck import parse_params
    assert parse_params({"down_s": 0.5, "crash_leader_at_s": [1, 2.5]})["down_s"] == 0.5
    assert parse_params({})["crash_leader_at_s"] == []
    assert parse_params({"crash_leader_at_s": 2})["crash_leader_at_s"] == 2   # one crash, as sweeps need it
