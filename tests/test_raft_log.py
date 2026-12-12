"""Tests for Raft, step 2: log replication, commit, PreVote and CheckQuorum.

Run: .venv/bin/python -m pytest tests -q
"""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

SIM = Path(__file__).resolve().parents[1] / "sim"
sys.path.insert(0, str(SIM))

from network import Link, SimNetwork, payload_decode, payload_encode  # noqa: E402
from raft_core import (  # noqa: E402
    HEARD_FROM_LEADER, RESET_ELECTION_TIMER, START_QUORUM_TIMER, Apply, Entry, RaftConfig, RaftState, Role,
    Send, become_leader, on_election_timeout, on_heartbeat_timeout, on_message, on_quorum_timeout, propose,
    recovered,
)
from raft_messages import (  # noqa: E402
    AppendEntries, AppendReply, PreVote, PreVoteReply, RequestVote, TimeoutNow, from_payload, to_payload,
)
from raft_node import RandomTimeouts, build_swarm, history, leaders_by_term  # noqa: E402

C = {"a": 1}   # some command


def sends(effects, kind=None):
    return [e for e in effects if isinstance(e, Send) and (kind is None or isinstance(e.msg, kind))]


def applies(effects):
    return [(e.index, e.entry.command) for e in effects if isinstance(e, Apply)]


def leader(n=3, term=2, log=(), node_id=0):
    return become_leader(RaftState(id=node_id, n=n, term=term, voted_for=node_id, log=log))[0]


# ---------------------------------------------------------------- leader side

def test_a_new_leader_starts_with_everyone_at_its_log_end():
    s = leader(n=3, log=(Entry(1), Entry(2)))
    assert s.next_index == (3, 3, 3) and s.match_index == (2, 0, 0)


def test_propose_appends_and_sends_the_entry_to_everyone():
    s, eff = propose(leader(n=3, term=2), C)
    assert s.log == (Entry(2, C),) and s.match_index[0] == 1
    msgs = sends(eff, AppendEntries)
    assert sorted(e.dst for e in msgs) == [1, 2]
    assert all(e.msg == AppendEntries(2, 0, 0, 0, (Entry(2, C),)) for e in msgs)


def test_only_a_leader_can_propose():
    follower = RaftState(id=0, n=3)
    assert propose(follower, C) == (follower, ())


def test_a_single_drone_commits_and_applies_its_proposal_at_once():
    s, eff = propose(leader(n=1, term=1), C)
    assert s.commit_index == 1 and s.last_applied == 1 and applies(eff) == [(1, C)]


def test_commit_needs_a_majority_and_applies_in_order():
    s, _ = propose(leader(n=5, term=1), {"i": 1})
    s, _ = propose(s, {"i": 2})
    s, eff = on_message(s, 1, AppendReply(1, True, 2, 0))
    assert s.commit_index == 0 and applies(eff) == []          # leader + 1 follower: 2 of 5
    s, eff = on_message(s, 2, AppendReply(1, True, 2, 0))
    assert s.commit_index == 2 and applies(eff) == [(1, {"i": 1}), (2, {"i": 2})]


def test_an_entry_of_an_older_term_is_not_committed_by_counting_replicas():
    # Figure 8 of the Raft paper: replicated on a majority, but from term 2 while the leader is in term 3
    s = leader(n=3, term=3, log=(Entry(1), Entry(2)))
    s, eff = on_message(s, 1, AppendReply(3, True, 2, 0))
    assert s.commit_index == 0 and applies(eff) == []
    s, _ = propose(s, C)
    s, eff = on_message(s, 1, AppendReply(3, True, 3, 0))
    assert s.commit_index == 3 and [i for i, _ in applies(eff)] == [1, 2, 3]


def test_a_failed_append_moves_next_index_back_by_the_hint_and_retries():
    s = leader(n=3, term=3, log=(Entry(1), Entry(1), Entry(3)))   # next_index 4 for everyone
    s, eff = on_message(s, 1, AppendReply(3, False, 0, 2))
    assert s.next_index[1] == 2
    assert sends(eff) == [Send(1, AppendEntries(3, 1, 1, 0, (Entry(1),)))]


def test_a_successful_append_sends_the_next_entry_when_the_follower_is_behind():
    s = replace(leader(n=3, term=3, log=(Entry(1), Entry(1), Entry(3))), next_index=(4, 2, 4))
    s, eff = on_message(s, 1, AppendReply(3, True, 2, 0))
    assert (s.match_index[1], s.next_index[1]) == (2, 3)
    assert sends(eff) == [Send(1, AppendEntries(3, 2, 1, 0, (Entry(3),)))]


def test_match_index_never_goes_back_and_bogus_replies_are_ignored():
    s = replace(leader(n=3, term=3, log=(Entry(3), Entry(3))), match_index=(2, 2, 0), next_index=(3, 3, 3))
    s2, _ = on_message(s, 1, AppendReply(3, True, 1, 0))          # stale success
    assert s2.match_index[1] == 2
    s3, eff = on_message(s, 2, AppendReply(3, True, 9, 0))        # beyond the leader's log
    assert s3.match_index == s.match_index and eff == ()


def test_replies_from_another_term_are_ignored():
    s = leader(n=3, term=3, log=(Entry(3),))
    assert on_message(s, 1, AppendReply(2, True, 1, 0)) == (s, ())


def test_heartbeats_tell_followers_the_commit_index():
    s = replace(leader(n=3, term=2, log=(Entry(2, C),)), commit_index=1, last_applied=1,
                next_index=(2, 2, 2), match_index=(1, 1, 1))
    _, eff = on_heartbeat_timeout(s)
    assert all(e.msg == AppendEntries(2, 1, 2, 1, ()) for e in sends(eff, AppendEntries))


def test_no_handover_to_a_drone_whose_log_is_behind():
    s = leader(n=3, term=2, log=(Entry(2, C),))
    _, eff = on_heartbeat_timeout(s, preferred=1)
    assert sends(eff, TimeoutNow) == []
    s = replace(s, match_index=(1, 1, 0))
    _, eff = on_heartbeat_timeout(s, preferred=1)
    assert sends(eff, TimeoutNow) == [Send(1, TimeoutNow(2))]


# ---------------------------------------------------------------- follower side

def test_a_follower_appends_matching_entries_and_reports_how_far_it_matches():
    s, eff = on_message(RaftState(id=1, n=3, term=2), 0, AppendEntries(2, 0, 0, 0, (Entry(2, C),)))
    assert s.log == (Entry(2, C),) and HEARD_FROM_LEADER in eff
    assert sends(eff) == [Send(0, AppendReply(2, True, 1, 0))]


def test_a_follower_with_a_shorter_log_asks_for_its_next_index():
    s0 = RaftState(id=1, n=3, term=2, log=(Entry(1),))
    s, eff = on_message(s0, 0, AppendEntries(2, 3, 2, 0, (Entry(2),)))
    assert s.log == s0.log and sends(eff) == [Send(0, AppendReply(2, False, 0, 2))]


def test_a_conflicting_term_makes_the_leader_skip_that_whole_term():
    s0 = RaftState(id=1, n=3, term=3, log=(Entry(1), Entry(2), Entry(2), Entry(2)))
    _, eff = on_message(s0, 0, AppendEntries(3, 4, 3, 0, (Entry(3),)))
    assert sends(eff)[0].msg.next_hint == 2      # first index of term 2


def test_conflicting_entries_are_replaced():
    s0 = RaftState(id=1, n=3, term=3, log=(Entry(1), Entry(2, {"old": 1}), Entry(2)))
    s, _ = on_message(s0, 0, AppendEntries(3, 1, 1, 0, (Entry(3, C),)))
    assert s.log == (Entry(1), Entry(3, C))


def test_a_delayed_shorter_append_does_not_cut_off_newer_entries():
    s0 = RaftState(id=1, n=3, term=2, log=(Entry(2, {"i": 1}), Entry(2, {"i": 2})))
    s, eff = on_message(s0, 0, AppendEntries(2, 0, 0, 0, (Entry(2, {"i": 1}),)))
    assert s.log == s0.log and sends(eff) == [Send(0, AppendReply(2, True, 1, 0))]


def test_a_follower_commits_up_to_what_it_knows_matches_and_applies_in_order():
    s0 = RaftState(id=1, n=3, term=2, log=(Entry(2, {"i": 1}), Entry(2, {"i": 2}), Entry(1, {"stale": 1})))
    s, eff = on_message(s0, 0, AppendEntries(2, 1, 2, 5, ()))   # matches up to index 1 only
    assert s.commit_index == 1 and applies(eff) == [(1, {"i": 1})]
    s, eff = on_message(s, 0, AppendEntries(2, 0, 0, 0, ()))    # an old heartbeat never lowers the commit
    assert s.commit_index == 1 and applies(eff) == []


def test_a_restart_forgets_commit_and_applied_but_keeps_the_log():
    s = replace(RaftState(id=1, n=3, term=2, log=(Entry(2, C),)), commit_index=1, last_applied=1)
    r = recovered(s)
    assert (r.log, r.commit_index, r.last_applied) == (s.log, 0, 0)


# ---------------------------------------------------------------- PreVote

def test_with_prevote_a_timeout_asks_first_without_changing_the_term():
    s, eff = on_election_timeout(RaftState(id=0, n=5, term=3))
    assert (s.role, s.term, s.voted_for) == (Role.PRE_CANDIDATE, 3, None)
    assert all(e.msg == PreVote(4, 0, 0) for e in sends(eff)) and len(sends(eff)) == 4
    assert RESET_ELECTION_TIMER in eff


@pytest.mark.parametrize("in_lease, proposed, last_term, granted", [
    (False, 4, 0, True),
    (True, 4, 0, False),     # heard from a leader recently
    (False, 3, 0, False),    # not a newer term
    (False, 4, -1, False),   # candidate's log is behind (encoded below)
])
def test_prevote_is_granted_only_when_it_could_win_and_changes_nothing(in_lease, proposed, last_term, granted):
    s0 = RaftState(id=1, n=5, term=3, log=(Entry(1),) if last_term < 0 else ())
    s, eff = on_message(s0, 0, PreVote(proposed, 0, 0), in_lease=in_lease)
    assert s == s0
    assert sends(eff) == [Send(0, PreVoteReply(3, granted, proposed))]


def test_a_pre_candidate_with_a_majority_starts_the_real_election():
    s, _ = on_election_timeout(RaftState(id=0, n=5, term=3))
    s, eff = on_message(s, 1, PreVoteReply(3, True, 4))
    assert s.role is Role.PRE_CANDIDATE
    s, eff = on_message(s, 2, PreVoteReply(2, True, 4))
    assert (s.role, s.term, s.voted_for) == (Role.CANDIDATE, 4, 0)
    assert sends(eff, RequestVote) and all(e.msg.term == 4 for e in sends(eff, RequestVote))


def test_prevote_replies_about_another_term_or_refusals_do_not_count():
    s, _ = on_election_timeout(RaftState(id=0, n=3, term=3))
    for reply in (PreVoteReply(3, True, 5), PreVoteReply(3, False, 4)):
        assert on_message(s, 1, reply)[0].role is Role.PRE_CANDIDATE


def test_a_pre_candidate_goes_back_to_following_the_leader():
    s, _ = on_election_timeout(RaftState(id=0, n=3, term=3))
    s, _ = on_message(s, 1, AppendEntries(3, 0, 0, 0))
    assert (s.role, s.leader) == (Role.FOLLOWER, 1)


def test_timeout_now_skips_the_prevote():
    s, _ = on_message(RaftState(id=1, n=3, term=2, leader=0), 0, TimeoutNow(2))
    assert (s.role, s.term) == (Role.CANDIDATE, 3)


# ---------------------------------------------------------------- CheckQuorum

def test_a_leader_that_heard_from_a_majority_stays_and_starts_counting_again():
    s = replace(leader(n=5), heard_from=frozenset({1, 2}))
    s2, eff = on_quorum_timeout(s)
    assert s2.role is Role.LEADER and s2.heard_from == frozenset() and START_QUORUM_TIMER in eff


def test_a_leader_cut_off_from_the_majority_steps_down():
    s2, eff = on_quorum_timeout(replace(leader(n=5, term=4), heard_from=frozenset({1})))
    assert (s2.role, s2.term, s2.leader) == (Role.FOLLOWER, 4, None) and RESET_ELECTION_TIMER in eff


def test_any_reply_of_the_current_term_counts_as_hearing_from_a_drone():
    s, _ = on_message(leader(n=5, term=4), 3, AppendReply(4, False, 0, 1))
    assert s.heard_from == frozenset({3})


def test_without_check_quorum_the_leader_never_steps_down():
    s = leader(n=5)
    s = replace(s, config=RaftConfig(check_quorum=False))
    assert on_quorum_timeout(s) == (s, ())


# ---------------------------------------------------------------- payloads

@pytest.mark.parametrize("msg", [
    AppendEntries(3, 1, 2, 1, (Entry(2, {"k": 1, "pos": [[1.0, 2.0, 3.0], None]}), Entry(3, None))),
    AppendReply(3, True, 4, 0), PreVote(4, 1, 1), PreVoteReply(3, False, 4),
])
def test_new_messages_round_trip(msg):
    assert from_payload(payload_decode(payload_encode(to_payload(msg)))) == msg


@pytest.mark.parametrize("entries", [
    "x", [1], [{"term": 1}], [{"term": 1, "command": 5}], [{"term": 9, "command": None}],
    [{"term": 2, "command": None}, {"term": 1, "command": None}], [{"term": -1, "command": None}],
])
def test_malformed_entries_are_rejected(entries):
    payload = {"type": "AppendEntries", "term": 3, "prev_log_index": 0, "prev_log_term": 0,
               "leader_commit": 0, "entries": entries}
    assert from_payload(payload) is None


# ---------------------------------------------------------------- on the simulated network

GOOD = Link(delay_ms=2.0, jitter_ms=1.0, rate_mbit=6.0, loss=0.0)
LOSSY = Link(delay_ms=2.0, jitter_ms=1.0, rate_mbit=6.0, loss=0.25)


class Counter:
    """A minimal application: the leader proposes a numbered command every 0.1 s; every drone records what it applies."""

    def __init__(self):
        self.applied = []      # (index, command), across restarts
        self.next = 0

    def on_start(self, raft):
        raft.set_timer(0.1, "tick")

    def on_timer(self, raft, name):
        if raft.is_leader:
            raft.propose({"from": raft.id, "count": self.next})
            self.next += 1
        raft.set_timer(0.1, "tick")

    def on_message(self, raft, src, payload):
        pass

    def on_apply(self, raft, index, command):
        self.applied.append((index, command))

    def on_restart(self, raft):
        raft.set_timer(0.1, "tick")


def run_counter(n, seed, link, until_s, crashes=(), config=None, link_at=None):
    apps = [Counter() for _ in range(n)]
    protocols = build_swarm(n, seed, crashes=crashes, apps=apps, config=config)
    SimNetwork(protocols, link_at or (lambda s, d, t: link), network_key=seed).run(until_s=until_s)
    return protocols, apps


@pytest.mark.parametrize("seed", range(15))
def test_all_drones_apply_the_same_command_at_every_index_despite_loss_and_crashes(seed):
    from raft_node import Crash
    crashes = (Crash(1.0, "leader", down_s=0.4), Crash(2.0, (seed % 5), down_s=0.3), Crash(3.0, "leader", down_s=0.2))
    protocols, apps = run_counter(5, seed, LOSSY, 5.0, crashes)
    by_index = {}
    for app in apps:
        for index, command in app.applied:
            assert by_index.setdefault(index, command) == command     # State Machine Safety
    assert len(by_index) > 10                                          # and it made progress
    logs = [p.state.log for p in protocols]
    for a in logs:                                                     # Log Matching
        for b in logs:
            common = min(len(a), len(b))
            last_same = max([i for i in range(1, common + 1) if a[i - 1].term == b[i - 1].term], default=0)
            assert a[:last_same] == b[:last_same]


def test_apply_order_has_no_gaps_and_every_live_drone_catches_up():
    protocols, apps = run_counter(5, 1, GOOD, 3.0)
    for app in apps:
        assert [i for i, _ in app.applied] == list(range(1, len(app.applied) + 1))
    counts = {len(app.applied) for app in apps}
    assert max(counts) - min(counts) <= 1      # the last entry may still be on its way


def test_prevote_and_check_quorum_stop_needless_elections_on_lossy_links():
    def extra_elections(config):
        total = 0
        for seed in range(10):
            protocols = build_swarm(9, seed, config=config)
            SimNetwork(protocols, lambda s, d, t: LOSSY, network_key=seed).run(until_s=5.0)
            total += len([c for c in history(protocols) if c.event == "leader"]) - 1
        return total
    plain = extra_elections(RaftConfig(prevote=False, check_quorum=False))
    guarded = extra_elections(RaftConfig())
    assert plain > 10 and guarded <= plain / 5


def cut_off(protocols, pick, start, end=float("inf")):
    """A link model that removes every link of one drone between start and end; pick chooses it at start."""
    chosen = {}

    def link_at(src, dst, t):
        if start < t < end:
            chosen.setdefault("drone", pick(protocols))
            if chosen["drone"] in (src, dst):
                return None
        return GOOD
    return link_at, chosen


def the_leader(protocols):
    return next(p.state.id for p in protocols if p.state.role is Role.LEADER)


def a_follower(protocols):
    return next(p.state.id for p in protocols if p.state.role is not Role.LEADER)


def test_an_isolated_leader_steps_down_and_the_rest_elect_a_new_one():
    protocols = build_swarm(5, 3)
    link_at, chosen = cut_off(protocols, the_leader, start=1.0)
    SimNetwork(protocols, link_at, network_key=3).run(until_s=3.0)
    assert protocols[chosen["drone"]].state.role is not Role.LEADER          # CheckQuorum
    others = [p.state for p in protocols if p.state.id != chosen["drone"]]
    assert sum(s.role is Role.LEADER for s in others) == 1
    assert all(len(ids) == 1 for ids in leaders_by_term(history(protocols)).values())


def test_a_drone_cut_off_and_reconnected_does_not_disturb_the_leader():
    protocols = build_swarm(5, 4, selection=RandomTimeouts())
    link_at, chosen = cut_off(protocols, a_follower, start=1.0, end=2.5)
    SimNetwork(protocols, link_at, network_key=4).run(until_s=4.0)
    leaders = [c for c in history(protocols) if c.event == "leader"]
    assert len(leaders) == 1                          # PreVote: the cut-off drone never raised its term
    assert protocols[chosen["drone"]].state.term == leaders[0].term
