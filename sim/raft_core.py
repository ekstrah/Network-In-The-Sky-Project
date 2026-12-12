"""Raft as pure functions: no clock, no network, no randomness.

Every handler takes the drone's state and returns (new state, effects). The
effects say what to send, which timer to set and which log entries to apply;
raft_node.py carries them out on the simulated network. The rules follow
Figure 2 of the Raft paper (Ongaro and Ousterhout, 2014), plus PreVote,
CheckQuorum and leadership transfer from Ongaro's thesis.
"""

from dataclasses import dataclass, replace
from enum import Enum

from raft_messages import (
    AppendEntries, AppendReply, Entry, Message, PreVote, PreVoteReply, RequestVote, TimeoutNow, VoteReply,
)

__all__ = ["Entry"]   # re-exported for callers that build logs


class Role(Enum):
    FOLLOWER = "follower"
    PRE_CANDIDATE = "pre_candidate"
    CANDIDATE = "candidate"
    LEADER = "leader"


@dataclass(frozen=True)
class RaftConfig:
    prevote: bool = True        # ask before campaigning: a drone with bad links cannot force elections
    check_quorum: bool = True   # a leader that loses the majority steps down
    max_entries: int = 1        # entries per AppendEntries; one SwarmRaft step fills most of a packet


@dataclass(frozen=True)
class RaftState:
    id: int
    n: int                                # drones in the swarm, ids 0 .. n-1
    config: RaftConfig = RaftConfig()
    role: Role = Role.FOLLOWER
    term: int = 0                         # persistent: survives a crash
    voted_for: int | None = None          # persistent
    log: tuple[Entry, ...] = ()           # persistent; index i of the paper is log[i - 1]
    commit_index: int = 0
    last_applied: int = 0
    leader: int | None = None             # leader of the current term, if known
    votes: frozenset[int] = frozenset()   # (pre-)votes received as (pre-)candidate
    next_index: tuple[int, ...] = ()      # leader only, per drone: next entry to send
    match_index: tuple[int, ...] = ()     # leader only, per drone: highest entry known to be replicated
    heard_from: frozenset[int] = frozenset()   # leader only: drones that replied since the last quorum check

    def __post_init__(self):
        if not (_is_int(self.n) and self.n >= 1 and _is_int(self.id) and 0 <= self.id < self.n):
            raise ValueError("RaftState needs n >= 1 and 0 <= id < n")


# ---------------------------------------------------------------- effects

@dataclass(frozen=True)
class Send:
    dst: int
    msg: Message


@dataclass(frozen=True)
class Apply:
    """Entry `index` is committed: hand it to the application, in index order."""
    index: int
    entry: Entry


@dataclass(frozen=True)
class ResetElectionTimer:
    pass


@dataclass(frozen=True)
class StartHeartbeatTimer:
    pass


@dataclass(frozen=True)
class StartQuorumTimer:
    pass


@dataclass(frozen=True)
class HeardFromLeader:
    """A valid AppendEntries arrived: the drone is in the leader's lease and refuses PreVotes."""


RESET_ELECTION_TIMER = ResetElectionTimer()
START_HEARTBEAT_TIMER = StartHeartbeatTimer()
START_QUORUM_TIMER = StartQuorumTimer()
HEARD_FROM_LEADER = HeardFromLeader()


# ---------------------------------------------------------------- helpers

def _is_int(v):
    return type(v) is int


def majority(n):
    return n // 2 + 1


def last_log(state):
    """(index, term) of the last log entry; (0, 0) for an empty log."""
    return len(state.log), _term_at(state.log, len(state.log))


def _term_at(log, index):
    return log[index - 1].term if index > 0 else 0


def _peers(state):
    return [i for i in range(state.n) if i != state.id]


def _is_peer(state, i):
    return _is_int(i) and 0 <= i < state.n and i != state.id


def _set(values, i, value):
    return values[:i] + (value,) + values[i + 1:]


def _as_follower(state, **changes):
    return replace(state, role=Role.FOLLOWER, votes=frozenset(), next_index=(), match_index=(),
                   heard_from=frozenset(), **changes)


def recovered(state):
    """The state after a crash and restart: persistent fields kept, the rest reset."""
    return RaftState(id=state.id, n=state.n, config=state.config, term=state.term,
                     voted_for=state.voted_for, log=state.log)


def _apply_committed(state):
    effects = tuple(Apply(i, state.log[i - 1]) for i in range(state.last_applied + 1, state.commit_index + 1))
    return replace(state, last_applied=state.commit_index), effects


# ---------------------------------------------------------------- timers

def on_election_timeout(state):
    if state.role is Role.LEADER:
        return state, ()
    if state.config.prevote:
        return _start_prevote(state)
    return _start_election(state)


def on_heartbeat_timeout(state, preferred=None):
    """Leader only: heartbeat everyone; if leader selection prefers another drone, hand over to it."""
    if state.role is not Role.LEADER:
        return state, ()
    up_to_date = _is_peer(state, preferred) and state.match_index[preferred] == len(state.log)
    transfer = (Send(preferred, TimeoutNow(state.term)),) if up_to_date else ()
    return state, _replicate_all(state) + transfer + (START_HEARTBEAT_TIMER,)


def on_quorum_timeout(state):
    """CheckQuorum: a leader that has not heard from a majority since the last check steps down."""
    if state.role is not Role.LEADER or not state.config.check_quorum:
        return state, ()
    if len(state.heard_from | {state.id}) >= majority(state.n):
        return replace(state, heard_from=frozenset()), (START_QUORUM_TIMER,)
    return _as_follower(state, leader=None), (RESET_ELECTION_TIMER,)


def _start_prevote(state):
    index, term = last_log(state)
    pre = replace(state, role=Role.PRE_CANDIDATE, votes=frozenset({state.id}), leader=None)
    if len(pre.votes) >= majority(state.n):
        return _start_election(pre)
    ask = tuple(Send(p, PreVote(state.term + 1, index, term)) for p in _peers(state))
    return pre, (RESET_ELECTION_TIMER,) + ask


def _start_election(state):
    index, term = last_log(state)
    candidate = replace(state, role=Role.CANDIDATE, term=state.term + 1, voted_for=state.id,
                        votes=frozenset({state.id}), leader=None)
    if len(candidate.votes) >= majority(state.n):
        return become_leader(candidate)
    ask = tuple(Send(p, RequestVote(candidate.term, index, term)) for p in _peers(state))
    return candidate, (RESET_ELECTION_TIMER,) + ask


def become_leader(state):
    end = len(state.log)
    leader = replace(state, role=Role.LEADER, leader=state.id, votes=frozenset(), heard_from=frozenset(),
                     next_index=(end + 1,) * state.n,
                     match_index=tuple(end if i == state.id else 0 for i in range(state.n)))
    quorum = (START_QUORUM_TIMER,) if state.config.check_quorum else ()
    return leader, _replicate_all(leader) + (START_HEARTBEAT_TIMER,) + quorum


# ---------------------------------------------------------------- replication (leader)

def propose(state, command):
    """Leader only: append a command to the log and send it out. Returns (state, ()) on other drones."""
    if state.role is not Role.LEADER:
        return state, ()
    log = state.log + (Entry(state.term, command),)
    state = replace(state, log=log, match_index=_set(state.match_index, state.id, len(log)))
    state, applies = _advance_commit(state)
    return state, _replicate_all(state) + applies


def _append_entries_for(state, peer):
    prev = state.next_index[peer] - 1
    entries = state.log[prev:prev + state.config.max_entries]
    return AppendEntries(state.term, prev, _term_at(state.log, prev), state.commit_index, entries)


def _replicate_all(state):
    return tuple(Send(p, _append_entries_for(state, p)) for p in _peers(state))


def _advance_commit(state):
    """Commit the highest entry of the current term that a majority holds (never older terms directly)."""
    for index in range(len(state.log), state.commit_index, -1):
        if state.log[index - 1].term != state.term:
            break
        if sum(m >= index for m in state.match_index) >= majority(state.n):
            return _apply_committed(replace(state, commit_index=index))
    return state, ()


# ---------------------------------------------------------------- messages

def on_message(state, src, msg, in_lease=False):
    """Handle one message from drone src. in_lease: this drone heard from a leader very recently."""
    if not _is_peer(state, src):
        return state, ()
    if isinstance(msg, PreVote):
        return _on_prevote(state, src, msg, in_lease)   # its term is hypothetical: never adopt it
    state, effects = _adopt_newer_term(state, msg.term)
    state, more = _HANDLERS[type(msg)](state, src, msg)
    return state, effects + more


def _adopt_newer_term(state, term):
    """Rule for all servers: a newer term makes the drone a follower in that term."""
    if term <= state.term:
        return state, ()
    follower = _as_follower(state, term=term, voted_for=None, leader=None)
    # a former leader runs no election timer, so it needs a new one
    return follower, ((RESET_ELECTION_TIMER,) if state.role is Role.LEADER else ())


def _log_is_up_to_date(state, last_index, last_term):
    index, term = last_log(state)
    return (last_term, last_index) >= (term, index)


def _on_prevote(state, src, msg, in_lease):
    grant = msg.term > state.term and not in_lease and _log_is_up_to_date(state, msg.last_log_index, msg.last_log_term)
    return state, (Send(src, PreVoteReply(state.term, grant, msg.term)),)


def _on_prevote_reply(state, src, msg):
    if not (state.role is Role.PRE_CANDIDATE and msg.granted and msg.proposed_term == state.term + 1):
        return state, ()
    state = replace(state, votes=state.votes | {src})
    if len(state.votes) >= majority(state.n):
        return _start_election(state)
    return state, ()


def _on_request_vote(state, src, msg):
    grant = (msg.term == state.term and state.voted_for in (None, src)
             and _log_is_up_to_date(state, msg.last_log_index, msg.last_log_term))
    if grant:
        state = replace(state, voted_for=src)
    reply = (Send(src, VoteReply(state.term, grant)),)
    return state, ((RESET_ELECTION_TIMER,) + reply if grant else reply)


def _on_vote_reply(state, src, msg):
    if not (state.role is Role.CANDIDATE and msg.term == state.term and msg.granted):
        return state, ()
    state = replace(state, votes=state.votes | {src})
    if len(state.votes) >= majority(state.n):
        return become_leader(state)
    return state, ()


def _on_append_entries(state, src, msg):
    if msg.term < state.term:
        return state, (Send(src, AppendReply(state.term, False, 0, 0)),)
    if state.role is Role.LEADER:
        # a second leader in the same term would break Election Safety: never accept it
        return state, ()
    state = _as_follower(state, leader=src)
    seen = (RESET_ELECTION_TIMER, HEARD_FROM_LEADER)
    prev = msg.prev_log_index
    if prev > len(state.log) or _term_at(state.log, prev) != msg.prev_log_term:
        return state, seen + (Send(src, AppendReply(state.term, False, 0, _next_hint(state.log, prev))),)
    last_new = prev + len(msg.entries)
    state = replace(state, log=_merge(state.log, prev, msg.entries))
    state = replace(state, commit_index=max(state.commit_index, min(msg.leader_commit, last_new)))
    state, applies = _apply_committed(state)
    return state, seen + (Send(src, AppendReply(state.term, True, last_new, 0)),) + applies


def _next_hint(log, prev):
    """Where the leader should try next after a mismatch at prev: skip the whole conflicting term."""
    if prev > len(log):
        return len(log) + 1
    if prev == 0:
        return 1
    term = log[prev - 1].term
    index = prev
    while index > 1 and log[index - 2].term == term:
        index -= 1
    return index


def _merge(log, prev, entries):
    """Append entries after index prev; cut the log only where an entry conflicts (same index, other term)."""
    for offset, entry in enumerate(entries):
        index = prev + 1 + offset
        if index > len(log):
            return log + entries[offset:]
        if log[index - 1].term != entry.term:
            return log[:index - 1] + entries[offset:]
    return log


def _on_append_reply(state, src, msg):
    if state.role is not Role.LEADER or msg.term != state.term or msg.match_index > len(state.log):
        return state, ()
    state = replace(state, heard_from=state.heard_from | {src})
    if msg.success:
        return _on_append_success(state, src, msg.match_index)
    floor = state.match_index[src] + 1
    next_index = max(floor, min(msg.next_hint, state.next_index[src]))
    if next_index == state.next_index[src]:
        return state, ()                       # a stale refusal: nothing new to try
    state = replace(state, next_index=_set(state.next_index, src, next_index))
    return state, (Send(src, _append_entries_for(state, src)),)


def _on_append_success(state, src, match):
    match = max(state.match_index[src], match)
    state = replace(state, match_index=_set(state.match_index, src, match),
                    next_index=_set(state.next_index, src, max(state.next_index[src], match + 1)))
    state, applies = _advance_commit(state)
    behind = state.next_index[src] <= len(state.log)
    more = (Send(src, _append_entries_for(state, src)),) if behind else ()
    return state, more + applies


def _on_timeout_now(state, src, msg):
    if msg.term == state.term and state.role is Role.FOLLOWER and state.leader == src:
        return _start_election(state)          # a handover skips the PreVote
    return state, ()


_HANDLERS = {
    RequestVote: _on_request_vote,
    VoteReply: _on_vote_reply,
    PreVoteReply: _on_prevote_reply,
    AppendEntries: _on_append_entries,
    AppendReply: _on_append_reply,
    TimeoutNow: _on_timeout_now,
}
