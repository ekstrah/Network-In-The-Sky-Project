"""Raft messages and their payloads on the simulated network (network.py).

The sender is not part of a message: the network gives it to on_message as src.
"""

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Entry:
    """One log entry. command is a JSON object (treated as read-only) or None."""
    term: int
    command: dict | None = None


@dataclass(frozen=True)
class RequestVote:
    term: int
    last_log_index: int
    last_log_term: int


@dataclass(frozen=True)
class VoteReply:
    term: int
    granted: bool


@dataclass(frozen=True)
class PreVote:
    """'Would you vote for me in term `term`?' Changes nothing at the receiver (Ongaro's thesis, PreVote)."""
    term: int            # the term the sender would campaign in: its own term + 1
    last_log_index: int
    last_log_term: int


@dataclass(frozen=True)
class PreVoteReply:
    term: int            # the receiver's real term
    granted: bool
    proposed_term: int   # the term the question was about


@dataclass(frozen=True)
class AppendEntries:
    term: int
    prev_log_index: int
    prev_log_term: int
    leader_commit: int
    entries: tuple[Entry, ...] = ()


@dataclass(frozen=True)
class AppendReply:
    term: int
    success: bool
    match_index: int     # on success: the follower's log matches the leader's up to here
    next_hint: int       # on failure: the index the leader should try next


@dataclass(frozen=True)
class TimeoutNow:
    """From the leader to the drone that should take over: start an election now."""
    term: int


Message = RequestVote | VoteReply | PreVote | PreVoteReply | AppendEntries | AppendReply | TimeoutNow

MESSAGE_TYPES = {cls.__name__: cls for cls in
                 (RequestVote, VoteReply, PreVote, PreVoteReply, AppendEntries, AppendReply, TimeoutNow)}


def to_payload(msg):
    """The dict that network.py sends as JSON."""
    values = {f.name: getattr(msg, f.name) for f in fields(msg)}
    if "entries" in values:
        values = {**values, "entries": [{"term": e.term, "command": e.command} for e in msg.entries]}
    return {"type": type(msg).__name__, **values}


def _entries(value, term):
    """Entries from a payload list, or None. Terms never decrease and never exceed the sender's term."""
    if not isinstance(value, list):
        return None
    entries = []
    for item in value:
        ok = (isinstance(item, dict) and item.keys() == {"term", "command"} and _count(item["term"])
              and item["term"] <= term and (not entries or item["term"] >= entries[-1].term)
              and (item["command"] is None or isinstance(item["command"], dict)))
        if not ok:
            return None
        entries.append(Entry(item["term"], item["command"]))
    return tuple(entries)


def _count(v):
    return type(v) is int and v >= 0   # terms and log indices start at 0


def from_payload(payload):
    """The message in a received payload, or None. Never raises: payloads are untrusted input."""
    msg = None
    kind = payload.get("type") if isinstance(payload, dict) else None
    cls = MESSAGE_TYPES.get(kind) if isinstance(kind, str) else None
    if cls is not None:
        names = {f.name for f in fields(cls)}
        values = {k: v for k, v in payload.items() if k != "type"}
        if values.keys() == names and _count(values["term"]):
            msg = _build(cls, values)
    return msg


def _build(cls, values):
    kinds = {f.name: f.type for f in fields(cls)}
    plain = {k: v for k, v in values.items() if k != "entries"}
    if not all((type(v) is bool) if kinds[k] is bool else _count(v) for k, v in plain.items()):
        return None
    if "entries" not in values:
        return cls(**plain)
    entries = _entries(values["entries"], values["term"])
    return None if entries is None else cls(**plain, entries=entries)
