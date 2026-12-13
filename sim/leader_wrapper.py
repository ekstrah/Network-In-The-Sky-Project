from dataclasses import dataclass, field
import numpy as np
from swarm_app import Decision, Report

@dataclass
class DroneView:
    """What the leader classes read from a drone, built from a Report (no random noise, no simulation)."""
    id: int
    z_gnss: np.ndarray
    x_ins: np.ndarray
    prev_position: np.ndarray
    range_measurements: dict
    steps_since_reset: int = 0

class LeaderVerifier:
    """Wrapper that aligns the LeaderNode classes with the Verification(Protocol).
       This way, the LeaderNodes can be as close to their original implementatio as possible.
    """
    
    def __init__(self, make_leader, f=1):
        self._make_leader = make_leader   # e.g. lambda drones: LeaderHybrid(drones)
        self._f = f

    def decide(self, step, reports, previous):
        drones = [
            DroneView(
                id=i,
                z_gnss=np.array(r.gnss),
                x_ins=np.array(r.ins),
                prev_position=np.array(previous[i]),
                range_measurements={j: d for j, d in enumerate(r.ranges) if d is not None},
            )
            for i, r in reports.items()
        ]
        positions, faulty = self._make_leader(drones).step_consensus(f=self._f)
        return Decision(
            positions={int(i): tuple(map(float, p)) for i, p in positions.items()},
            faulty=frozenset(int(i) for i in faulty),
        )
