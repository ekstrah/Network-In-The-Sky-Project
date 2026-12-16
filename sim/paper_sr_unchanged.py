"""
This file recreates the paper's figures 1:1, but uses our LeaderVerifier class.
So this can be easily integrated into the notebook code.
"""


import numpy as np
from scipy.optimize import least_squares
import matplotlib.pyplot as plt

from leader_node import LeaderPaper
from leader_wrapper import DroneView, LeaderVerifier

from swarm_app import Decision, Report
from visualization import plot_drone_positions

DRONE_SPLIT = [(6, 2), (11, 5), (16, 7)] # (N, f)
SEED = 42
AREA_M = 100
SPOOF_OFFSET = None # (x, y, z) -> defined later because of np.random.seed() consistency

INTERNODE_DISTANCE_NOISE_STD = 0.5


def advance_rng_state(n_nodes, true_positions, internode_distance_std):
    # Noises in distance matrix do not matter -> but they advance the internal state
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i != j:
                true_distance = np.linalg.norm(true_positions[i] - true_positions[j])
                noisy_distance = true_distance + np.random.normal(0, internode_distance_std)

def setup_papers_scenario(n_drones, n_faulty, verifier_type, seed, area_m, spoof_offset, ax):
        """Performs a single run with the settings generation settings from the paper."""
        np.random.seed(seed)

        true_positions = np.random.uniform(0, area_m, size=(n_drones, 3))
        faulty_indices = np.random.choice(n_drones, n_faulty, replace=False)

        #print(true_positions)

        reported_positions = true_positions.copy()
        for idx, f_idx in enumerate(faulty_indices):
            # Generate a random 3D offset within a reasonable range, e.g., [-30, 30] meters
            spoof_offset = np.random.uniform(-30, 30, size=3)
            reported_positions[f_idx] += spoof_offset

        advance_rng_state(n_drones, true_positions, INTERNODE_DISTANCE_NOISE_STD)

        # [CREATE DRONE_VIEW FROM GENERATED DATA]
        # GNSS treated as the only source of position info.

        # Reports are what the drones send to the leader; LeaderVerifier.decide turns them into
        # DroneViews itself. LeaderPaper reads only GNSS and ranges, so INS and the previous
        # positions are placeholders (the reported position).
        reports = {
            i: Report(
                gnss=tuple(map(float, reported_positions[i])),
                ins=tuple(map(float, reported_positions[i])),
                ranges=tuple(
                    None if j == i else float(np.linalg.norm(true_positions[i] - true_positions[j]))
                    for j in range(n_drones)
                ),
            )
            for i in range(n_drones)
        }

        # [CONSENSUS]
        verifier = LeaderVerifier(verifier_type, f=n_faulty)
        decision = verifier.decide(0, reports, previous={i: None for i in range(n_drones)}) # previous not used by LeaderPaper
        final_positions, flagged = decision.positions, decision.faulty


        # [PLOT]
        plot_drone_positions(ax, reports, decision, true_positions, set(map(int, faulty_indices)),
                            title=f"{verifier.name}: N={n_drones}, f={n_faulty}, seed={seed}")

def reproduce_paper():
    """Reproduces Papers Results 1:1."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, (N, F) in zip(axes, DRONE_SPLIT):
        np.random.seed(SEED)

        true_positions = np.random.uniform(0, AREA_M, size=(N, 3))
        faulty_indices = np.random.choice(N, F, replace=False)

        print(true_positions)

        reported_positions = true_positions.copy()
        for idx, f_idx in enumerate(faulty_indices):
            # Generate a random 3D offset within a reasonable range, e.g., [-30, 30] meters
            SPOOF_OFFSET = np.random.uniform(-30, 30, size=3)
            reported_positions[f_idx] += SPOOF_OFFSET

        advance_rng_state(N, true_positions, INTERNODE_DISTANCE_NOISE_STD)

        # [CREATE DRONE_VIEW FROM GENERATED DATA]
        # GNSS treated as the only source of position info.

        # Reports are what the drones send to the leader; LeaderVerifier.decide turns them into
        # DroneViews itself. LeaderPaper reads only GNSS and ranges, so INS and the previous
        # positions are placeholders (the reported position).
        reports = {
            i: Report(
                gnss=tuple(map(float, reported_positions[i])),
                ins=tuple(map(float, reported_positions[i])),
                ranges=tuple(
                    None if j == i else float(np.linalg.norm(true_positions[i] - true_positions[j]))
                    for j in range(N)
                ),
            )
            for i in range(N)
        }

        # [CONSENSUS]
        verifier = LeaderVerifier(lambda drones: LeaderPaper(drones), f=F)
        decision = verifier.decide(0, reports, previous={i: None for i in range(N)}) # previous not used by LeaderPaper
        final_positions, flagged = decision.positions, decision.faulty


        # [PLOT]
        plot_drone_positions(ax, reports, decision, true_positions, set(map(int, faulty_indices)),
                            title=f"LeaderPaper: N={N}, f={F}, seed={SEED}")

    fig.tight_layout()
    plt.show()














