import numpy as np
import matplotlib.pyplot as plt

"""
WHAT THE FUNCTION NEEDS:
:param reported positions (the GNSS)
:param recovered/final positions
:param true positions of the drones
:param know which nodes where faulty ==> these were actually spoofing
"""



def _xy(p):
    """x-y projection of a 2D or 3D position (tuple, list or array)."""
    return np.asarray(p, dtype=float)[:2]

def plot_drone_positions(ax, reports, decision, true_positions, faulty_nodes,
                         title="SwarmRaft Copy: Positions & GNSS Spoofing",
                         xlim=(0, 100), ylim=(0, 100)):
    """
    Plot one step of a LeaderVerifier (leader_wrapper.py), projected onto x-y.

    :param reports: {drone id: swarm_app.Report}, the reports passed to LeaderVerifier.decide()
    :param decision: the swarm_app.Decision that LeaderVerifier.decide() returned:
                     decision.positions = final positions {id: (x, y, z)}, decision.faulty = flagged ids
    :param true_positions: optional true positions, indexable by drone id (e.g. the (n, 3) array from
                           SensorModel.true_positions(t)). The reports do not hold the truth, so without
                           it the true positions and the true -> spoofed arrows are left out.
    :param faulty_nodes: list of drone ids that were actually spoofed
    """
    ax.set_title(title)

    # One legend entry per kind of marker
    labelled = set()

    def label(name):
        if name in labelled:
            return ""
        labelled.add(name)
        return name

    f_error_idx = 1
    for i, r in sorted(reports.items()):
        gnss = _xy(r.gnss)
        true_pos = _xy(true_positions[i]) if true_positions is not None else None

        if true_pos is not None:
            ax.scatter(*true_pos, color='green', marker='x', s=100, zorder=1,
                       label=label('True (X)'), linewidth=2)

        # The position the swarm agrees on: recovered for flagged drones, GNSS for the others
        if i in decision.positions:
            ax.scatter(*_xy(decision.positions[i]), color='gold', marker='*',
                       s=150, zorder=3, label=label('Final (★)'))

        if i in faulty_nodes:
            ax.scatter(*gnss, marker='^', s=100, color='red', zorder=2,
                       label=label('Flagged GNSS (▲)'))

            if true_pos is not None:
                # draw arrow from true_pos to spoofed:
                ax.arrow(*true_pos, *(gnss - true_pos),
                         color="gray", linestyle="--", alpha=0.7,
                         width=0.0, head_width=0.8, length_includes_head=True)

                mid = (true_pos + gnss) / 2
                ax.text(*mid, f"$e_{{{f_error_idx}}}$", color="black", fontsize=12, fontweight="bold",
                        ha='center', va='center', bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                                                            alpha=0.8, edgecolor="none"))
                f_error_idx += 1
        else:
            ax.scatter(*gnss, marker='^', s=100, color='blue', zorder=2,
                       label=label('GNSS (▲)'))

        # Write the ID of the drone next to its true position (its GNSS one if the truth is unknown)
        anchor = true_pos if true_pos is not None else gnss
        ax.text(anchor[0] + 0.3, anchor[1] + 0.3, f"D{i}", fontsize=9, zorder=5)

    ax.set_xlabel("Projected X (m)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Projected Y (m)", fontsize=12, fontweight='bold')

    #ax.set_xlim(*xlim)
    #ax.set_ylim(*ylim)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_aspect('equal')
    ax.legend(fontsize=11, loc='best', framealpha=0.9)

def plot_error_comparison(ax, mae_gnss, rmse_gnss,
                          mae_rec, rmse_rec):

    ax.set_title("Error Comparison")

    metrics = ['MAE', 'RMSE']

    vals_gnss = [mae_gnss, rmse_gnss]
    vals_rec = [mae_rec, rmse_rec]

    x = np.arange(len(metrics))
    width = 0.35

    ax.bar(
        x - width/2, vals_gnss,
        width=width, label='GNSS'
    )

    ax.bar(
        x + width/2, vals_rec,
        width=width, label='Recovered'
    )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Error (m)")
    ax.grid(axis='y')
    ax.legend()

def print_metrics(mae_gnss, mae_rec, rmse_gnss, rmse_rec):
    print("\n=== SwarmRaft Attack Recovery Metrics ===")
    print(f"MAE (GNSS):       {mae_gnss:.3f} m")
    print(f"MAE (Recovered):  {mae_rec:.3f} m")
    print(f"RMSE (GNSS):      {rmse_gnss:.3f} m")
    print(f"RMSE (Recovered): {rmse_rec:.3f} m")

def visualize_swarmraft(reports, decision,
                        mae_gnss, rmse_gnss,
                        mae_rec, rmse_rec, true_positions=None):

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    plot_drone_positions(
        ax1, reports, decision, true_positions
    )

    plot_error_comparison(
        ax2, mae_gnss, rmse_gnss,
        mae_rec, rmse_rec
    )

    plt.tight_layout()
    plt.show()

    print_metrics(
        mae_gnss, mae_rec,
        rmse_gnss, rmse_rec
    )