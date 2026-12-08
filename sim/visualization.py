import numpy as np
import matplotlib.pyplot as plt


def plot_drone_positions(ax, drones, final_positions, faulty_nodes,
                         title="SwarmRaft Copy: Positions & GNSS Spoofing",
                         xlim=(0, 100), ylim=(0, 100)):
                         #xlim=(0, 22), ylim=(0, 22)):
                         

    ax.set_title(title)

    label_ctr_not_spoofed = 0
    label_ctr_spoofed = 0

    for d in drones:
        ax.scatter(
            *d.x_true, color='green', marker='x', s=100, zorder=1,
            label='True (X)' if d.id == 0 else "", linewidth=2
        )

        """
        This function creates a scatter point on a plot.
        The *operator unpacks the coordinates stored in d.x_true -> gets x,y
        s=100 sets the size of the marker. zorder is the order in which objects that are on top of 
        each other are ordered. Here it makes sure that x_true is behind INS and GNSS positions.
        The 'if d.id condition' ensures that there is one single legend for true!
        """

        """
        ax.scatter(
            *d.x_ins, color='red', marker='^', s=100, zorder=2,
            label='INS' if d.id == 0 else ""
        )"""
        
        """
        The marker specifies the shape of the marker being used for the point in the plot.
        """

        ax.scatter(
            *final_positions[d.id], color='gold', marker='*',
            s=150, zorder=3,
            label='Recovered (★)' if d.id == 0 else ""
        )


        if d in faulty_nodes:
            ax.scatter(
                *d.z_gnss,
                marker='^', s=100,
                color='red', zorder=2,
                label='Spoofed GNSS (▲)' if label_ctr_spoofed == 0 else "")
            label_ctr_spoofed += 1

            # draw arrow from true to spoofed:
            ax.arrow(*d.x_true, *((d.z_gnss - d.x_true)), 
                    color="gray", linestyle="--", alpha=0.7,
                    width=0.0, head_width=0.8, length_includes_head=True)

            mid = (d.x_true + d.z_gnss) / 2
            ax.text(*(mid), f"$e_{d.id}$", color="black", fontsize=12, fontweight="bold",
                    ha='center', va='center', bbox=dict(boxstyle="round,pad=0.3", facecolor="white", 
                                                    alpha=0.8, edgecolor="none"))

        else:
            ax.scatter(
                *d.z_gnss,
                marker='^', s=100,
                color='blue', zorder=2,
                label='GNSS (▲)' if label_ctr_not_spoofed == 0 else "")
            label_ctr_not_spoofed += 1
        


        ax.text(
            d.x_true[0] + 0.3,
            d.x_true[1] + 0.3,
            f"D{d.id}",
            fontsize=9,
            zorder=5
        )

        """
        Write the ID of the drone as well.
        """
    """
    for fid in faulty_nodes:
        fp = final_positions[fid]

        ax.text(
            fp[0], fp[1] - 1,
            "FAULT",
            color='crimson',
            fontsize=10,
            ha='center',
            zorder=5
        )
    """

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

def visualize_swarmraft(drones, final_positions, faulty_nodes,
                        mae_gnss, rmse_gnss,
                        mae_rec, rmse_rec):

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    plot_drone_positions(
        ax1, drones, final_positions, faulty_nodes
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