"""
PCA scatter of individual examples across inner mini-steps (first outer step).

Fits one PCA on ALL mini-step latents pooled together, then scatter-plots
individual examples colored by mini-step index.

For z_L (18 steps): plots a subset of representative steps to reduce clutter.
For z_H (3 steps):  plots all three H-cycle updates in distinct colors.

Usage:
    python scripts/pca_inner_scatter.py --npz-path data/arc1concept-aug-1000/probe_test_inner_balanced_latents.npz --latent-type L
    python scripts/pca_inner_scatter.py --npz-path data/arc1concept-aug-1000/probe_test_inner_balanced_latents.npz --latent-type H
    python scripts/pca_inner_scatter.py --npz-path data/arc1concept-aug-1000/probe_test_inner_balanced_latents.npz --latent-type L --steps 0 5 11 17
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.decomposition import PCA

matplotlib.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
})


def main():
    parser = argparse.ArgumentParser(description="PCA scatter of inner mini-step latents.")
    parser.add_argument("--npz-path", type=str,
                        default="data/arc1concept-aug-1000/probe_test_inner_balanced_latents.npz",
                        help="Path to inner latents .npz file")
    parser.add_argument("--latent-type", type=str, default="L", choices=["L", "H"],
                        help="Which latent to use: L (18 steps) or H (3 steps)")
    parser.add_argument("--steps", type=int, nargs="*", default=None,
                        help="Specific step indices to plot (0-indexed). Default: every 2nd for L, all for H")
    parser.add_argument("--balanced", action="store_true",
                        help="Balance by subsampling the majority class")
    parser.add_argument("--max-points", type=int, default=2000,
                        help="Max points per step to plot (subsample if larger)")
    parser.add_argument("--shared-cycle-limits", action="store_true",
                        help="Use identical x/y limits across independent H-cycle panels")
    parser.add_argument("--cycle-margin", type=float, default=0.05,
                        help="Fractional x/y padding for independently autoscaled H-cycle panels")
    parser.add_argument("--three-panel-margin", type=float, default=0.05,
                        help="Fractional x/y padding for the combined three-panel H-cycle figure")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", type=str, default=None, help="Output filename")
    args = parser.parse_args()

    if args.out is None:
        args.out = f"pca_inner_scatter_{args.latent_type}.png"

    print(f"Loading {args.npz_path}...")
    data = np.load(args.npz_path, allow_pickle=True)

    latent_key = f"raw_latents_{args.latent_type}"
    if latent_key not in data:
        print(f"Error: {latent_key} not found. Available keys: {data.files}")
        return

    z = data[latent_key]  # (N, T, D)
    N, T, D = z.shape
    print(f"Loaded: {N} samples, {T} inner steps, {D} dims")

    # Solvability label
    if "raw_accuracies" not in data:
        print("Error: 'raw_accuracies' not found.")
        return
    raw_accs = data["raw_accuracies"]
    y = raw_accs.max(axis=1).astype(np.int64)
    print(f"Class distribution: Solvable={y.sum()}, Unsolvable={N - y.sum()}")

    # Optional balancing
    np.random.seed(args.seed)
    if args.balanced:
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        minority = min(len(pos_idx), len(neg_idx))
        pos_sampled = np.random.choice(pos_idx, size=minority, replace=False)
        neg_sampled = np.random.choice(neg_idx, size=minority, replace=False)
        keep = np.sort(np.concatenate([pos_sampled, neg_sampled]))
        z = z[keep]
        y = y[keep]
        N = len(y)
        print(f"Balanced to {N} samples ({minority} per class)")

    # Determine which steps to plot
    if args.steps is not None:
        plot_steps = [s for s in args.steps if 0 <= s < T]
    elif args.latent_type == "H":
        plot_steps = list(range(T))  # All 3 for H
    else:
        # Every 2nd step for L (18 steps -> 9 plotted)
        plot_steps = list(range(0, T, 2))

    print(f"Steps to plot: {plot_steps} ({len(plot_steps)} of {T})")

    # Fit PCA on ALL steps pooled together
    z_pooled = z.reshape(N * T, D).astype(np.float32)
    print("Fitting PCA on all pooled inner latents...")
    pca = PCA(n_components=2)
    z_2d = pca.fit_transform(z_pooled)  # (N*T, 2)

    var1, var2 = pca.explained_variance_ratio_
    print(f"Explained variance: PC1={var1:.2%}, PC2={var2:.2%}, Total={var1+var2:.2%}")

    z_2d = z_2d.reshape(N, T, 2)

    # Subsample if too many points per step
    if N > args.max_points:
        sample_idx = np.random.choice(N, size=args.max_points, replace=False)
        z_2d_plot = z_2d[sample_idx]
        y_plot = y[sample_idx]
        print(f"Subsampled to {args.max_points} examples for plotting")
    else:
        z_2d_plot = z_2d
        y_plot = y

    N_plot = len(y_plot)

    # --- Color setup ---
    if args.latent_type == "H":
        # Distinct colors for 3 H-cycle updates
        h_colors = ['#2563EB', '#DC2626', '#16A34A']
        h_labels = ['H-Cycle 1', 'H-Cycle 2', 'H-Cycle 3']
    else:
        # Colormap for L steps
        cmap = cm.get_cmap('tab20', len(plot_steps))

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    for ax_idx, (ax, class_label, class_name) in enumerate(
        zip(axes, [1, 0], ['Solvable', 'Unsolvable'])
    ):
        mask = y_plot == class_label

        if args.latent_type == "H":
            for si, step in enumerate(plot_steps):
                ax.scatter(
                    z_2d_plot[mask, step, 0], z_2d_plot[mask, step, 1],
                    c=h_colors[si], s=10, alpha=0.4, label=h_labels[si],
                    edgecolors='none'
                )
        else:
            for si, step in enumerate(plot_steps):
                color = cmap(si)
                ax.scatter(
                    z_2d_plot[mask, step, 0], z_2d_plot[mask, step, 1],
                    c=[color], s=10, alpha=0.35, label=f'Step {step}',
                    edgecolors='none'
                )

        ax.set_xlabel(f"PC1 ({var1:.1%} var)", fontsize=12)
        ax.set_ylabel(f"PC2 ({var2:.1%} var)", fontsize=12)
        ax.set_title(f"{class_name} Examples", fontsize=14, fontweight='bold')
        ax.legend(fontsize=8, loc='best', markerscale=3, ncol=2 if len(plot_steps) > 5 else 1)
        ax.grid(True, linestyle='--', alpha=0.3)

    fig.suptitle(
        f"Inner Mini-Step PCA (z_{args.latent_type}, First Outer Step)\n"
        f"PC1={var1:.1%}, PC2={var2:.1%} | {N_plot} examples shown",
        fontsize=15, fontweight='bold', y=1.02
    )
    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved scatter plot to {args.out}")

    # --- Also make a combined single-panel version with step-colored points ---
    fig2, ax2 = plt.subplots(figsize=(10, 8))

    if args.latent_type == "H":
        for si, step in enumerate(plot_steps):
            # Solvable
            solv_mask = y_plot == 1
            ax2.scatter(
                z_2d_plot[solv_mask, step, 0], z_2d_plot[solv_mask, step, 1],
                c=h_colors[si], s=10, alpha=0.3, marker='o',
                edgecolors='none', label=f'{h_labels[si]} (Solv)'
            )
            # Unsolvable
            unsolv_mask = y_plot == 0
            ax2.scatter(
                z_2d_plot[unsolv_mask, step, 0], z_2d_plot[unsolv_mask, step, 1],
                c=h_colors[si], s=10, alpha=0.3, marker='x',
                edgecolors='none', label=f'{h_labels[si]} (Unsolv)'
            )

    else:
        cmap_combined = cm.get_cmap('tab20', len(plot_steps))
        for si, step in enumerate(plot_steps):
            color = cmap_combined(si)
            solv_mask = y_plot == 1
            unsolv_mask = y_plot == 0

            ax2.scatter(
                z_2d_plot[solv_mask, step, 0], z_2d_plot[solv_mask, step, 1],
                c=[color], s=8, alpha=0.2, marker='o', edgecolors='none'
            )
            ax2.scatter(
                z_2d_plot[unsolv_mask, step, 0], z_2d_plot[unsolv_mask, step, 1],
                c=[color], s=8, alpha=0.2, marker='x', edgecolors='none'
            )



        # Add colorbar for step index
        sm = plt.cm.ScalarMappable(cmap='tab20',
                                    norm=plt.Normalize(vmin=plot_steps[0], vmax=plot_steps[-1]))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax2, shrink=0.8)
        cbar.set_label('Inner Step Index', fontsize=12)

    ax2.set_xlabel(f"PC1 ({var1:.1%} var)", fontsize=13)
    ax2.set_ylabel(f"PC2 ({var2:.1%} var)", fontsize=13)
    ax2.set_title(
        f"Inner Mini-Step PCA (z_{args.latent_type}) — ● Solvable, ✕ Unsolvable",
        fontsize=13, fontweight='bold'
    )
    if args.latent_type == "H":
        ax2.legend(fontsize=9, loc='best', ncol=2)
    ax2.grid(True, linestyle='--', alpha=0.3)

    combined_out = args.out.replace('.png', '_combined.png')
    plt.tight_layout()
    plt.savefig(combined_out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved combined plot to {combined_out}")

    # --- 3-Panel Plot for z_H ---
    if args.latent_type == "H":
        shared_xlim = shared_ylim = None
        if args.shared_cycle_limits:
            selected_2d = z_2d_plot[:, plot_steps, :].reshape(-1, 2)
            x_min, y_min = selected_2d.min(axis=0)
            x_max, y_max = selected_2d.max(axis=0)
            x_pad = max((x_max - x_min) * 0.05, 1e-6)
            y_pad = max((y_max - y_min) * 0.05, 1e-6)
            shared_xlim = (x_min - x_pad, x_max + x_pad)
            shared_ylim = (y_min - y_pad, y_max + y_pad)

        fig_3panel, axes = plt.subplots(
            1,
            len(plot_steps),
        figsize=(8.1, 2.7),
            constrained_layout=True,
        )
        if len(plot_steps) == 1:
            axes = [axes]
            
        for si, (step, ax_step) in enumerate(zip(plot_steps, axes)):
            solv_mask = y_plot == 1
            unsolv_mask = y_plot == 0
            
            # Solvable
            ax_step.scatter(
                z_2d_plot[solv_mask, step, 0], z_2d_plot[solv_mask, step, 1],
                c='#1f77b4', s=3, alpha=0.5, label='Solvable', edgecolors='none'
            )
            # Unsolvable
            ax_step.scatter(
                z_2d_plot[unsolv_mask, step, 0], z_2d_plot[unsolv_mask, step, 1],
                c='#ff7f0e', s=3, alpha=0.5, label='Unsolvable', edgecolors='none'
            )
            
            ax_step.set_title(h_labels[si], fontweight='bold')
            ax_step.set_xlabel(f"PC1 ({var1:.1%} var)")
            ax_step.set_ylabel(f"PC2 ({var2:.1%} var)")
            ax_step.legend(loc='best', fontsize=6.5, markerscale=2)
            ax_step.grid(True, linestyle='--', alpha=0.3)
            if shared_xlim is not None:
                ax_step.set_xlim(shared_xlim)
                ax_step.set_ylim(shared_ylim)
            else:
                ax_step.margins(x=args.three_panel_margin, y=args.three_panel_margin)
            
        panel_out = args.out.replace('.png', '_3panel.png')
        plt.savefig(panel_out, dpi=300, bbox_inches='tight')
        fig_3panel.savefig(panel_out.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()
        print(f"Saved 3-panel plot for all steps to {panel_out} and PDF")

        # Save each H-cycle independently while retaining one shared PCA basis
        # and identical limits, so positions remain comparable across PDFs.
        base_out = args.out.rsplit('.', 1)[0]
        for si, step in enumerate(plot_steps):
            fig_cycle, ax_cycle = plt.subplots(figsize=(3.3, 2.6), constrained_layout=True)
            solv_mask = y_plot == 1
            unsolv_mask = y_plot == 0

            ax_cycle.scatter(
                z_2d_plot[solv_mask, step, 0], z_2d_plot[solv_mask, step, 1],
                c='#1f77b4', s=4, alpha=0.5, label='Solvable', edgecolors='none'
            )
            ax_cycle.scatter(
                z_2d_plot[unsolv_mask, step, 0], z_2d_plot[unsolv_mask, step, 1],
                c='#ff7f0e', s=4, alpha=0.5, label='Unsolvable', edgecolors='none'
            )

            ax_cycle.set_title(
                f"Inner Mini-Step PCA (z_H) - {h_labels[si]}",
                fontweight='bold',
            )
            ax_cycle.set_xlabel(f"PC1 ({var1:.1%} var)")
            ax_cycle.set_ylabel(f"PC2 ({var2:.1%} var)")
            ax_cycle.legend(loc='best', markerscale=1.5)
            ax_cycle.grid(True, linestyle='--', alpha=0.3)
            if shared_xlim is not None:
                ax_cycle.set_xlim(shared_xlim)
                ax_cycle.set_ylim(shared_ylim)
            else:
                ax_cycle.margins(x=args.cycle_margin, y=args.cycle_margin)

            cycle_out = f"{base_out}_cycle{si + 1}.pdf"
            fig_cycle.savefig(cycle_out)
            fig_cycle.savefig(f"{base_out}_cycle{si + 1}.png", dpi=180)
            plt.close(fig_cycle)
            print(f"Saved independent {h_labels[si]} plot to {cycle_out}")

if __name__ == "__main__":
    main()
