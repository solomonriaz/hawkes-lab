"""Dark-slate publication figures and live Ogata-thinning animation for hawkes-lab."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from .hawkes import (
    ExpHawkesModel,
    cascade_4d_params,
    exp_hawkes_intensity_grid,
    make_regime,
)

BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
FG = "#e6edf3"
MUTED = "#8b949e"

MODEL_COLORS = {
    "hom_poisson": "#8b949e",
    "diurnal_poisson": "#f0883e",
    "exp_hawkes": "#58a6ff",
    "multiscale_hawkes": "#a371f7",
    "neural_hawkes": "#3fb950",
}
MODEL_LABELS = {
    "hom_poisson": "Hom. Poisson",
    "diurnal_poisson": "Diurnal Poisson (FFT)",
    "exp_hawkes": "Exp Hawkes",
    "multiscale_hawkes": "Multi-Scale Hawkes",
    "neural_hawkes": "Neural Hawkes",
}
REGIME_TITLES = {
    "cascade_4d": "4-Node Cascade (Exact Exp Hawkes)",
    "power_law": "Power-Law / Omori Tail (1D)",
    "inhibitory_2d": "Mutually Inhibitory (Signed, 2D)",
    "diurnal_poisson": "Diurnal Poisson Trap (0 True Edges)",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=FG, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(True, color=GRID, alpha=0.45, linewidth=0.6)


def plot_intensity_and_graph(report: dict, out_path: Path, seed: int = 42) -> None:
    """Event raster + exact intensity trace + true vs recovered branching matrix + diurnal trap."""
    seq, meta = make_regime("cascade_4d", t_end=900.0, seed=seed)
    train = seq.slice_window(0.0, 630.0)
    model = ExpHawkesModel.fit(train, l1_branch=0.02, n_restarts=2, seed=seed)

    g_true = np.asarray(meta["branching"])
    g_hat = model.branching_matrix
    g_diurnal = np.asarray(report["regimes"]["diurnal_poisson"]["models"]["exp_hawkes"]["branching_hat"])
    rho_true = float(meta["spectral_radius"])
    rho_hat = model.spectral_radius
    rho_spur = float(report["regimes"]["diurnal_poisson"]["models"]["exp_hawkes"]["spectral_radius_hat"])

    fig = plt.figure(figsize=(13.5, 6.2), facecolor=BG)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.45, wspace=0.35)

    # Top row spans all 3 columns: live intensity & raster on [20, 60]
    ax_top = fig.add_subplot(gs[0, :])
    _style_ax(ax_top)
    win = seq.slice_window(20.0, 65.0)
    grid = np.linspace(0.0, 45.0, 900)
    mu, alpha, beta = cascade_4d_params()
    lam_true = exp_hawkes_intensity_grid(win, grid, mu, alpha, beta)
    node_colors = ["#58a6ff", "#3fb950", "#f0883e", "#d2a8ff"]
    for i in range(4):
        ax_top.plot(grid + 20.0, lam_true[:, i], color=node_colors[i], linewidth=1.35, label=f"Node {i} λ(t)")
        ev = win.times[win.types == i] + 20.0
        ax_top.vlines(ev, -0.18 - 0.16 * i, -0.05 - 0.16 * i, color=node_colors[i], linewidth=1.0, alpha=0.9)
    ax_top.axhline(0.0, color=GRID, linewidth=0.9)
    ax_top.set_xlim(20.0, 65.0)
    ax_top.set_ylim(-0.85, float(np.max(lam_true)) * 1.12)
    ax_top.set_xlabel("Time t")
    ax_top.set_ylabel("Intensity λ_i(t) & event raster")
    ax_top.set_title("4-Node Asymmetric Cascade: Exact Conditional Intensity & Self-Exciting Bursts", fontsize=11, pad=8)
    ax_top.legend(loc="upper right", ncol=4, frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=8.5)

    # Bottom-left: True branching matrix
    ax1 = fig.add_subplot(gs[1, 0])
    _style_ax(ax1)
    im1 = ax1.imshow(g_true, cmap="viridis", vmin=0.0, vmax=0.58)
    ax1.grid(False)
    for r in range(4):
        for c in range(4):
            val = g_true[r, c]
            ax1.text(c, r, f"{val:.2f}", ha="center", va="center", color="black" if val > 0.34 else FG, fontsize=8.5)
    ax1.set_xticks(range(4), [f"j={j}" for j in range(4)])
    ax1.set_yticks(range(4), [f"i={i}" for i in range(4)])
    ax1.set_xlabel("Source node j")
    ax1.set_ylabel("Target node i")
    ax1.set_title(f"True Branching G  (ρ={rho_true:.3f})", fontsize=10)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # Bottom-mid: Recovered branching matrix
    ax2 = fig.add_subplot(gs[1, 1])
    _style_ax(ax2)
    im2 = ax2.imshow(g_hat, cmap="viridis", vmin=0.0, vmax=0.58)
    ax2.grid(False)
    gr = report["regimes"]["cascade_4d"]["models"]["exp_hawkes"]["graph_recovery"]
    for r in range(4):
        for c in range(4):
            val = g_hat[r, c]
            ax2.text(c, r, f"{val:.2f}", ha="center", va="center", color="black" if val > 0.34 else FG, fontsize=8.5)
    ax2.set_xticks(range(4), [f"j={j}" for j in range(4)])
    ax2.set_yticks(range(4), [f"i={i}" for i in range(4)])
    ax2.set_xlabel("Source node j")
    ax2.set_title(f"Exp-Hawkes MLE  (ρ={rho_hat:.3f}, F1={gr['f1']:.2f})", fontsize=10)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    # Bottom-right: Spurious branching inferred on diurnal Poisson!
    ax3 = fig.add_subplot(gs[1, 2])
    _style_ax(ax3)
    im3 = ax3.imshow(g_diurnal, cmap="magma", vmin=0.0, vmax=0.58)
    ax3.grid(False)
    for r in range(2):
        for c in range(2):
            val = g_diurnal[r, c]
            ax3.text(c, r, f"{val:.2f}", ha="center", va="center", color="black" if val > 0.34 else FG, fontsize=9.5)
    ax3.set_xticks(range(2), ["j=0", "j=1"])
    ax3.set_yticks(range(2), ["i=0", "i=1"])
    ax3.set_xlabel("Source node j")
    ax3.set_title(f"Spurious G on Diurnal Poisson\n(true=0.00, inferred ρ={rho_spur:.3f})", fontsize=9.5)
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    fig.suptitle("hawkes-lab: Exact O(N) Branching Recovery vs. Seasonal Confounding Trap", color=FG, fontsize=12.5, y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_qq_and_regimes(report: dict, out_path: Path) -> None:
    """2x4 panel: top row held-out NLL/event, bottom row time-rescaling Exp(1) QQ plots."""
    regimes = ["cascade_4d", "power_law", "inhibitory_2d", "diurnal_poisson"]
    model_order = ["hom_poisson", "diurnal_poisson", "exp_hawkes", "multiscale_hawkes", "neural_hawkes"]

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6), facecolor=BG)
    plt.subplots_adjust(hspace=0.45, wspace=0.30, top=0.87)

    for col, r_name in enumerate(regimes):
        r_data = report["regimes"][r_name]
        # Top: NLL/event bar chart
        ax_b = axes[0, col]
        _style_ax(ax_b)
        vals = [r_data["models"][m]["test_nll_per_event"] for m in model_order]
        colors = [MODEL_COLORS[m] for m in model_order]
        x = np.arange(len(model_order))
        bars = ax_b.bar(x, vals, color=colors, width=0.68, edgecolor=BG, linewidth=0.6)
        ax_b.set_xticks(x, ["Pois", "Diur", "Exp", "Multi", "Neur"], fontsize=8)
        ax_b.set_title(f"{REGIME_TITLES[r_name]}\n(IEI CV = {r_data['inter_event_cv']:.2f})", fontsize=9.2, pad=6)
        if col == 0:
            ax_b.set_ylabel("Held-out NLL / event (↓ better)")
        ymin, ymax = min(vals), max(vals)
        pad = max(0.12 * (ymax - ymin), 0.12)
        ax_b.set_ylim(ymin - pad * 0.6, ymax + pad * 1.15)
        for bar, v in zip(bars, vals, strict=True):
            y_pos = v + 0.02 * pad if v >= 0 else v - 0.02 * pad
            va = "bottom" if v >= 0 else "top"
            ax_b.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{v:.2f}", ha="center", va=va, color=FG, fontsize=7.0)

        # Bottom: Time-rescaling Exp(1) QQ plot
        ax_q = axes[1, col]
        _style_ax(ax_q)
        theo = np.asarray(r_data["qq_theo"])
        ax_q.plot([0, 4.6], [0, 4.6], linestyle="--", color=FG, alpha=0.55, linewidth=1.0, label="Exp(1) ideal")
        for m in model_order:
            emp = np.asarray(r_data["models"][m]["qq_emp"])
            ks = r_data["models"][m]["ks_stat"]
            ax_q.plot(theo, emp, color=MODEL_COLORS[m], linewidth=1.5, alpha=0.92, label=f"{MODEL_LABELS[m].split()[0]} ({ks:.2f})")
        ax_q.set_xlim(0, 4.6)
        ax_q.set_ylim(0, 5.2)
        ax_q.set_xlabel("Exp(1) theoretical quantile")
        if col == 0:
            ax_q.set_ylabel("Rescaled τ empirical quantile")
        ax_q.set_title("Time-Rescaling QQ (KS stat)", fontsize=9.2, pad=5)
        ax_q.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=6.6)

    fig.suptitle(
        "hawkes-lab: Held-Out NLL & Time-Rescaling Goodness-of-Fit Across 4 Regimes",
        color=FG,
        fontsize=12.5,
        y=0.96,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def make_cascade_gif(out_path: Path, seed: int = 7) -> None:
    """Animate exact conditional intensity λ(t) evolving as events trigger a 4-node cascade."""
    mu, alpha, beta = cascade_4d_params()
    seq, _ = make_regime("cascade_4d", t_end=32.0, seed=seed)
    grid = np.linspace(0.0, 32.0, 640)
    lam = exp_hawkes_intensity_grid(seq, grid, mu, alpha, beta)
    colors = ["#58a6ff", "#3fb950", "#f0883e", "#d2a8ff"]

    fig, ax = plt.subplots(figsize=(8.6, 3.8), facecolor=BG)
    _style_ax(ax)
    ax.set_xlim(0, 32)
    ax.set_ylim(-0.75, float(np.max(lam)) * 1.12)
    ax.axhline(0.0, color=GRID, linewidth=0.8)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Intensity λ_i(t)")
    ax.set_title("Ogata Thinning: Live 4-Node Self-Exciting Hawkes Cascade", color=FG, fontsize=10.5)

    lines = [ax.plot([], [], color=colors[i], linewidth=1.5, label=f"Node {i}")[0] for i in range(4)]
    scatters = [ax.scatter([], [], color=colors[i], s=18, marker="|") for i in range(4)]
    ax.legend(loc="upper right", ncol=4, frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=8)
    cursor = ax.axvline(0.0, color=MUTED, linestyle="--", linewidth=0.9)

    n_frames = 64
    t_steps = np.linspace(1.0, 32.0, n_frames)

    def update(frame: int):
        t_cur = float(t_steps[frame])
        mask_g = grid <= t_cur
        for i in range(4):
            lines[i].set_data(grid[mask_g], lam[mask_g, i])
            ev = seq.times[(seq.types == i) & (seq.times <= t_cur)]
            if len(ev) > 0:
                y_ev = np.full_like(ev, -0.14 - 0.15 * i)
                scatters[i].set_offsets(np.column_stack([ev, y_ev]))
            else:
                scatters[i].set_offsets(np.empty((0, 2)))
        cursor.set_xdata([t_cur, t_cur])
        return [*lines, *scatters, cursor]

    anim = FuncAnimation(fig, update, frames=n_frames, blit=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_path), writer=PillowWriter(fps=12))
    plt.close(fig)


def generate_all_plots(report_json: Path, assets_dir: Path) -> None:
    report = json.loads(report_json.read_text())
    plot_intensity_and_graph(report, assets_dir / "intensity_and_graph.png")
    plot_qq_and_regimes(report, assets_dir / "qq_and_regimes.png")
    make_cascade_gif(assets_dir / "hawkes_demo.gif")
    print(f"[hawkes-lab] wrote figures to {assets_dir}")
