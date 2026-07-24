"""
Training visualization utilities — plots and Excel export.

Adapted from biomemory for TAlice persona roleplay training.
"""

from pathlib import Path
from typing import List, Dict, Optional

import numpy as np


def plot_training_curves(
    step_history: list,
    save_path: str = "training_curves.png",
):
    """Plot 4×2 panel training curves."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Viz] matplotlib not installed, skipping training curves plot.")
        return

    steps = [s.step for s in step_history]
    if not steps:
        print("[Viz] No training data to plot.")
        return

    fig, axes = plt.subplots(4, 2, figsize=(16, 14))
    fig.suptitle("TAlice Persona Roleplay — Training Curves", fontsize=14, fontweight="bold")

    # Row 1: Loss components
    ax = axes[0, 0]
    ax.plot(steps, [s.loss for s in step_history], label="Total Loss", color="tab:blue", linewidth=0.8)
    ax.plot(steps, [s.policy_loss for s in step_history], label="Policy Loss", color="tab:orange", alpha=0.7)
    ax.set_ylabel("Loss")
    ax.set_title("Loss Components")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(steps, [s.kl_penalty for s in step_history], label="KL Penalty", color="tab:red")
    ax.plot(steps, [s.entropy for s in step_history], label="Entropy", color="tab:green")
    ax.set_ylabel("Value")
    ax.set_title("KL Penalty & Entropy")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # Row 2: Grad norm & Learning rate
    ax = axes[1, 0]
    grad_norms = [s.grad_norm for s in step_history]
    finite_grads = [g for g in grad_norms if not np.isnan(g) and not np.isinf(g)]
    if finite_grads:
        ax.plot(steps, grad_norms, color="tab:purple", linewidth=0.8)
    ax.set_ylabel("Grad Norm")
    ax.set_title("Gradient Norm")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(steps, [s.learning_rate for s in step_history], color="tab:cyan")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.grid(True, alpha=0.3)

    # Row 3: Accuracy & Reward
    ax = axes[2, 0]
    ax.plot(steps, [s.accuracy for s in step_history], color="tab:olive", linewidth=0.8)
    ax.set_ylabel("Accuracy")
    ax.set_title("Training Accuracy")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    ax = axes[2, 1]
    ax.plot(steps, [s.mean_reward for s in step_history], color="tab:pink", linewidth=0.8)
    ax.fill_between(
        steps,
        [s.mean_reward - s.reward_std for s in step_history],
        [s.mean_reward + s.reward_std for s in step_history],
        alpha=0.2, color="tab:pink",
    )
    ax.set_ylabel("Reward")
    ax.set_title("Mean Reward ± Std")
    ax.grid(True, alpha=0.3)

    # Row 4: Parameter norms
    ax = axes[3, 0]
    ax.plot(steps, [s.parameter_norm for s in step_history], color="tab:brown", linewidth=0.8)
    ax.set_ylabel("L2 Norm")
    ax.set_title("Parameter Norm")
    ax.grid(True, alpha=0.3)

    ax = axes[3, 1]
    ax.plot(steps, [s.parameter_change_norm for s in step_history], color="tab:gray", linewidth=0.8)
    ax.set_ylabel("Δ Norm")
    ax.set_title("Parameter Change Norm")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Viz] Training curves saved to {save_path}")


def plot_parameter_changes(
    parameter_changes: List[Dict],
    save_path: str = "parameter_changes.png",
    top_n: int = 20,
):
    """Plot per-layer parameter change norms over training."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Viz] matplotlib not installed, skipping parameter change plot.")
        return

    if not parameter_changes:
        return

    steps = [pc["step"] for pc in parameter_changes]
    layer_names = [k for k in parameter_changes[0].keys() if k != "step"]

    if not layer_names:
        return

    # Aggregate total change per layer and select top-N
    total_changes = {}
    for name in layer_names:
        total_changes[name] = sum(pc.get(name, 0.0) for pc in parameter_changes)

    top_layers = sorted(total_changes.items(), key=lambda x: x[1], reverse=True)[:top_n]
    top_names = [n for n, _ in top_layers]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle("TAlice Persona — Parameter Changes", fontsize=14, fontweight="bold")

    # Heatmap
    data = []
    for name in top_names:
        data.append([pc.get(name, 0.0) for pc in parameter_changes])

    if data:
        im = ax1.imshow(data, aspect="auto", cmap="YlOrRd", interpolation="nearest")
        ax1.set_yticks(range(len(top_names)))
        ax1.set_yticklabels([n[-40:] for n in top_names], fontsize=6)
        ax1.set_xlabel("Log Step Index")
        ax1.set_title(f"Top {top_n} Layers — Change Norm Heatmap")
        plt.colorbar(im, ax=ax1, shrink=0.8)

    # Line plot
    for name in top_names[:10]:
        values = [pc.get(name, 0.0) for pc in parameter_changes]
        ax2.plot(steps, values, label=name[-30:], linewidth=0.8, alpha=0.8)

    ax2.set_xlabel("Step")
    ax2.set_ylabel("Δ Norm")
    ax2.set_title("Top 10 Layers — Change over Training")
    ax2.legend(fontsize=5, loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Viz] Parameter change plot saved to {save_path}")


def plot_final_metrics(
    eval_history: list,
    save_path: str = "final_metrics.png",
):
    """Bar chart of final evaluation metrics."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Viz] matplotlib not installed, skipping final metrics plot.")
        return

    if not eval_history:
        return

    last = eval_history[-1]
    metrics = ["Accuracy", "F1 Score", "Recall", "Precision"]
    values = [last.accuracy, last.f1_score, last.recall, last.precision]
    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(metrics, values, color=colors, edgecolor="white", linewidth=1.2)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title(f"TAlice Persona — Final Evaluation Metrics (Step {last.step})",
                 fontsize=13, fontweight="bold")

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=11)

    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Viz] Final metrics plot saved to {save_path}")


def export_training_data_to_excel(
    step_history: list,
    eval_history: list,
    param_changes: Optional[List[Dict]] = None,
    save_path: str = "training_data.xlsx",
):
    """Export all training data to Excel for external analysis."""
    try:
        import pandas as pd
    except ImportError:
        print("[Viz] pandas/openpyxl not installed, skipping Excel export.")
        return

    with pd.ExcelWriter(save_path, engine="openpyxl") as writer:
        # Training curves
        if step_history:
            df_steps = pd.DataFrame([
                {
                    "step": s.step, "epoch": s.epoch,
                    "loss": s.loss, "policy_loss": s.policy_loss,
                    "kl_penalty": s.kl_penalty, "entropy": s.entropy,
                    "grad_norm": s.grad_norm, "learning_rate": s.learning_rate,
                    "accuracy": s.accuracy, "mean_reward": s.mean_reward,
                    "reward_std": s.reward_std, "parameter_norm": s.parameter_norm,
                    "parameter_change_norm": s.parameter_change_norm,
                    "tokens_per_second": s.tokens_per_second,
                    "elapsed_seconds": s.elapsed_seconds, "kl_coef": s.kl_coef,
                }
                for s in step_history
            ])
            df_steps.to_excel(writer, sheet_name="Training Curves", index=False)

        # Eval metrics
        if eval_history:
            df_eval = pd.DataFrame([
                {
                    "step": e.step, "epoch": e.epoch,
                    "accuracy": e.accuracy, "f1_score": e.f1_score,
                    "recall": e.recall, "precision": e.precision,
                    "loss": e.loss, "mean_reward": e.mean_reward,
                }
                for e in eval_history
            ])
            df_eval.to_excel(writer, sheet_name="Eval Metrics", index=False)

        # Parameter changes
        if param_changes:
            df_params = pd.DataFrame(param_changes)
            df_params.to_excel(writer, sheet_name="Parameter Changes", index=False)

    print(f"[Viz] Training data exported to {save_path}")
