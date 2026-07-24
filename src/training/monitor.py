"""
Real-time training monitor — tracks and logs metrics per batch.

Features:
  - Console logging with tqdm progress bars
  - Records: loss, grad_norm, lr, accuracy, KL, parameter_norm
  - Optional WandB / TensorBoard integration
  - Exports full training log as JSON for post-hoc analysis

Adapted from biomemory for TAlice persona roleplay training.
"""

import json
import time
import math
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict

import torch
import numpy as np
from tqdm import tqdm


@dataclass
class StepMetrics:
    """Metrics recorded at each training step."""
    step: int
    epoch: int
    loss: float
    policy_loss: float
    kl_penalty: float
    entropy: float
    grad_norm: float
    learning_rate: float
    accuracy: float
    mean_reward: float
    reward_std: float
    parameter_norm: float
    parameter_change_norm: float
    tokens_per_second: float
    elapsed_seconds: float
    kl_coef: float = 0.0


@dataclass
class EvalMetrics:
    """Metrics recorded at evaluation."""
    step: int
    epoch: int
    accuracy: float
    f1_score: float
    recall: float
    precision: float
    loss: float
    mean_reward: float


class TrainingMonitor:
    """Real-time training metrics collector and logger."""

    def __init__(
        self,
        log_dir: str = "./outputs/logs",
        log_interval: int = 1,
        use_wandb: bool = False,
        wandb_project: str = "talice-persona-rl",
        wandb_run_name: Optional[str] = None,
        use_tensorboard: bool = True,
        tensorboard_dir: str = "./outputs/tensorboard",
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_interval = log_interval

        self.step_history: List[StepMetrics] = []
        self.eval_history: List[EvalMetrics] = []
        self.parameter_changes: List[Dict[str, float]] = []

        self.start_time = time.time()
        self.last_step_time = time.time()
        self.step_times: List[float] = []

        self.progress_bar: Optional[tqdm] = None
        self.total_steps = 0
        self.current_step = 0
        self.current_epoch = 0

        self.use_wandb = use_wandb
        self.use_tensorboard = use_tensorboard
        self.wandb_run = None
        self.tb_writer = None

        if use_wandb:
            try:
                import wandb
                self.wandb_run = wandb.init(
                    project=wandb_project,
                    name=wandb_run_name,
                    reinit=True,
                )
            except ImportError:
                print("[Monitor] wandb not installed, skipping WandB logging.")
                self.use_wandb = False

        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_writer = SummaryWriter(log_dir=tensorboard_dir)
            except ImportError:
                print("[Monitor] tensorboard not installed, skipping TB logging.")
                self.use_tensorboard = False

    def init_progress_bar(self, total_steps: int, epoch: int = 0):
        self.total_steps = total_steps
        self.current_epoch = epoch
        self.progress_bar = tqdm(
            total=total_steps,
            desc=f"Epoch {epoch}",
            dynamic_ncols=True,
            bar_format=(
                "{desc}: {percentage:3.0f}%|{bar}| "
                "{n_fmt}/{total_fmt} [{elapsed}<{remaining}, "
                "{rate_fmt}] {postfix}"
            ),
        )

    def update_progress_bar(self, metrics: StepMetrics):
        if self.progress_bar is None:
            return
        self.progress_bar.update(1)
        self.progress_bar.set_postfix(
            loss=f"{metrics.loss:.4f}",
            acc=f"{metrics.accuracy:.3f}",
            grad=f"{metrics.grad_norm:.3f}",
            lr=f"{metrics.learning_rate:.2e}",
            reward=f"{metrics.mean_reward:.3f}",
        )

    def log_step(
        self,
        step: int,
        epoch: int,
        loss: float,
        policy_loss: float,
        kl_penalty: float,
        entropy: float,
        grad_norm: float,
        learning_rate: float,
        accuracy: float,
        mean_reward: float,
        reward_std: float,
        parameter_norm: float,
        parameter_change_norm: float,
        batch_size: int,
        kl_coef: float = 0.0,
    ) -> StepMetrics:
        now = time.time()
        elapsed = now - self.start_time
        step_time = now - self.last_step_time

        tokens_per_second = batch_size / max(step_time, 0.001)
        self.step_times.append(step_time)
        self.last_step_time = now

        metrics = StepMetrics(
            step=step, epoch=epoch,
            loss=loss, policy_loss=policy_loss,
            kl_penalty=kl_penalty, entropy=entropy,
            grad_norm=grad_norm, learning_rate=learning_rate,
            accuracy=accuracy, mean_reward=mean_reward,
            reward_std=reward_std, parameter_norm=parameter_norm,
            parameter_change_norm=parameter_change_norm,
            tokens_per_second=tokens_per_second,
            elapsed_seconds=elapsed, kl_coef=kl_coef,
        )
        self.step_history.append(metrics)

        if step % self.log_interval == 0:
            self._console_log(metrics)

        if self.progress_bar is not None:
            self.update_progress_bar(metrics)

        if self.use_wandb and self.wandb_run and step % self.log_interval == 0:
            self._wandb_log(metrics)

        if self.use_tensorboard and self.tb_writer and step % self.log_interval == 0:
            self._tensorboard_log(metrics)

        return metrics

    def log_eval(
        self, step: int, epoch: int,
        accuracy: float, f1: float, recall: float, precision: float,
        loss: float, mean_reward: float,
    ) -> EvalMetrics:
        metrics = EvalMetrics(
            step=step, epoch=epoch,
            accuracy=accuracy, f1_score=f1,
            recall=recall, precision=precision,
            loss=loss, mean_reward=mean_reward,
        )
        self.eval_history.append(metrics)

        print(
            f"\n{'='*60}\n"
            f"  Evaluation @ Step {step} (Epoch {epoch})\n"
            f"  Accuracy:  {accuracy:.4f}\n"
            f"  F1 Score:  {f1:.4f}\n"
            f"  Recall:    {recall:.4f}\n"
            f"  Precision: {precision:.4f}\n"
            f"  Loss:      {loss:.4f}\n"
            f"  Reward:    {mean_reward:.4f}\n"
            f"{'='*60}"
        )

        if self.use_wandb and self.wandb_run:
            self.wandb_run.log({
                "eval/accuracy": accuracy, "eval/f1": f1,
                "eval/recall": recall, "eval/precision": precision,
                "eval/loss": loss, "eval/reward": mean_reward,
            }, step=step)

        if self.use_tensorboard and self.tb_writer:
            for tag, val in [
                ("eval/accuracy", accuracy), ("eval/f1", f1),
                ("eval/recall", recall), ("eval/precision", precision),
                ("eval/loss", loss), ("eval/reward", mean_reward),
            ]:
                self.tb_writer.add_scalar(tag, val, step)
            self.tb_writer.flush()

        return metrics

    def log_parameter_changes(self, step: int, param_deltas: Dict[str, torch.Tensor]):
        change_record = {"step": step}
        for name, delta in param_deltas.items():
            change_record[name] = delta.norm().item()
        self.parameter_changes.append(change_record)

    def close_epoch(self):
        if self.progress_bar is not None:
            self.progress_bar.close()
            self.progress_bar = None

    def _console_log(self, metrics: StepMetrics):
        tqdm.write(
            f"[Step {metrics.step:6d} | Epoch {metrics.epoch:2d}] "
            f"loss={metrics.loss:.4f} "
            f"p_loss={metrics.policy_loss:.4f} "
            f"kl={metrics.kl_penalty:.4f} "
            f"ent={metrics.entropy:.4f} "
            f"| grad_norm={metrics.grad_norm:.4f} "
            f"lr={metrics.learning_rate:.2e} "
            f"acc={metrics.accuracy:.3f} "
            f"| reward={metrics.mean_reward:.3f}±{metrics.reward_std:.3f} "
            f"| param_norm={metrics.parameter_norm:.2f} "
            f"Δparam={metrics.parameter_change_norm:.4f} "
            f"| {metrics.tokens_per_second:.0f} tok/s"
        )

    def _wandb_log(self, metrics: StepMetrics):
        self.wandb_run.log({
            "train/loss": metrics.loss,
            "train/policy_loss": metrics.policy_loss,
            "train/kl_penalty": metrics.kl_penalty,
            "train/entropy": metrics.entropy,
            "train/grad_norm": metrics.grad_norm,
            "train/learning_rate": metrics.learning_rate,
            "train/accuracy": metrics.accuracy,
            "train/reward": metrics.mean_reward,
            "train/reward_std": metrics.reward_std,
            "train/parameter_norm": metrics.parameter_norm,
            "train/parameter_change_norm": metrics.parameter_change_norm,
            "train/tokens_per_sec": metrics.tokens_per_second,
            "train/kl_coef": metrics.kl_coef,
        }, step=metrics.step)

    def _tensorboard_log(self, metrics: StepMetrics):
        for tag, val in [
            ("train/loss", metrics.loss),
            ("train/policy_loss", metrics.policy_loss),
            ("train/kl_penalty", metrics.kl_penalty),
            ("train/entropy", metrics.entropy),
            ("train/grad_norm", metrics.grad_norm),
            ("train/learning_rate", metrics.learning_rate),
            ("train/accuracy", metrics.accuracy),
            ("train/reward", metrics.mean_reward),
            ("train/reward_std", metrics.reward_std),
            ("train/parameter_norm", metrics.parameter_norm),
            ("train/parameter_change_norm", metrics.parameter_change_norm),
            ("train/tokens_per_sec", metrics.tokens_per_second),
            ("train/kl_coef", metrics.kl_coef),
        ]:
            self.tb_writer.add_scalar(tag, val, metrics.step)
        self.tb_writer.flush()

    def save_logs(self, filepath: Optional[str] = None):
        if filepath is None:
            filepath = str(self.log_dir / "training_log.json")

        log_data = {
            "step_history": [
                {k: getattr(m, k) for k in m.__dataclass_fields__.keys()}
                for m in self.step_history
            ],
            "eval_history": [
                {k: getattr(m, k) for k in m.__dataclass_fields__.keys()}
                for m in self.eval_history
            ],
            "parameter_changes": self.parameter_changes,
        }

        with open(filepath, "w") as f:
            json.dump(log_data, f, indent=2, default=str)
        print(f"[Monitor] Training log saved to {filepath}")

    def cleanup(self):
        if self.progress_bar is not None:
            self.progress_bar.close()
        if self.use_wandb and self.wandb_run:
            self.wandb_run.finish()
        if self.use_tensorboard and self.tb_writer:
            self.tb_writer.close()


# ── Helper functions ─────────────────────────────────────────────────

def compute_grad_norm(model: torch.nn.Module) -> float:
    """Compute total gradient L2 norm across all parameters."""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2).item()
            total_norm += param_norm ** 2
    return math.sqrt(total_norm)


def compute_parameter_norm(model: torch.nn.Module, trainable_only: bool = True) -> float:
    """Compute L2 norm of model parameters."""
    total_norm = 0.0
    for p in model.parameters():
        if not trainable_only or p.requires_grad:
            total_norm += p.data.norm(2).item() ** 2
    return math.sqrt(total_norm)


def compute_parameter_change(
    before_params: Dict[str, torch.Tensor],
    after_params: Dict[str, torch.Tensor],
) -> float:
    """Compute total L2 norm of parameter changes."""
    total_change = 0.0
    for name in before_params:
        if name in after_params:
            delta = after_params[name] - before_params[name]
            total_change += delta.norm(2).item() ** 2
    return math.sqrt(total_change)


def compute_per_layer_changes(
    before_params: Dict[str, torch.Tensor],
    after_params: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Compute per-layer parameter change norms."""
    changes = {}
    for name in before_params:
        if name in after_params:
            changes[name] = (after_params[name] - before_params[name]).detach().cpu()
    return changes


def snapshot_params(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Take a snapshot of trainable parameters (detached, on CPU)."""
    return {
        name: p.data.detach().cpu().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
