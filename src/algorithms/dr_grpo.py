"""
Dr.GRPO — Dynamic Reward GRPO

Improvements over standard GRPO:
  1. Dynamic reward normalization — uses moving-average statistics per group
  2. Adaptive KL coefficient — adjusts based on reward variance
  3. Stronger entropy bonus to prevent mode collapse
  4. Per-group reward thresholding to skip low-signal batches

Reference: Extension of GRPO algorithm with dynamic reward shaping.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class DrGRPOLoss(nn.Module):
    """Dynamic Reward GRPO loss.

    Args:
        clip_epsilon: PPO clipping range.
        kl_coef_init: Initial KL penalty coefficient.
        kl_coef_min: Minimum KL coefficient.
        kl_coef_max: Maximum KL coefficient.
        entropy_coef: Entropy bonus coefficient (higher than GRPO).
        dr_alpha: Moving average factor for dynamic reward stats.
        reward_std_threshold: Min std before skipping advantage calc.
        dynamic_reward_norm: Enable dynamic reward normalization.
        adaptive_kl: Enable adaptive KL coefficient.
    """

    def __init__(
        self,
        clip_epsilon: float = 0.2,
        kl_coef_init: float = 0.02,
        kl_coef_min: float = 0.001,
        kl_coef_max: float = 0.1,
        entropy_coef: float = 0.02,
        dr_alpha: float = 0.8,
        reward_std_threshold: float = 0.1,
        dynamic_reward_norm: bool = True,
        adaptive_kl: bool = True,
    ):
        super().__init__()
        self.clip_epsilon = clip_epsilon
        self.kl_coef = kl_coef_init
        self.kl_coef_init = kl_coef_init
        self.kl_coef_min = kl_coef_min
        self.kl_coef_max = kl_coef_max
        self.entropy_coef = entropy_coef
        self.dr_alpha = dr_alpha
        self.reward_std_threshold = reward_std_threshold
        self.dynamic_reward_norm = dynamic_reward_norm
        self.adaptive_kl = adaptive_kl

        # Dynamic reward tracking
        self.register_buffer("running_reward_mean", torch.tensor(0.0))
        self.register_buffer("running_reward_std", torch.tensor(1.0))
        self.register_buffer("update_count", torch.tensor(0))

    def forward(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        rewards: torch.Tensor,
        group_ids: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute Dr.GRPO loss.

        Returns:
            loss: scalar total loss
            stats: dict with diagnostics
        """
        batch_size = log_probs.shape[0]

        # ── 1. Update running reward statistics ──
        batch_mean = rewards.mean().detach()
        batch_std = rewards.std().detach()
        if self.update_count == 0:
            self.running_reward_mean = batch_mean
            self.running_reward_std = batch_std.clamp(min=1e-8)
        else:
            self.running_reward_mean = (
                self.dr_alpha * self.running_reward_mean
                + (1 - self.dr_alpha) * batch_mean
            )
            self.running_reward_std = (
                self.dr_alpha * self.running_reward_std
                + (1 - self.dr_alpha) * batch_std.clamp(min=1e-8)
            )
        self.update_count += 1

        # ── 2. Compute group-relative advantages ──
        advantages = self._compute_dynamic_advantage(rewards, group_ids)
        if action_mask is not None:
            advantages = advantages * action_mask

        # ── 3. Adaptive KL coefficient ──
        if self.adaptive_kl:
            global_std = self.running_reward_std.item()
            self.kl_coef = self.kl_coef_init * (1.0 / (global_std + 1.0))
            self.kl_coef = max(self.kl_coef_min, min(self.kl_coef_max, self.kl_coef))

        # ── 4. Where reward std is too low, discount advantage ──
        advantage_mask = torch.ones_like(advantages)
        unique_groups = torch.unique(group_ids)
        for gid in unique_groups:
            mask = group_ids == gid
            g_std = rewards[mask].std()
            if g_std < self.reward_std_threshold:
                advantage_mask[mask] = 0.1
        advantages = advantages * advantage_mask

        # ── 5. Probability ratio (clamped for numerical stability) ──
        log_ratio = (log_probs - old_log_probs).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)

        # ── 6. Clipped surrogate loss ──
        surr1 = ratio * advantages
        surr2 = torch.clamp(
            ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
        ) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        # ── 7. KL penalty ──
        kl_raw = (old_log_probs - log_probs).mean()
        kl_loss = self.kl_coef * kl_raw

        # ── 8. Entropy bonus (higher coefficient in Dr.GRPO) ──
        entropy = -log_probs.mean()
        entropy_loss = -self.entropy_coef * entropy

        # ── 9. Total loss ──
        total_loss = policy_loss + kl_loss + entropy_loss

        stats = {
            "policy_loss": policy_loss.item(),
            "kl_penalty": kl_raw.item(),
            "kl_coef_current": self.kl_coef if isinstance(self.kl_coef, float) else self.kl_coef,
            "entropy": entropy.item(),
            "total_loss": total_loss.item(),
            "mean_ratio": ratio.mean().item(),
            "mean_advantage": advantages.mean().item(),
            "mean_reward": rewards.mean().item(),
            "reward_std": rewards.std().item(),
            "running_reward_mean": self.running_reward_mean.item(),
            "running_reward_std": self.running_reward_std.item(),
            "advantage_mask_mean": advantage_mask.mean().item(),
        }
        return total_loss, stats

    def _compute_dynamic_advantage(
        self, rewards: torch.Tensor, group_ids: torch.Tensor
    ) -> torch.Tensor:
        """Compute advantage with dynamic (EMA-based) normalization per group."""
        advantages = torch.zeros_like(rewards)

        unique_groups = torch.unique(group_ids)
        for gid in unique_groups:
            mask = group_ids == gid
            group_rewards = rewards[mask]

            if group_rewards.numel() < 2:
                advantages[mask] = 0.0
                continue

            group_mean = group_rewards.mean()
            group_std = group_rewards.std()

            if self.dynamic_reward_norm:
                norm_mean = (
                    self.dr_alpha * self.running_reward_mean
                    + (1 - self.dr_alpha) * group_mean
                )
                norm_std = (
                    self.dr_alpha * self.running_reward_std
                    + (1 - self.dr_alpha) * group_std.clamp(min=1e-8)
                )
                advantages[mask] = (group_rewards - norm_mean) / (norm_std + 1e-8)
            else:
                if group_std > 1e-8:
                    advantages[mask] = (group_rewards - group_mean) / (group_std + 1e-8)
                else:
                    advantages[mask] = group_rewards - group_mean

        return advantages
