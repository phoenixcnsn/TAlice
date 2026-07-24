"""
GRPO — Group Relative Policy Optimization

Based on the algorithm used in DeepSeek-R1:
  - Sample K completions per prompt (a "group")
  - Compute advantage as normalized reward within each group
  - PPO-style clipped surrogate objective with KL penalty

Reference: DeepSeek-R1 (Guo et al., 2025)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class GRPOLoss(nn.Module):
    """Group Relative Policy Optimization loss.

    Args:
        clip_epsilon: PPO clipping range (default 0.2).
        kl_coef: KL penalty coefficient (default 0.02).
        entropy_coef: Entropy bonus coefficient (default 0.01).
        normalize_advantage: Whether to normalize advantage per group.
    """

    def __init__(
        self,
        clip_epsilon: float = 0.2,
        kl_coef: float = 0.02,
        entropy_coef: float = 0.01,
        normalize_advantage: bool = True,
    ):
        super().__init__()
        self.clip_epsilon = clip_epsilon
        self.kl_coef = kl_coef
        self.entropy_coef = entropy_coef
        self.normalize_advantage = normalize_advantage

    def forward(
        self,
        log_probs: torch.Tensor,         # [batch] — current policy log-probs
        old_log_probs: torch.Tensor,     # [batch] — old (sampling) policy log-probs
        rewards: torch.Tensor,           # [batch] — scalar rewards
        group_ids: torch.Tensor,         # [batch] — group indices [0, 0, ..., 1, 1, ...]
        action_mask: Optional[torch.Tensor] = None,  # [batch] — mask for valid actions
    ) -> Tuple[torch.Tensor, dict]:
        """Compute GRPO loss and return component dict for logging.

        Returns:
            loss: scalar total loss
            stats: dict with {policy_loss, kl_penalty, entropy, total_loss, ...}
        """
        # ── 1. Compute group-relative advantage ──
        advantages = self._compute_group_advantage(rewards, group_ids)
        if action_mask is not None:
            advantages = advantages * action_mask

        # ── 2. Probability ratio (clamped for numerical stability) ──
        log_ratio = (log_probs - old_log_probs).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)  # π_new / π_old

        # ── 3. Clipped surrogate loss (PPO-style) ──
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        # ── 4. KL penalty ──
        kl_penalty = self._compute_kl(log_probs, old_log_probs)
        kl_loss = self.kl_coef * kl_penalty

        # ── 5. Entropy bonus (encourage exploration) ──
        entropy = -log_probs.mean()
        entropy_loss = -self.entropy_coef * entropy  # negative → maximize entropy

        # ── 6. Total loss ──
        total_loss = policy_loss + kl_loss + entropy_loss

        stats = {
            "policy_loss": policy_loss.item(),
            "kl_penalty": kl_penalty.item(),
            "entropy": entropy.item(),
            "total_loss": total_loss.item(),
            "mean_ratio": ratio.mean().item(),
            "mean_advantage": advantages.mean().item(),
            "mean_reward": rewards.mean().item(),
            "reward_std": rewards.std().item(),
        }
        return total_loss, stats

    def _compute_group_advantage(
        self, rewards: torch.Tensor, group_ids: torch.Tensor
    ) -> torch.Tensor:
        """Compute group-relative advantage: (R - mean_group) / std_group."""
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

            if self.normalize_advantage and group_std > 1e-8:
                advantages[mask] = (group_rewards - group_mean) / (group_std + 1e-8)
            else:
                advantages[mask] = group_rewards - group_mean

        return advantages

    def _compute_kl(
        self, log_probs: torch.Tensor, old_log_probs: torch.Tensor
    ) -> torch.Tensor:
        """Approximate KL divergence: E_q[log q - log p]."""
        return (old_log_probs - log_probs).mean()
