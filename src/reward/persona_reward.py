"""
Persona Roleplay Reward Functions for TAlice RL Training.

Composite reward combining:
  1. Style Similarity — how closely the response matches the character's speech style
  2. Character Consistency — staying in-character, avoiding AI-speak / OOC breaks
  3. Response Quality — appropriate length, coherence, naturalness

Designed for Chinese-language persona roleplay (anime/game character dialogue).
"""

import re
import math
from typing import List, Dict, Optional, Tuple

import torch


class PersonaRewardModel:
    """Composite reward model for persona roleplay training.

    Reward = w_s * style_similarity + w_c * character_consistency
           + w_q * response_quality - penalties

    Args:
        style_weight: Weight for style similarity reward (default 1.0).
        consistency_weight: Weight for character consistency (default 0.5).
        quality_weight: Weight for response quality (default 0.3).
        use_length_penalty: Apply length penalty for too-short/long responses.
        use_repetition_penalty: Penalize repetitive outputs.
    """

    # Patterns that indicate "breaking character" / AI-speak
    OOC_PATTERNS = [
        r"作为.*(?:AI|人工智能|语言模型|助手|大模型)",
        r"我是.*(?:AI|人工智能|语言模型|助手)",
        r"不好意思.*?(?:AI|模型|助手)",
        r"无法.*?(?:回答|理解|处理|提供)",
        r"请.*?(?:提供更多|补充|详细说明|告诉我)",
        r"根据.*?(?:设定|要求|指令|提示)",
        r"我会.*?(?:遵守|遵循|按照|尽量|努力)",
        r"希望.*?(?:满意|能帮|有用|喜欢)",
    ]

    # Chinese sentence-ending particles common in natural dialogue
    DIALOGUE_PARTICLES = ["啊", "呀", "呢", "吧", "嘛", "哦", "哈", "哎",
                          "啦", "哟", "噢", "喔", "诶", "哇", "哼", "嗯"]

    # Words suggesting natural emotional expression in Chinese
    EMOTION_MARKERS = [
        "开心", "难过", "生气", "害怕", "担心", "喜欢", "讨厌",
        "高兴", "失望", "惊讶", "感动", "紧张", "兴奋", "温柔",
        "寂寞", "想念", "心疼", "可爱", "有趣", "温暖", "美好",
    ]

    def __init__(
        self,
        style_weight: float = 1.0,
        consistency_weight: float = 0.5,
        quality_weight: float = 0.3,
        use_length_penalty: bool = True,
        use_repetition_penalty: bool = True,
    ):
        self.style_weight = style_weight
        self.consistency_weight = consistency_weight
        self.quality_weight = quality_weight
        self.use_length_penalty = use_length_penalty
        self.use_repetition_penalty = use_repetition_penalty

    def compute_reward(
        self,
        response: str,
        ground_truth: str,
        prompt: str = "",
    ) -> Tuple[float, Dict[str, float]]:
        """Compute composite reward for a single persona response.

        Args:
            response: Generated response from the model.
            ground_truth: Expected character line (reference).
            prompt: Original input prompt (contains persona block + context).

        Returns:
            total_reward: scalar composite reward.
            components: dict with individual reward components.
        """
        # 1. Style similarity to ground truth
        style = self._style_similarity_reward(response, ground_truth)

        # 2. Character consistency (no OOC / AI-speak)
        consistency = self._character_consistency_reward(response)

        # 3. Response quality
        quality = self._quality_reward(response, ground_truth)

        # 4. Penalties
        length_penalty = 0.0
        rep_penalty = 0.0

        if self.use_length_penalty:
            length_penalty = self._length_penalty(response, ground_truth)

        if self.use_repetition_penalty:
            rep_penalty = self._repetition_penalty(response)

        # Composite
        total = (
            self.style_weight * style
            + self.consistency_weight * consistency
            + self.quality_weight * quality
            - length_penalty
            - rep_penalty
        )

        components = {
            "style_similarity": style,
            "character_consistency": consistency,
            "response_quality": quality,
            "length_penalty": length_penalty,
            "repetition_penalty": rep_penalty,
            "total": total,
        }
        return total, components

    # ── Sub-rewards ─────────────────────────────────────────────────

    def _style_similarity_reward(self, response: str, ground_truth: str) -> float:
        """Compute style similarity between response and ground truth.

        Multi-signal approach for Chinese dialogue:
        - Character overlap (Jaccard similarity on characters)
        - Length ratio (how close in length to the reference)
        - Punctuation profile match (exclamation, question marks, ellipsis)
        - Dialogue particle presence
        """
        if not ground_truth or not response:
            return 0.0

        resp = response.strip()
        gt = ground_truth.strip()

        score = 0.0

        # --- Exact / near-exact match ---
        if resp == gt:
            return 1.0
        if gt in resp or resp in gt:
            score += 0.3

        # --- Character-level Jaccard similarity ---
        resp_chars = set(resp)
        gt_chars = set(gt)
        if gt_chars:
            jaccard = len(resp_chars & gt_chars) / len(resp_chars | gt_chars)
            score += 0.25 * jaccard

        # --- Length ratio reward (peak at ~1.0) ---
        if len(gt) > 0:
            ratio = min(len(resp), len(gt)) / max(len(resp), len(gt))
            # Gaussian-like: score peaks at ratio=1.0, falls off gradually
            length_score = math.exp(-((1.0 - ratio) ** 2) / 0.3)
            score += 0.2 * length_score

        # --- Punctuation profile match ---
        for punct in ["！", "？", "…", "～", "~", "。", "，"]:
            gt_has = punct in gt
            resp_has = punct in resp
            if gt_has == resp_has:
                score += 0.02
            elif gt_has and not resp_has:
                score -= 0.01
        score = max(0.0, min(0.8, score))

        # --- Dialogue particle bonus ---
        gt_particles = set(p for p in self.DIALOGUE_PARTICLES if p in gt)
        resp_particles = set(p for p in self.DIALOGUE_PARTICLES if p in resp)
        if gt_particles:
            particle_overlap = len(gt_particles & resp_particles) / len(gt_particles)
            score += 0.15 * particle_overlap

        return min(1.0, score)

    def _character_consistency_reward(self, response: str) -> float:
        """Check if response stays in character — penalize OOC / AI-speak patterns.

        Higher score = more in-character (fewer OOC signals detected).
        """
        score = 1.0

        for pattern in self.OOC_PATTERNS:
            if re.search(pattern, response):
                score -= 0.3  # Heavy penalty per OOC pattern

        # Penalize English AI-speak phrases
        ai_phrases = [
            "as an AI", "I'm an AI", "I cannot", "I am unable",
            "let me know", "I hope this helps", "feel free to",
        ]
        resp_lower = response.lower()
        for phrase in ai_phrases:
            if phrase in resp_lower:
                score -= 0.25

        return max(0.0, score)

    def _quality_reward(self, response: str, ground_truth: str) -> float:
        """Reward response quality: natural length, emotional expression,
        dialogue-appropriate structure.
        """
        score = 0.0

        resp = response.strip()

        # --- Length appropriateness (Chinese dialogue: typically 5-80 chars) ---
        if 5 <= len(resp) <= 80:
            score += 0.3
        elif 3 <= len(resp) <= 120:
            score += 0.15

        # --- Contains Chinese characters (not pure punctuation/whitespace) ---
        chinese_chars = len(re.findall(r"[一-鿿]", resp))
        if chinese_chars >= 2:
            score += 0.2

        # --- Emotional / natural expression markers ---
        emotion_count = sum(1 for m in self.EMOTION_MARKERS if m in resp)
        if emotion_count >= 2:
            score += 0.2
        elif emotion_count >= 1:
            score += 0.1

        # --- Dialogue particle presence (makes speech feel natural) ---
        particle_count = sum(1 for p in self.DIALOGUE_PARTICLES if p in resp)
        if particle_count >= 1:
            score += 0.15

        # --- Not just mirroring the prompt ---
        # (responses that are just "好的" or "嗯" should score lower)
        if chinese_chars >= 4:
            score += 0.15

        return min(1.0, score)

    def _length_penalty(self, response: str, ground_truth: str) -> float:
        """Penalize responses that are way too long or too short vs ground truth."""
        resp_len = len(response.strip())
        gt_len = len(ground_truth.strip()) if ground_truth else 20

        if resp_len == 0:
            return 0.5

        # Too short
        if resp_len < 3:
            return 0.3

        # Too long relative to ground truth
        ratio = resp_len / max(1, gt_len)
        if ratio > 4.0:
            return min(0.3, 0.05 * (ratio - 4.0))
        elif ratio > 2.5:
            return 0.05 * (ratio - 2.5)

        return 0.0

    def _repetition_penalty(self, response: str) -> float:
        """Penalize repetitive / degenerate outputs."""
        resp = response.strip()
        if len(resp) < 10:
            return 0.0

        # Check for character-level repetition (e.g., "啊啊啊啊啊")
        chars = list(resp)
        if len(chars) > 0:
            most_common_ratio = max(chars.count(c) for c in set(chars)) / len(chars)
            if most_common_ratio > 0.6:
                return 0.3

        # Check for repeated substrings
        for window in [2, 3]:
            for i in range(len(resp) - window * 3):
                seg = resp[i:i + window]
                if resp.count(seg) >= 4:
                    return 0.2

        return 0.0

    # ── Batch computation ───────────────────────────────────────────

    def compute_batch_rewards(
        self,
        responses: List[str],
        ground_truths: List[str],
        prompts: List[str],
    ) -> Tuple[torch.Tensor, List[Dict[str, float]]]:
        """Compute rewards for a batch of responses.

        Returns:
            rewards: (batch_size,) tensor of scalar rewards.
            all_components: list of per-sample component dicts.
        """
        rewards = []
        all_components = []
        for resp, gt, prompt in zip(responses, ground_truths, prompts):
            total, components = self.compute_reward(resp, gt, prompt)
            rewards.append(total)
            all_components.append(components)

        return torch.tensor(rewards, dtype=torch.float32), all_components

    def compute_batch_reward_stats(
        self, all_components: List[Dict[str, float]]
    ) -> Dict[str, float]:
        """Aggregate component stats across a batch."""
        keys = all_components[0].keys()
        stats = {}
        for key in keys:
            values = [c[key] for c in all_components]
            stats[f"reward_{key}_mean"] = sum(values) / len(values)
            stats[f"reward_{key}_std"] = (
                sum((v - stats[f"reward_{key}_mean"]) ** 2 for v in values)
                / len(values)
            ) ** 0.5
        return stats
