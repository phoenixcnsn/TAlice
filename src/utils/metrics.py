"""
Evaluation metrics for persona roleplay training.

Simplified from biomemory — persona evaluation focuses on:
  - Accuracy (exact / fuzzy match with ground truth character line)
  - F1 / Recall / Precision (based on character-level overlap)
"""

import re
from typing import List, Dict, Optional

import torch
import numpy as np
from collections import Counter

from src.utils.generation import generate_context


def compute_accuracy(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    ground_truths: List[str],
    tokenizer,
    k: int = 1,
) -> float:
    """Compute generation accuracy for persona responses.

    Generates greedily and compares with ground truth using
    character-level fuzzy matching (appropriate for Chinese dialogue).

    Args:
        model: The (unwrapped) language model.
        input_ids: Tokenized prompts (batch_size, seq_len).
        ground_truths: List of expected character lines.
        tokenizer: Tokenizer for decoding.

    Returns:
        Accuracy score [0, 1].
    """
    if not ground_truths:
        return 0.0

    device = input_ids.device
    batch_size = input_ids.shape[0]
    correct = 0
    total = 0

    with generate_context(model), torch.no_grad():
        for i in range(batch_size):
            prompt_ids = input_ids[i : i + 1]

            outputs = model.generate(
                input_ids=prompt_ids,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            gen_text = tokenizer.decode(
                outputs[0][prompt_ids.shape[1]:],
                skip_special_tokens=True,
            ).strip()

            gt = ground_truths[i].strip()

            # Exact match
            if gen_text == gt:
                correct += 1
            # Fuzzy: gt contained in gen or significant overlap
            elif gt in gen_text or gen_text in gt:
                correct += 1
            # Character-level Jaccard > 0.5
            else:
                gen_chars = set(gen_text)
                gt_chars = set(gt)
                if gt_chars:
                    overlap = len(gen_chars & gt_chars)
                    jaccard = overlap / len(gen_chars | gt_chars)
                    if jaccard > 0.5:
                        correct += 1
            total += 1

    return correct / max(total, 1)


class ClassificationMetrics:
    """Compute F1, recall, precision for persona evaluation.

    Uses character-level tokenization for Chinese text comparison.
    """

    def __init__(self, average: str = "macro"):
        self.average = average

    def compute(
        self,
        predictions: List[str],
        ground_truths: List[str],
    ) -> Dict[str, float]:
        if not predictions or not ground_truths:
            return {"accuracy": 0.0, "f1": 0.0, "recall": 0.0, "precision": 0.0}

        pred_norm = [self._normalize(p) for p in predictions]
        gt_norm = [self._normalize(g) for g in ground_truths]

        # Treat each unique ground truth as a "class"
        all_labels = list(set(gt_norm))
        label_to_idx = {label: i for i, label in enumerate(all_labels)}

        y_true = []
        y_pred = []

        for gt, pred in zip(gt_norm, pred_norm):
            gt_idx = label_to_idx.get(gt, -1)
            pred_idx = label_to_idx.get(pred, -1)
            if pred_idx == -1:
                # Find best match by character overlap
                pred_idx = self._best_match(pred, all_labels)
                pred_idx = label_to_idx.get(all_labels[pred_idx], -1) if pred_idx >= 0 else -1
            y_true.append(gt_idx)
            y_pred.append(pred_idx)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        valid = (y_true >= 0) & (y_pred >= 0)
        y_true = y_true[valid]
        y_pred = y_pred[valid]

        if len(y_true) == 0:
            return {"accuracy": 0.0, "f1": 0.0, "recall": 0.0, "precision": 0.0}

        n_classes = len(all_labels)
        accuracy = (y_true == y_pred).mean()

        f1_scores, recall_scores, precision_scores = [], [], []
        for cls_idx in range(n_classes):
            tp = ((y_true == cls_idx) & (y_pred == cls_idx)).sum()
            fp = ((y_true != cls_idx) & (y_pred == cls_idx)).sum()
            fn = ((y_true == cls_idx) & (y_pred != cls_idx)).sum()

            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)

            f1_scores.append(f1)
            recall_scores.append(recall)
            precision_scores.append(precision)

        if self.average == "macro":
            f1 = np.mean(f1_scores) if f1_scores else 0.0
            recall = np.mean(recall_scores) if recall_scores else 0.0
            precision = np.mean(precision_scores) if precision_scores else 0.0
        else:  # micro
            tp_all = sum(((y_true == i) & (y_pred == i)).sum() for i in range(n_classes))
            fp_all = sum(((y_true != i) & (y_pred == i)).sum() for i in range(n_classes))
            fn_all = sum(((y_true == i) & (y_pred != i)).sum() for i in range(n_classes))
            precision = tp_all / max(tp_all + fp_all, 1)
            recall = tp_all / max(tp_all + fn_all, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        return {
            "accuracy": float(accuracy),
            "f1": float(f1),
            "recall": float(recall),
            "precision": float(precision),
        }

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.strip()
        text = re.sub(r"\s+", "", text)
        return text

    @staticmethod
    def _best_match(pred: str, candidates: List[str]) -> int:
        """Find best candidate by character-level Jaccard similarity."""
        pred_chars = set(pred)
        best_score = -1
        best_idx = 0
        for i, c in enumerate(candidates):
            c_chars = set(c)
            union = len(pred_chars | c_chars)
            if union == 0:
                continue
            score = len(pred_chars & c_chars) / union
            if score > best_score:
                best_score = score
                best_idx = i
        return best_idx
