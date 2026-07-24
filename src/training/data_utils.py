"""Data loading and preprocessing utilities for persona roleplay RL training."""

import json
import random
from pathlib import Path
from typing import List, Dict, Optional

from datasets import Dataset
from torch.utils.data import DataLoader


# ── Prompt Templates ────────────────────────────────────────────────────

PERSONA_PASSTHROUGH_TEMPLATE = """{prompt}"""

# Alias map for compatibility with biomemory config system
TEMPLATES = {
    "persona": PERSONA_PASSTHROUGH_TEMPLATE,
    "passthrough": PERSONA_PASSTHROUGH_TEMPLATE,
}


def load_jsonl(file_path: str, max_samples: int = -1) -> List[Dict]:
    """Load JSONL data file.

    Args:
        file_path: Path to .jsonl file.
        max_samples: Maximum number of samples to load (-1 = all).

    Returns:
        List of dicts.
    """
    samples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples > 0 and i >= max_samples:
                break
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def format_prompt(
    prompt: str,
    template: str = "persona",
) -> str:
    """Format a prompt using the specified template.

    For persona roleplay, the 'persona' template is a passthrough —
    the prompt field already contains the full persona block + context + instruction.

    Args:
        prompt: Raw prompt (already contains persona + context + instruction).
        template: Template name ("persona" or "passthrough").

    Returns:
        Formatted prompt string (identical to input for persona template).
    """
    tmpl = TEMPLATES.get(template, PERSONA_PASSTHROUGH_TEMPLATE)
    return tmpl.format(prompt=prompt)


def prepare_dataset(
    data_file: str,
    template: str = "persona",
    max_samples: int = -1,
) -> Dataset:
    """Load and preprocess training data into a HuggingFace Dataset.

    Expected JSONL format (from TAlice build_persona_dataset.py):
        {"prompt": "<persona block + context + instruction>",
         "answer": "<character's canonical line>",
         "tools": [],
         "task": "persona_roleplay",
         "source": "firefly",
         "character": "流萤",
         "context": "<user/situation turn text>"}

    Args:
        data_file: Path to .jsonl file.
        template: Prompt template to apply (default "persona" = passthrough).
        max_samples: Max samples (-1 = all).

    Returns:
        HuggingFace Dataset with 'prompt', 'answer', 'formatted_prompt', 'tools' columns.
    """
    raw = load_jsonl(data_file, max_samples)

    prompts = []
    answers = []
    formatted = []
    tools_list = []

    for sample in raw:
        p = sample.get("prompt", "")
        a = sample.get("answer", "")
        t = sample.get("tools", [])

        prompts.append(p)
        answers.append(a)
        formatted.append(format_prompt(p, template))
        tools_list.append(t)

    dataset = Dataset.from_dict({
        "prompt": prompts,
        "answer": answers,
        "formatted_prompt": formatted,
        "tools": tools_list,
    })

    return dataset


class RLDataCollator:
    """Data collator for RL training — tokenizes formatted prompts.

    Decoder-only models (Qwen3) require left-padding for correct generation.
    The TAlice persona prompts are already self-contained — no additional
    template wrapping is needed beyond format_prompt().

    Args:
        tokenizer: HuggingFace tokenizer instance.
        max_length: Maximum sequence length.
        padding: Padding strategy ('max_length', 'longest', or False).
    """

    def __init__(self, tokenizer, max_length: int = 2048, padding: str = "max_length"):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = padding

    def __call__(self, batch: List[Dict]) -> Dict:
        formatted_prompts = [item["formatted_prompt"] for item in batch]
        answers = [item.get("answer", "") for item in batch]
        tools = [item.get("tools", []) for item in batch]
        raw_prompts = [item.get("prompt", "") for item in batch]

        tokenized = self.tokenizer(
            formatted_prompts,
            max_length=self.max_length,
            padding=self.padding,
            truncation=True,
            return_tensors="pt",
        )

        return {
            **tokenized,
            "answers": answers,
            "tools": tools,
            "raw_prompts": raw_prompts,
            "formatted_prompts": formatted_prompts,
        }


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    collator: RLDataCollator,
    shuffle: bool = True,
    num_workers: int = 4,
) -> DataLoader:
    """Create a DataLoader for RL training.

    Args:
        dataset: HuggingFace Dataset.
        batch_size: Batch size per device.
        collator: Data collator instance.
        shuffle: Whether to shuffle.
        num_workers: Number of data loading workers.

    Returns:
        PyTorch DataLoader.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=True,
    )


def load_multi_file_dataset(
    file_patterns: list,
    template: str = "persona",
    max_samples: int = -1,
) -> Dataset:
    """Load training data from multiple JSONL files and merge into one Dataset.

    Args:
        file_patterns: List of file paths or glob patterns.
                       e.g. ["docs/dataset/*/train.jsonl", "docs/dataset/train.jsonl"]
        template: Prompt template to apply.
        max_samples: Max total samples (-1 = all).

    Returns:
        Merged HuggingFace Dataset.
    """
    import glob as glob_mod

    all_files = []
    for pattern in file_patterns:
        matches = sorted(glob_mod.glob(pattern))
        all_files.extend(matches)

    if not all_files:
        raise FileNotFoundError(f"No files matched patterns: {file_patterns}")

    all_samples = []
    for fpath in all_files:
        samples = load_jsonl(fpath)
        all_samples.extend(samples)

    if max_samples > 0 and len(all_samples) > max_samples:
        random.seed(42)
        all_samples = random.sample(all_samples, max_samples)

    prompts = []
    answers = []
    formatted = []
    tools_list = []

    for sample in all_samples:
        p = sample.get("prompt", "")
        a = sample.get("answer", "")
        t = sample.get("tools", [])

        prompts.append(p)
        answers.append(a)
        formatted.append(format_prompt(p, template))
        tools_list.append(t)

    dataset = Dataset.from_dict({
        "prompt": prompts,
        "answer": answers,
        "formatted_prompt": formatted,
        "tools": tools_list,
    })

    return dataset
