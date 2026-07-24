"""
Generation helpers for RL rollouts / eval.

The core problem this module solves: during GRPO training the *same*
model instance is used both for training (gradient checkpointing ON, to save
VRAM) and for `model.generate()` rollouts (KV cache ON, to be fast).

Gradient checkpointing and `use_cache` are mutually exclusive — HuggingFace
forces `use_cache=False` whenever gradient checkpointing is active, which makes
generation extremely slow (every token recomputes the full history). So before
each generation we must turn gradient checkpointing OFF, then restore it after.

`generate_context` does this in one exception-safe place.
"""

from contextlib import contextmanager


@contextmanager
def generate_context(model):
    """Temporarily put `model` in a KV-cache-friendly state for generation.

    Disables gradient checkpointing and switches to eval mode, yields, then
    restores the original gradient-checkpointing state and training mode —
    even if generation raises.

    Flips the ``gradient_checkpointing`` / ``_gradient_checkpointing`` attribute
    on every submodule and sets ``config.use_cache=True``. We deliberately avoid
    ``gradient_checkpointing_disable()``: under PEFT/LoRA it acts on the wrapper
    and doesn't reach the decoder layers, so transformers keeps forcing
    ``use_cache=False`` (Qwen3 reads ``self.gradient_checkpointing`` directly).

    Args:
        model: the (unwrapped) model to generate with.

    Yields:
        The same model, ready for `.generate(..., use_cache=True)`.
    """
    was_training = model.training
    model.eval()

    # Force gradient checkpointing OFF on every submodule for the duration of
    # generation. We do NOT use gradient_checkpointing_disable() — under
    # PEFT/LoRA it acts on the wrapper and does not reliably reach the decoder
    # layers, so transformers still sees GC as on and forces use_cache=False.
    restore: list = []  # (obj, attr, original_value)
    for mod in model.modules():
        for attr in ("gradient_checkpointing", "_gradient_checkpointing"):
            val = getattr(mod, attr, False)
            if val:
                restore.append((mod, attr, val))
                setattr(mod, attr, False)

    # Re-enable KV cache at the config level (GC init usually sets it False).
    cfg = getattr(model, "config", None)
    cfg_use_cache = None
    if cfg is not None and hasattr(cfg, "use_cache"):
        cfg_use_cache = cfg.use_cache
        cfg.use_cache = True

    try:
        yield model
    finally:
        for mod, attr, orig in restore:
            setattr(mod, attr, orig)
        if cfg is not None and cfg_use_cache is not None:
            cfg.use_cache = cfg_use_cache
        if was_training:
            model.train()
