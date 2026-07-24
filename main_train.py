#!/usr/bin/env python3
"""
TAlice Persona Roleplay RL Training — Main Entry Point.

Usage:
    # Train Qwen3-4B with GRPO + LoRA (single GPU)
    python main_train.py --config config/config.yaml

    # Train with dual GPU (DeepSpeed ZeRO-2)
    deepspeed --num_gpus=2 main_train.py --config config/config.yaml --deepspeed

    # Override specific parameters
    python main_train.py --config config/config.yaml --lr 1e-5 --epochs 10 --group-size 16
"""
# ── GPU env fix: must run BEFORE any import that touches torch/CUDA ──
import os as _os
import sys as _sys

if _os.environ.get("NVIDIA_VISIBLE_DEVICES") == "void":
    print("[GPU] NVIDIA_VISIBLE_DEVICES=void, auto-fixing...", file=_sys.stderr)
    _os.environ.pop("NVIDIA_VISIBLE_DEVICES", None)
    _os.environ["NVIDIA_VISIBLE_DEVICES"] = "all"
    _os.execve(_sys.executable, [_sys.executable] + _sys.argv, _os.environ)

import argparse
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config.config_loader import load_config, TrainConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="TAlice Persona Roleplay RL Training — GRPO/Dr.GRPO with Qwen3 + LoRA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Config file
    parser.add_argument("--config", "-c", type=str, default="config/config.yaml",
                        help="Path to configuration YAML file.")

    # Model selection
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="Model name override (e.g., Qwen/Qwen3-4B).")

    # Algorithm selection
    parser.add_argument("--algo", type=str, choices=["grpo", "dr_grpo"], default=None,
                        help="RL algorithm override.")

    # Training overrides
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override.")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs override.")
    parser.add_argument("--batch-size", type=int, default=None, help="Per-device batch size override.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps override.")
    parser.add_argument("--group-size", type=int, default=None, help="GRPO group size (K) override.")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Max new tokens for generation override.")
    parser.add_argument("--max-steps", type=int, default=None, help="Max training steps override.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")

    # Data
    parser.add_argument("--train-file", type=str, default=None, help="Training data JSONL path.")
    parser.add_argument("--eval-file", type=str, default=None, help="Eval data JSONL path.")

    # LoRA
    parser.add_argument("--lora-r", type=int, default=None, help="LoRA rank override.")
    parser.add_argument("--lora-alpha", type=int, default=None, help="LoRA alpha override.")
    parser.add_argument("--no-lora", action="store_true", help="Disable LoRA (full fine-tuning).")

    # Quantization
    parser.add_argument("--no-quant", action="store_true", help="Disable 4-bit quantization.")

    # Monitoring
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging.")
    parser.add_argument("--no-tensorboard", action="store_true", help="Disable TensorBoard logging.")
    parser.add_argument("--log-interval", type=int, default=None, help="Log every N steps.")
    parser.add_argument("--eval-interval", type=int, default=None, help="Evaluate every N steps.")
    parser.add_argument("--save-interval", type=int, default=None, help="Save checkpoint every N steps.")

    # Output
    parser.add_argument("--output-dir", type=str, default=None, help="Base output directory.")
    parser.add_argument("--run-name", type=str, default=None, help="Run name for logging.")

    # DeepSpeed
    parser.add_argument("--deepspeed", action="store_true", help="Force enable DeepSpeed.")
    parser.add_argument("--deepspeed_config", type=str, default="./config/ds_config_zero2.json",
                        help="DeepSpeed config file path.")
    parser.add_argument("--no-deepspeed", action="store_true", help="Force disable DeepSpeed.")
    parser.add_argument("--local_rank", type=int, default=0, help=argparse.SUPPRESS)

    return parser.parse_known_args()[0]


def apply_overrides(config: TrainConfig, args) -> TrainConfig:
    """Apply command-line argument overrides to config."""
    if args.model:
        config.model.name = args.model
    if args.algo:
        config.rl.algorithm = args.algo

    if args.lr is not None:
        config.optimizer.learning_rate = args.lr
    if args.epochs is not None:
        config.training.num_epochs = args.epochs
    if args.batch_size is not None:
        config.training.per_device_batch_size = args.batch_size
    if args.grad_accum is not None:
        config.training.gradient_accumulation_steps = args.grad_accum
    if args.max_steps is not None:
        config.training.max_steps = args.max_steps
    if args.seed is not None:
        config.training.seed = args.seed

    if args.group_size is not None:
        config.rl.grpo.group_size = args.group_size
        config.rl.dr_grpo.group_size = args.group_size
    if args.max_new_tokens is not None:
        config.training.generation.max_new_tokens = args.max_new_tokens

    if args.train_file:
        config.data.train_file = args.train_file
    if args.eval_file:
        config.data.eval_file = args.eval_file

    if args.lora_r is not None:
        config.model.lora.r = args.lora_r
    if args.lora_alpha is not None:
        config.model.lora.alpha = args.lora_alpha
    if args.no_lora:
        config.model.lora.enabled = False

    if args.no_quant:
        config.model.quantization.enabled = False

    if args.wandb:
        config.monitoring.use_wandb = True
    if args.no_tensorboard:
        config.monitoring.use_tensorboard = False
    if args.log_interval is not None:
        config.monitoring.log_interval = args.log_interval
    if args.eval_interval is not None:
        config.monitoring.eval_interval = args.eval_interval
    if args.save_interval is not None:
        config.monitoring.save_interval = args.save_interval

    if args.output_dir:
        config.output.checkpoint_dir = f"{args.output_dir}/checkpoints"
        config.output.log_dir = f"{args.output_dir}/logs"
        config.output.plot_dir = f"{args.output_dir}/plots"
    if args.run_name:
        config.monitoring.wandb_run_name = args.run_name

    if args.deepspeed:
        config.deepspeed.enabled = True
    if args.deepspeed_config:
        config.deepspeed.config_file = args.deepspeed_config
    if args.no_deepspeed:
        config.deepspeed.enabled = False

    return config


def print_config_banner(config: TrainConfig):
    algo_cfg = config.rl.grpo if config.rl.algorithm == "grpo" else config.rl.dr_grpo

    banner = f"""
╔══════════════════════════════════════════════════════════════════╗
║           TAlice Persona Roleplay — Training Config               ║
╠══════════════════════════════════════════════════════════════════╣
║  Model:         {config.model.name:<48s} ║
║  Algorithm:     {config.rl.algorithm:<48s} ║
║  Group Size:    {algo_cfg.group_size:<48d} ║
║  Clip ε:        {algo_cfg.clip_epsilon:<48.3f} ║
║  Learning Rate: {config.optimizer.learning_rate:<48.2e} ║
║  LR Schedule:   {config.optimizer.lr_scheduler:<48s} ║
║  Warmup Steps:  {config.optimizer.warmup_steps:<48d} ║
║  Batch Size:    {config.training.per_device_batch_size:<48d} ║
║  Grad Accum:    {config.training.gradient_accumulation_steps:<48d} ║
║  Epochs:        {config.training.num_epochs:<48d} ║
║  Max Seq Len:   {config.model.max_seq_length:<48d} ║
║  Max New Tok:   {config.training.generation.max_new_tokens:<48d} ║
║  LoRA:          {'Enabled (r=' + str(config.model.lora.r) + ', α=' + str(config.model.lora.alpha) + ')':<48s} ║
║  Quantization:  {'Enabled (4-bit NF4)' if config.model.quantization.enabled else 'Disabled':<48s} ║
║  DeepSpeed:     {'Enabled' if config.deepspeed.enabled else 'Disabled':<48s} ║
║  Mixed Prec:    {config.training.mixed_precision:<48s} ║
║  Seed:          {config.training.seed:<48d} ║
╚══════════════════════════════════════════════════════════════════╝
"""
    print(banner)


def check_cuda(config: TrainConfig):
    import torch

    if torch.cuda.is_available():
        gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        print(f"[GPU] {torch.cuda.device_count()} device(s) detected: {gpu_names}")
        return

    nvidia_env = os.environ.get("NVIDIA_VISIBLE_DEVICES", "not set")
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES", "not set")

    msg = f"""
{'='*60}
  ERROR: CUDA is not available!
  NVIDIA_VISIBLE_DEVICES = {nvidia_env}
  CUDA_VISIBLE_DEVICES   = {cuda_env}
  Quick checks: nvidia-smi, ls /dev/nvidia*
{'='*60}
"""
    if config.deepspeed.enabled:
        print(msg)
        sys.exit(1)
    else:
        print(f"\n{'='*60}\n  WARNING: CUDA not available — running on CPU."
              f"\n  This will be very slow.\n{'='*60}\n")


def main():
    args = parse_args()
    config = load_config(args.config)
    config = apply_overrides(config, args)

    check_cuda(config)
    print_config_banner(config)

    from src.training.trainer import PersonaRLTrainer

    trainer = PersonaRLTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
