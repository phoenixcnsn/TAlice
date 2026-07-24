"""
Main RL Trainer for TAlice Persona Roleplay.

Supports:
  - Qwen3-4B + LoRA + GRPO / Dr.GRPO
  - Single GPU or Dual GPU (DeepSpeed ZeRO-2)
  - Chinese persona dialogue training

Adapted from biomemory's BiomniRLTrainer for persona roleplay.
"""

import os
import math
import copy
import random
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from accelerate import Accelerator
from accelerate.utils import set_seed

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, TaskType

from config.config_loader import TrainConfig
from src.algorithms.grpo import GRPOLoss
from src.reward.persona_reward import PersonaRewardModel
from src.utils.generation import generate_context
from src.training.data_utils import (
    prepare_dataset,
    load_multi_file_dataset,
    RLDataCollator,
    create_dataloader,
)
from src.training.monitor import (
    TrainingMonitor,
    compute_grad_norm,
    compute_parameter_norm,
    compute_parameter_change,
    compute_per_layer_changes,
    snapshot_params,
)
from src.utils.metrics import compute_accuracy, ClassificationMetrics


class PersonaRLTrainer:
    """Reinforcement Learning Trainer for persona roleplay.

    Args:
        config: Complete training configuration.
    """

    def __init__(self, config: TrainConfig):
        self.config = config

        # Set seeds early
        random.seed(self.config.training.seed)
        torch.manual_seed(self.config.training.seed)

        # Initialize accelerator
        mixed_precision = self.config.training.mixed_precision
        if mixed_precision == "no":
            mixed_precision = "no"

        # DeepSpeed: use env var (compatible with all accelerate versions).
        # When launched via `deepspeed --num_gpus=N`, the launcher injects the
        # config automatically. Setting the env var here covers manual runs too.
        if self.config.deepspeed.enabled:
            os.environ["ACCELERATE_DEEPSPEED_CONFIG_FILE"] = self.config.deepspeed.config_file

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.config.training.gradient_accumulation_steps,
            mixed_precision=mixed_precision,
        )

        set_seed(self.config.training.seed, device_specific=True)

        # Create output directories
        self._setup_dirs()

        # Load model & tokenizer
        self.model, self.tokenizer = self._load_model_and_tokenizer()

        # Initialize RL algorithm
        self.rl_loss_fn = self._init_rl_algorithm()

        # Initialize reward model (persona-specific)
        self.reward_model = PersonaRewardModel(
            style_weight=self.config.reward.style_weight,
            consistency_weight=self.config.reward.consistency_weight,
            quality_weight=self.config.reward.quality_weight,
            use_length_penalty=self.config.reward.use_length_penalty,
            use_repetition_penalty=self.config.reward.use_repetition_penalty,
        )

        # Initialize optimizer
        self.optimizer = self._init_optimizer()

        # Initialize LR scheduler
        self.lr_scheduler = self._init_lr_scheduler()

        # Initialize monitor
        self.monitor = TrainingMonitor(
            log_dir=self.config.output.log_dir,
            log_interval=self.config.monitoring.log_interval,
            use_wandb=self.config.monitoring.use_wandb,
            wandb_project=self.config.monitoring.wandb_project,
            wandb_run_name=self.config.monitoring.wandb_run_name,
            use_tensorboard=self.config.monitoring.use_tensorboard,
            tensorboard_dir=self.config.monitoring.tensorboard_dir,
        )

        # Training state
        self.current_step = 0
        self.current_epoch = 0
        self.best_metric = -float("inf")

        # Prepare with accelerator
        self.model, self.optimizer, self.lr_scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.lr_scheduler
        )

        if self.accelerator.is_main_process:
            self.accelerator.print(f"[TAlice Trainer] Initialized on {self.accelerator.device}")
            self.accelerator.print(f"[TAlice Trainer] Model: {self.config.model.name}")
            self.accelerator.print(f"[TAlice Trainer] Algorithm: {self.config.rl.algorithm}")
            self.accelerator.print(f"[TAlice Trainer] Effective batch size: "
                                   f"{self.config.training.per_device_batch_size * self.config.training.gradient_accumulation_steps * self.accelerator.num_processes}")

    # ── Setup ───────────────────────────────────────────────────────

    def _setup_dirs(self):
        for d in [
            self.config.output.checkpoint_dir,
            self.config.output.log_dir,
            self.config.output.plot_dir,
        ]:
            Path(d).mkdir(parents=True, exist_ok=True)

    def _load_model_and_tokenizer(self):
        """Load Qwen3 model and tokenizer with optional LoRA + quantization."""
        model_name = self.config.model.name
        dtype = getattr(torch, self.config.model.dtype)

        # Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = "left"

        # Model loading kwargs
        model_kwargs = {
            "trust_remote_code": self.config.model.trust_remote_code,
            "dtype": dtype,
        }

        # Quantization (optional, disabled by default for 4B)
        if self.config.model.quantization.enabled:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=self.config.model.quantization.load_in_4bit,
                bnb_4bit_compute_dtype=getattr(
                    torch, self.config.model.quantization.bnb_4bit_compute_dtype
                ),
                bnb_4bit_use_double_quant=self.config.model.quantization.bnb_4bit_use_double_quant,
                bnb_4bit_quant_type=self.config.model.quantization.bnb_4bit_quant_type,
            )
            model_kwargs["quantization_config"] = bnb_config

        # Attention: sdpa is a big win over eager and needs no extra install
        if self.config.model.use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"
        else:
            model_kwargs["attn_implementation"] = "sdpa"

        # Load base model
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs,
        )

        # LoRA
        if self.config.model.lora.enabled:
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=self.config.model.lora.r,
                lora_alpha=self.config.model.lora.alpha,
                lora_dropout=self.config.model.lora.dropout,
                target_modules=self.config.model.lora.target_modules,
                bias="none",
            )
            model = get_peft_model(model, lora_config)
            if self.accelerator.is_main_process:
                model.print_trainable_parameters()

        # Gradient checkpointing
        if self.config.model.gradient_checkpointing:
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )

        return model, tokenizer

    def _init_rl_algorithm(self):
        algo = self.config.rl.algorithm
        if algo == "dr_grpo":
            from src.algorithms.dr_grpo import DrGRPOLoss  # lazy import
            cfg = self.config.rl.dr_grpo
            return DrGRPOLoss(
                clip_epsilon=cfg.clip_epsilon,
                kl_coef_init=cfg.kl_coef_init,
                kl_coef_min=cfg.kl_coef_min,
                kl_coef_max=cfg.kl_coef_max,
                entropy_coef=cfg.entropy_coef,
                dr_alpha=cfg.dr_alpha,
                reward_std_threshold=cfg.reward_std_threshold,
                dynamic_reward_norm=cfg.dynamic_reward_norm,
                adaptive_kl=cfg.adaptive_kl,
            )
        else:
            cfg = self.config.rl.grpo
            return GRPOLoss(
                clip_epsilon=cfg.clip_epsilon,
                kl_coef=cfg.kl_coef,
                entropy_coef=cfg.entropy_coef,
                normalize_advantage=cfg.normalize_advantage,
            )

    def _init_optimizer(self):
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        opt_cfg = self.config.optimizer

        if opt_cfg.name == "adamw_8bit":
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(
                trainable_params,
                lr=opt_cfg.learning_rate,
                betas=opt_cfg.betas,
                eps=opt_cfg.epsilon,
                weight_decay=opt_cfg.weight_decay,
            )
        elif opt_cfg.name == "sgd":
            return torch.optim.SGD(
                trainable_params,
                lr=opt_cfg.learning_rate,
                momentum=0.9,
                weight_decay=opt_cfg.weight_decay,
            )
        else:
            return AdamW(
                trainable_params,
                lr=opt_cfg.learning_rate,
                betas=opt_cfg.betas,
                eps=opt_cfg.epsilon,
                weight_decay=opt_cfg.weight_decay,
            )

    def _init_lr_scheduler(self):
        """Placeholder — real scheduler created in train() after total_steps known."""
        return LinearLR(
            self.optimizer,
            start_factor=1e-6,
            end_factor=1.0,
            total_iters=self.config.optimizer.warmup_steps,
        )

    # ── Data Loading ────────────────────────────────────────────────

    def _load_data(self):
        data_cfg = self.config.data

        if data_cfg.train_files and len(data_cfg.train_files) > 0:
            self.accelerator.print(
                f"[TAlice Trainer] Loading from {len(data_cfg.train_files)} file patterns..."
            )
            train_dataset = load_multi_file_dataset(
                data_cfg.train_files,
                template=data_cfg.prompt_template,
                max_samples=data_cfg.max_samples,
            )
        else:
            train_dataset = prepare_dataset(
                data_cfg.train_file,
                template=data_cfg.prompt_template,
                max_samples=data_cfg.max_samples,
            )

        eval_dataset = None
        if data_cfg.eval_file:
            eval_dataset = prepare_dataset(
                data_cfg.eval_file,
                template=data_cfg.prompt_template,
                max_samples=data_cfg.max_samples,
            )

        collator = RLDataCollator(
            self.tokenizer,
            max_length=self.config.model.max_seq_length,
            padding="max_length",
        )

        train_loader = create_dataloader(
            train_dataset,
            batch_size=self.config.training.per_device_batch_size,
            collator=collator,
            shuffle=True,
        )

        eval_loader = None
        if eval_dataset:
            eval_loader = create_dataloader(
                eval_dataset,
                batch_size=self.config.training.per_device_batch_size,
                collator=collator,
                shuffle=False,
            )

        return train_loader, eval_loader

    # ── Generation (Rollout) ────────────────────────────────────────

    def _generate_completions(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_completions: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate K completions per prompt for GRPO group sampling.

        Returns log_probs computed from the SAME forward-pass path as
        _compute_log_probs_from_ids — guarantees ratio ≈ 1 at step 0.
        """
        gen_cfg = self.config.training.generation

        input_ids_repeated = input_ids.repeat_interleave(num_completions, dim=0)
        attention_mask_repeated = attention_mask.repeat_interleave(num_completions, dim=0)
        prompt_len = input_ids.shape[1]

        with torch.no_grad():
            unwrapped = self.accelerator.unwrap_model(self.model)

            with generate_context(unwrapped):
                from transformers.generation import (
                    TemperatureLogitsWarper,
                    TopPLogitsWarper,
                    TopKLogitsWarper,
                    LogitsProcessorList,
                )
                logits_processors = LogitsProcessorList()
                generate_kwargs: dict = dict(
                    max_new_tokens=gen_cfg.max_new_tokens,
                    do_sample=gen_cfg.do_sample,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    return_dict_in_generate=True,
                    output_scores=False,
                    use_cache=True,
                )
                if gen_cfg.do_sample:
                    logits_processors.append(
                        TemperatureLogitsWarper(temperature=gen_cfg.temperature))
                    logits_processors.append(
                        TopPLogitsWarper(top_p=gen_cfg.top_p))
                    logits_processors.append(
                        TopKLogitsWarper(top_k=gen_cfg.top_k))
                    generate_kwargs['repetition_penalty'] = gen_cfg.repetition_penalty

                outputs = unwrapped.generate(
                    input_ids=input_ids_repeated,
                    attention_mask=attention_mask_repeated,
                    logits_processor=logits_processors,
                    **generate_kwargs,
                )

        generated_ids = outputs.sequences
        log_probs = self._compute_log_probs_from_ids(
            generated_ids, prompt_len, no_grad=True,
        )

        return generated_ids, log_probs

    def _compute_log_probs_from_ids(
        self,
        generated_ids: torch.Tensor,
        prompt_len: int,
        *,
        no_grad: bool = False,
    ) -> torch.Tensor:
        """Compute average log-prob per completion token.

        Shared implementation for both old_log_probs (no_grad=True)
        and new_log_probs (no_grad=False).  Chunked to avoid OOM on
        Qwen3's 152K vocabulary.
        """
        total_seqs = generated_ids.shape[0]
        fwd_model = self.accelerator.unwrap_model(self.model) if no_grad else self.model

        CHUNK_SIZE = 4
        all_log_probs = []
        ctx = torch.no_grad() if no_grad else nullcontext()

        with ctx:
            for start in range(0, total_seqs, CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, total_seqs)
                chunk = generated_ids[start:end]

                outputs = fwd_model(chunk)
                # Cast to float32 — bf16 overflows on large vocab
                logits = outputs.logits.float()

                shift_logits = logits[:, prompt_len - 1 : -1, :]
                shift_labels = chunk[:, prompt_len:]

                log_sum_exp = torch.logsumexp(shift_logits, dim=-1, keepdim=True)
                selected = shift_logits.gather(-1, shift_labels.unsqueeze(-1))
                log_probs_per_token = (selected - log_sum_exp).squeeze(-1)

                all_log_probs.append(log_probs_per_token.mean(dim=-1))

        return torch.cat(all_log_probs, dim=0)

    def _compute_sequence_log_probs(
        self,
        generated_ids: torch.Tensor,
        prompt_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute new log-probs under current policy (with gradients)."""
        return self._compute_log_probs_from_ids(
            generated_ids, prompt_ids.shape[1], no_grad=False,
        )

    def _decode_and_reward(
        self,
        generated_ids: torch.Tensor,
        prompt_ids: torch.Tensor,
        answers: List[str],
        raw_prompts: List[str],
        num_completions: int,
    ) -> Tuple[torch.Tensor, List[Dict]]:
        """Decode generated sequences and compute persona rewards."""
        gen_texts = self.tokenizer.batch_decode(
            generated_ids[:, prompt_ids.shape[1]:],
            skip_special_tokens=True,
        )

        # Repeat ground truths and prompts K times
        answers_repeated = [a for a in answers for _ in range(num_completions)]
        prompts_repeated = [p for p in raw_prompts for _ in range(num_completions)]

        rewards, components = self.reward_model.compute_batch_rewards(
            responses=gen_texts,
            ground_truths=answers_repeated,
            prompts=prompts_repeated,
        )

        return rewards.to(self.accelerator.device), components

    # ── Core Training Step ──────────────────────────────────────────

    def _training_step(self, batch: Dict, group_size: int) -> Dict[str, float]:
        """Execute one RL training step (GRPO/Dr.GRPO).

        For each prompt in the batch:
          1. Generate K completions (group)
          2. Compute persona rewards (style + consistency + quality)
          3. Compute group-relative advantages
          4. Update policy with PPO-style clipped loss
        """
        input_ids = batch["input_ids"].to(self.accelerator.device)
        attention_mask = batch["attention_mask"].to(self.accelerator.device)
        answers = batch["answers"]
        raw_prompts = batch["raw_prompts"]
        batch_size = input_ids.shape[0]

        # 1. Generate completions
        generated_ids, old_log_probs = self._generate_completions(
            input_ids, attention_mask, group_size
        )

        # 2. Compute rewards
        rewards, reward_components = self._decode_and_reward(
            generated_ids, input_ids, answers, raw_prompts, group_size,
        )

        # 3. Compute new log-probs
        new_log_probs = self._compute_sequence_log_probs(
            generated_ids, input_ids.repeat_interleave(group_size, dim=0)
        )

        # 4. Create group IDs
        group_ids = torch.arange(batch_size, device=self.accelerator.device)
        group_ids = group_ids.repeat_interleave(group_size)

        # 5. Compute RL loss
        loss, loss_stats = self.rl_loss_fn(
            log_probs=new_log_probs,
            old_log_probs=old_log_probs,
            rewards=rewards,
            group_ids=group_ids,
        )

        # 6. Backward pass with NaN guard
        if torch.isnan(loss) or torch.isinf(loss):
            if self.accelerator.is_main_process:
                print("[WARNING] NaN/Inf loss detected — skipping optimizer step. "
                      "This is normal for step 0; if it persists, reduce LR.")
            self.optimizer.zero_grad()
            grad_norm = float("nan")
            accuracy = compute_accuracy(
                self.accelerator.unwrap_model(self.model), input_ids, answers, self.tokenizer
            )
            param_norm = compute_parameter_norm(self.model)
            current_lr = self.optimizer.param_groups[0]["lr"]
            return {
                "loss": float("nan"),
                "policy_loss": loss_stats.get("policy_loss", 0.0),
                "kl_penalty": loss_stats.get("kl_penalty", 0.0),
                "entropy": loss_stats.get("entropy", 0.0),
                "kl_coef": loss_stats.get("kl_coef_current", self.config.rl.grpo.kl_coef),
                "grad_norm": float("nan"),
                "learning_rate": current_lr,
                "accuracy": accuracy,
                "mean_reward": loss_stats.get("mean_reward", 0.0),
                "reward_std": loss_stats.get("reward_std", 0.0),
                "parameter_norm": param_norm,
                "batch_size": batch_size * group_size,
            }

        self.accelerator.backward(loss)

        grad_norm = compute_grad_norm(self.model)

        max_grad_norm = (
            self.config.rl.grpo.max_grad_norm
            if self.config.rl.algorithm == "grpo"
            else self.config.rl.dr_grpo.max_grad_norm
        )
        if max_grad_norm > 0:
            self.accelerator.clip_grad_norm_(self.model.parameters(), max_grad_norm)

        # 7. Optimizer step
        self.optimizer.step()
        self.lr_scheduler.step()
        self.optimizer.zero_grad()

        # 8. Compute accuracy
        accuracy = compute_accuracy(
            self.accelerator.unwrap_model(self.model), input_ids, answers, self.tokenizer
        )

        param_norm = compute_parameter_norm(self.model)
        current_lr = self.optimizer.param_groups[0]["lr"]

        return {
            "loss": loss.item(),
            "policy_loss": loss_stats.get("policy_loss", 0.0),
            "kl_penalty": loss_stats.get("kl_penalty", 0.0),
            "entropy": loss_stats.get("entropy", 0.0),
            "kl_coef": loss_stats.get("kl_coef_current", self.config.rl.grpo.kl_coef),
            "grad_norm": grad_norm,
            "learning_rate": current_lr,
            "accuracy": accuracy,
            "mean_reward": loss_stats.get("mean_reward", 0.0),
            "reward_std": loss_stats.get("reward_std", 0.0),
            "parameter_norm": param_norm,
            "batch_size": batch_size * group_size,
        }

    # ── Evaluation ──────────────────────────────────────────────────

    def _evaluate(self, eval_loader) -> Dict[str, float]:
        """Run evaluation on eval dataset."""
        if eval_loader is None:
            return {"accuracy": 0.0, "f1": 0.0, "recall": 0.0, "precision": 0.0,
                    "loss": 0.0, "mean_reward": 0.0}

        self.model.eval()
        all_predictions = []
        all_ground_truths = []
        total_reward = 0.0
        n_samples = 0

        with torch.no_grad():
            for batch in eval_loader:
                input_ids = batch["input_ids"].to(self.accelerator.device)
                attention_mask = batch["attention_mask"].to(self.accelerator.device)
                answers = batch["answers"]
                raw_prompts = batch["raw_prompts"]

                generated_ids, _ = self._generate_completions(
                    input_ids, attention_mask, num_completions=1
                )

                gen_texts = self.tokenizer.batch_decode(
                    generated_ids[:, input_ids.shape[1]:],
                    skip_special_tokens=True,
                )

                rewards, _ = self.reward_model.compute_batch_rewards(
                    responses=gen_texts,
                    ground_truths=answers,
                    prompts=raw_prompts,
                )

                all_predictions.extend(gen_texts)
                all_ground_truths.extend(answers)
                total_reward += rewards.sum().item()
                n_samples += len(gen_texts)

        clf_metrics = ClassificationMetrics()
        metrics = clf_metrics.compute(all_predictions, all_ground_truths)

        avg_reward = total_reward / max(n_samples, 1)
        self.model.train()

        return {
            "accuracy": metrics.get("accuracy", 0.0),
            "f1": metrics.get("f1", 0.0),
            "recall": metrics.get("recall", 0.0),
            "precision": metrics.get("precision", 0.0),
            "loss": 0.0,
            "mean_reward": avg_reward,
        }

    # ── Main Training Loop ──────────────────────────────────────────

    def train(self):
        """Main training loop."""
        train_loader, eval_loader = self._load_data()

        group_size = (
            self.config.rl.grpo.group_size
            if self.config.rl.algorithm == "grpo"
            else self.config.rl.dr_grpo.group_size
        )

        total_steps = len(train_loader) * self.config.training.num_epochs
        if self.config.training.max_steps > 0:
            total_steps = min(total_steps, self.config.training.max_steps)

        # Re-init LR scheduler with correct total_steps
        opt_cfg = self.config.optimizer
        if opt_cfg.lr_scheduler == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer, T_max=total_steps - opt_cfg.warmup_steps,
            )
            self.lr_scheduler = SequentialLR(
                self.optimizer,
                schedulers=[
                    LinearLR(self.optimizer, start_factor=1e-6, end_factor=1.0,
                             total_iters=opt_cfg.warmup_steps),
                    main_scheduler,
                ],
                milestones=[opt_cfg.warmup_steps],
            )
        elif opt_cfg.lr_scheduler == "linear":
            self.lr_scheduler = LinearLR(
                self.optimizer, start_factor=1.0, end_factor=0.0,
                total_iters=total_steps,
            )
        else:
            self.lr_scheduler = SequentialLR(
                self.optimizer,
                schedulers=[
                    LinearLR(self.optimizer, start_factor=1e-6, end_factor=1.0,
                             total_iters=opt_cfg.warmup_steps),
                    LinearLR(self.optimizer, start_factor=1.0, end_factor=1.0,
                             total_iters=total_steps - opt_cfg.warmup_steps),
                ],
                milestones=[opt_cfg.warmup_steps],
            )

        self.accelerator.print(f"\n{'='*60}")
        self.accelerator.print(f"  TAlice Persona Roleplay — GRPO Training")
        self.accelerator.print(f"  Total steps: {total_steps}")
        self.accelerator.print(f"  Group size:  {group_size}")
        self.accelerator.print(f"  Epochs:      {self.config.training.num_epochs}")
        self.accelerator.print(f"  Algorithm:   {self.config.rl.algorithm}")
        self.accelerator.print(f"  Train size:  {len(train_loader.dataset)} samples")
        if eval_loader:
            self.accelerator.print(f"  Eval size:   {len(eval_loader.dataset)} samples")
        self.accelerator.print(f"{'='*60}\n")

        global_step = 0
        self.model.train()

        for epoch in range(self.config.training.num_epochs):
            self.current_epoch = epoch
            self.monitor.init_progress_bar(len(train_loader), epoch)

            for batch_idx, batch in enumerate(train_loader):
                if self.config.training.max_steps > 0 and global_step >= self.config.training.max_steps:
                    break

                if self.config.monitoring.log_parameter_norm:
                    params_before = snapshot_params(self.model)

                with self.accelerator.accumulate(self.model):
                    step_metrics = self._training_step(batch, group_size)
                    param_change_norm = 0.0

                if self.config.monitoring.log_parameter_norm:
                    params_after = snapshot_params(self.model)
                    param_change_norm = compute_parameter_change(params_before, params_after)
                    if global_step % self.config.monitoring.log_interval == 0:
                        layer_changes = compute_per_layer_changes(params_before, params_after)
                        self.monitor.log_parameter_changes(global_step, layer_changes)

                self.monitor.log_step(
                    step=global_step, epoch=epoch,
                    loss=step_metrics["loss"],
                    policy_loss=step_metrics["policy_loss"],
                    kl_penalty=step_metrics["kl_penalty"],
                    entropy=step_metrics["entropy"],
                    kl_coef=step_metrics["kl_coef"],
                    grad_norm=step_metrics["grad_norm"],
                    learning_rate=step_metrics["learning_rate"],
                    accuracy=step_metrics["accuracy"],
                    mean_reward=step_metrics["mean_reward"],
                    reward_std=step_metrics["reward_std"],
                    parameter_norm=step_metrics["parameter_norm"],
                    parameter_change_norm=param_change_norm,
                    batch_size=step_metrics["batch_size"],
                )

                self.current_step = global_step

                # Evaluation
                if (self.config.monitoring.eval_interval > 0
                        and global_step % self.config.monitoring.eval_interval == 0
                        and global_step > 0):
                    eval_metrics = self._evaluate(eval_loader)
                    self.monitor.log_eval(
                        step=global_step, epoch=epoch, **eval_metrics,
                    )
                    if self.config.output.save_best_only:
                        current_metric = eval_metrics[self.config.output.metric_for_best]
                        if current_metric > self.best_metric:
                            self.best_metric = current_metric
                            self._save_checkpoint(global_step, is_best=True)

                # Save checkpoint
                if (self.config.monitoring.save_interval > 0
                        and global_step % self.config.monitoring.save_interval == 0
                        and global_step > 0):
                    self._save_checkpoint(global_step)

                global_step += 1

            self.monitor.close_epoch()

            # End-of-epoch eval
            eval_metrics = self._evaluate(eval_loader)
            self.monitor.log_eval(step=global_step, epoch=epoch, **eval_metrics)
            self._save_checkpoint(global_step)

        # ── Training completed ──
        self._save_checkpoint(global_step, is_final=True)
        inference_path = self.export_inference_model()
        self.monitor.save_logs()

        self.accelerator.print("\n[TAlice Trainer] Generating training plots...")
        self._generate_plots()
        self._print_final_summary(inference_path)

        self.monitor.cleanup()
        self.accelerator.print("\n[TAlice Trainer] Training complete!")

    # ── Checkpointing ───────────────────────────────────────────────

    def _save_checkpoint(self, step: int, is_best: bool = False, is_final: bool = False):
        ckpt_dir = Path(self.config.output.checkpoint_dir)

        if is_final:
            save_path = ckpt_dir / "final"
        elif is_best:
            save_path = ckpt_dir / "best"
        else:
            save_path = ckpt_dir / f"step_{step}"

        save_path.mkdir(parents=True, exist_ok=True)
        unwrapped_model = self.accelerator.unwrap_model(self.model)

        if self.config.model.lora.enabled:
            if is_final or is_best:
                self.accelerator.print("[TAlice Trainer] Merging LoRA → full model...")
                merged_model = unwrapped_model.merge_and_unload()
                merged_model.save_pretrained(
                    str(save_path), safe_serialization=True, max_shard_size="5GB",
                )
                self.accelerator.print(f"[TAlice Trainer] Merged model saved to {save_path}")
            else:
                unwrapped_model.save_pretrained(str(save_path))
        else:
            unwrapped_model.save_pretrained(
                str(save_path), safe_serialization=True, max_shard_size="5GB",
            )

        self.tokenizer.save_pretrained(str(save_path))

        if self.config.output.save_optimizer_state:
            torch.save(
                {
                    "optimizer": self.optimizer.state_dict(),
                    "lr_scheduler": self.lr_scheduler.state_dict(),
                    "step": step,
                    "epoch": self.current_epoch,
                },
                str(save_path / "training_state.pt"),
            )

        self.accelerator.print(f"[TAlice Trainer] Checkpoint saved to {save_path}")

        if is_final:
            self._export_model_card(save_path)

    def _export_model_card(self, save_path: Path):
        import json
        from datetime import datetime

        card = {
            "model": self.config.model.name,
            "algorithm": self.config.rl.algorithm,
            "task": "persona_roleplay",
            "training_date": datetime.now().isoformat(),
            "total_steps": self.current_step,
            "total_epochs": self.current_epoch,
            "final_metrics": {},
            "hyperparameters": {
                "learning_rate": self.config.optimizer.learning_rate,
                "lora_r": self.config.model.lora.r if self.config.model.lora.enabled else None,
                "lora_alpha": self.config.model.lora.alpha if self.config.model.lora.enabled else None,
                "group_size": (
                    self.config.rl.grpo.group_size
                    if self.config.rl.algorithm == "grpo"
                    else self.config.rl.dr_grpo.group_size
                ),
                "clip_epsilon": (
                    self.config.rl.grpo.clip_epsilon
                    if self.config.rl.algorithm == "grpo"
                    else self.config.rl.dr_grpo.clip_epsilon
                ),
                "max_seq_length": self.config.model.max_seq_length,
                "reward_weights": {
                    "style": self.config.reward.style_weight,
                    "consistency": self.config.reward.consistency_weight,
                    "quality": self.config.reward.quality_weight,
                },
            },
        }

        if self.monitor.eval_history:
            last_eval = self.monitor.eval_history[-1]
            card["final_metrics"] = {
                "accuracy": last_eval.accuracy,
                "f1_score": last_eval.f1_score,
                "recall": last_eval.recall,
                "precision": last_eval.precision,
                "mean_reward": last_eval.mean_reward,
            }

        with open(save_path / "model_card.json", "w") as f:
            json.dump(card, f, indent=2, ensure_ascii=False)

        self.accelerator.print(f"[TAlice Trainer] Model card exported to {save_path / 'model_card.json'}")

    def export_inference_model(self, output_dir: Optional[str] = None):
        """Export a clean inference-ready model (LoRA merged if applicable)."""
        if output_dir is None:
            output_dir = str(Path(self.config.output.checkpoint_dir) / "inference")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        self.accelerator.print(f"[TAlice Trainer] Exporting inference model to {output_path}...")
        unwrapped_model = self.accelerator.unwrap_model(self.model)

        if self.config.model.lora.enabled:
            self.accelerator.print("[TAlice Trainer] Merging LoRA adapters...")
            merged_model = unwrapped_model.merge_and_unload()
            merged_model.save_pretrained(
                str(output_path), safe_serialization=True, max_shard_size="5GB",
            )
        else:
            unwrapped_model.save_pretrained(
                str(output_path), safe_serialization=True, max_shard_size="5GB",
            )

        self.tokenizer.save_pretrained(str(output_path))
        self._export_model_card(output_path)

        self.accelerator.print(f"[TAlice Trainer] Inference model exported to {output_path}")
        return str(output_path)

    # ── Post-training ───────────────────────────────────────────────

    def _generate_plots(self):
        """Generate training curves."""
        plot_dir = Path(self.config.output.plot_dir)

        try:
            from src.utils.visualization import (
                plot_training_curves, plot_parameter_changes,
                plot_final_metrics, export_training_data_to_excel,
            )

            plot_training_curves(
                self.monitor.step_history,
                save_path=str(plot_dir / "training_curves.png"),
            )

            if self.monitor.parameter_changes:
                plot_parameter_changes(
                    self.monitor.parameter_changes,
                    save_path=str(plot_dir / "parameter_changes.png"),
                )

            if self.monitor.eval_history:
                plot_final_metrics(
                    self.monitor.eval_history,
                    save_path=str(plot_dir / "final_metrics.png"),
                )

            export_training_data_to_excel(
                step_history=self.monitor.step_history,
                eval_history=self.monitor.eval_history,
                param_changes=self.monitor.parameter_changes if self.monitor.parameter_changes else None,
                save_path=str(plot_dir / "training_data.xlsx"),
            )
        except Exception as e:
            self.accelerator.print(f"[TAlice Trainer] Plot generation skipped: {e}")

    def _print_final_summary(self, inference_path: str = ""):
        if not self.monitor.eval_history:
            return

        last_eval = self.monitor.eval_history[-1]
        train_losses = [s.loss for s in self.monitor.step_history]
        train_accs = [s.accuracy for s in self.monitor.step_history]
        rewards = [s.mean_reward for s in self.monitor.step_history]

        summary = f"""
┌─────────────────────────────────────────────────────────────────────┐
│              TAlice Persona Training — COMPLETE                      │
├─────────────────────────────────────────────────────────────────────┤
│  Model:       {self.config.model.name:<50s} │
│  Algorithm:   {self.config.rl.algorithm:<50s} │
│  Total Steps: {len(self.monitor.step_history):<50d} │
│  Peak LR:     {self.config.optimizer.learning_rate:<50.2e} │
├─────────────────────────────────────────────────────────────────────┤
│  Training Metrics (Final 100 steps)                                  │
│    Loss:        {sum(train_losses[-100:])/max(1,len(train_losses[-100:])):.4f}                                  │
│    Avg Reward:  {sum(rewards[-100:])/max(1,len(rewards[-100:])):.4f}                                  │
│    Avg Acc:     {sum(train_accs[-100:])/max(1,len(train_accs[-100:])):.4f}                                  │
├─────────────────────────────────────────────────────────────────────┤
│  Evaluation (Final)                                                  │
│    Accuracy:    {last_eval.accuracy:.4f}                                  │
│    F1 Score:    {last_eval.f1_score:.4f}                                  │
│    Recall:      {last_eval.recall:.4f}                                  │
│    Precision:   {last_eval.precision:.4f}                                  │
│    Eval Reward: {last_eval.mean_reward:.4f}                                  │
├─────────────────────────────────────────────────────────────────────┤
│  Inference Model: {inference_path:<55s} │
└─────────────────────────────────────────────────────────────────────┘
"""
        self.accelerator.print(summary)
