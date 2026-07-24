"""Configuration loader — all hyperparameters in one place.

Adapted from biomemory for TAlice persona roleplay training.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Literal

import yaml


# ── Sub-config dataclasses ──────────────────────────────────────────────

@dataclass
class LoRAConfig:
    enabled: bool = True
    r: int = 64
    alpha: int = 128
    dropout: float = 0.05
    target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])


@dataclass
class QuantizationConfig:
    enabled: bool = False
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_quant_type: str = "nf4"


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen3-4B"
    dtype: str = "bfloat16"
    max_seq_length: int = 2048
    use_flash_attention: bool = False
    trust_remote_code: bool = True
    gradient_checkpointing: bool = True
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)


@dataclass
class GRPOConfig:
    group_size: int = 8
    clip_epsilon: float = 0.2
    kl_coef: float = 0.02
    gamma: float = 0.99
    lam: float = 0.95
    entropy_coef: float = 0.01
    max_grad_norm: float = 1.0
    normalize_advantage: bool = True
    use_vllm: bool = False


@dataclass
class DrGRPOConfig:
    group_size: int = 8
    clip_epsilon: float = 0.2
    kl_coef_init: float = 0.02
    kl_coef_min: float = 0.001
    kl_coef_max: float = 0.1
    gamma: float = 0.99
    lam: float = 0.95
    entropy_coef: float = 0.02
    max_grad_norm: float = 1.0
    dynamic_reward_norm: bool = True
    reward_std_threshold: float = 0.1
    adaptive_kl: bool = True
    dr_alpha: float = 0.8


@dataclass
class RLConfig:
    algorithm: Literal["grpo", "dr_grpo"] = "grpo"
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    dr_grpo: DrGRPOConfig = field(default_factory=DrGRPOConfig)


@dataclass
class OptimizerConfig:
    name: str = "adamw"
    learning_rate: float = 2.0e-5
    lr_scheduler: str = "cosine"
    warmup_steps: int = 50
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    epsilon: float = 1.0e-8


@dataclass
class GenerationConfig:
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 50
    max_new_tokens: int = 128
    do_sample: bool = True
    repetition_penalty: float = 1.05


@dataclass
class TrainingConfig:
    num_epochs: int = 5
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_steps: int = -1
    seed: int = 42
    mixed_precision: str = "bf16"
    generation: GenerationConfig = field(default_factory=GenerationConfig)


@dataclass
class MonitoringConfig:
    log_interval: int = 1
    eval_interval: int = 25
    save_interval: int = 100
    log_grad_norm: bool = True
    log_learning_rate: bool = True
    log_accuracy: bool = True
    log_kl_divergence: bool = True
    log_parameter_norm: bool = True
    use_wandb: bool = False
    wandb_project: str = "talice-persona-rl"
    wandb_run_name: Optional[str] = None
    use_tensorboard: bool = True
    tensorboard_dir: str = "./outputs/tensorboard"


@dataclass
class DataConfig:
    train_file: str = "./docs/dataset/train.jsonl"
    train_files: list = field(default_factory=lambda: [
        "./docs/dataset/firefly/train.jsonl",
        "./docs/dataset/alysia/train.jsonl",
    ])
    eval_file: str = "./docs/dataset/eval.jsonl"
    eval_files: list = field(default_factory=list)
    prompt_template: str = "persona"
    max_samples: int = -1


@dataclass
class RewardConfig:
    style_weight: float = 1.0
    consistency_weight: float = 0.5
    quality_weight: float = 0.3
    use_length_penalty: bool = True
    use_repetition_penalty: bool = True


@dataclass
class DeepSpeedConfig:
    enabled: bool = False
    config_file: str = "./config/ds_config_zero2.json"


@dataclass
class OutputConfig:
    checkpoint_dir: str = "./outputs/checkpoints"
    log_dir: str = "./outputs/logs"
    plot_dir: str = "./outputs/plots"
    save_optimizer_state: bool = True
    save_best_only: bool = False
    metric_for_best: str = "accuracy"


# ── Master config ───────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    """Master configuration for TAlice persona roleplay RL training."""
    model: ModelConfig = field(default_factory=ModelConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    data: DataConfig = field(default_factory=DataConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    deepspeed: DeepSpeedConfig = field(default_factory=DeepSpeedConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict:
        result = {}
        for category in ["model", "rl", "optimizer", "training", "monitoring",
                          "data", "reward", "deepspeed"]:
            cat_val = getattr(self, category)
            if hasattr(cat_val, "__dataclass_fields__"):
                for k, v in cat_val.__dict__.items():
                    if not isinstance(v, (dict, list, tuple)):
                        result[f"{category}.{k}"] = str(v)
        return result


# ── Loader ──────────────────────────────────────────────────────────────

def _dict_to_dataclass(cls, d: dict) -> object:
    """Recursively convert dict to dataclass instance."""
    field_types = {f.name: f.type for f in cls.__dataclass_fields__.values()}
    kwargs = {}
    for k, v in d.items():
        if k not in field_types:
            continue
        ftype = field_types[k]
        if isinstance(v, dict) and hasattr(ftype, "__dataclass_fields__"):
            kwargs[k] = _dict_to_dataclass(ftype, v)
        else:
            kwargs[k] = v
    return cls(**kwargs)


def load_config(config_path: str) -> TrainConfig:
    """Load configuration from YAML file.

    Args:
        config_path: Path to config.yaml file.

    Returns:
        TrainConfig dataclass instance.
    """
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    model_cfg = _dict_to_dataclass(ModelConfig, raw.get("model", {}))
    if "lora" in raw.get("model", {}):
        model_cfg.lora = _dict_to_dataclass(LoRAConfig, raw["model"]["lora"])
    if "quantization" in raw.get("model", {}):
        model_cfg.quantization = _dict_to_dataclass(
            QuantizationConfig, raw["model"]["quantization"]
        )

    rl_raw = raw.get("rl", {})
    rl_cfg = RLConfig(algorithm=rl_raw.get("algorithm", "grpo"))
    if "grpo" in rl_raw:
        rl_cfg.grpo = _dict_to_dataclass(GRPOConfig, rl_raw["grpo"])
    if "dr_grpo" in rl_raw:
        rl_cfg.dr_grpo = _dict_to_dataclass(DrGRPOConfig, rl_raw["dr_grpo"])

    opt_cfg = _dict_to_dataclass(OptimizerConfig, raw.get("optimizer", {}))

    train_raw = raw.get("training", {})
    gen_raw = train_raw.pop("generation", {})
    train_cfg = _dict_to_dataclass(TrainingConfig, train_raw)
    train_cfg.generation = _dict_to_dataclass(GenerationConfig, gen_raw)

    mon_cfg = _dict_to_dataclass(MonitoringConfig, raw.get("monitoring", {}))
    data_cfg = _dict_to_dataclass(DataConfig, raw.get("data", {}))
    reward_cfg = _dict_to_dataclass(RewardConfig, raw.get("reward", {}))
    ds_cfg = _dict_to_dataclass(DeepSpeedConfig, raw.get("deepspeed", {}))
    out_cfg = _dict_to_dataclass(OutputConfig, raw.get("output", {}))

    return TrainConfig(
        model=model_cfg,
        rl=rl_cfg,
        optimizer=opt_cfg,
        training=train_cfg,
        monitoring=mon_cfg,
        data=data_cfg,
        reward=reward_cfg,
        deepspeed=ds_cfg,
        output=out_cfg,
    )
