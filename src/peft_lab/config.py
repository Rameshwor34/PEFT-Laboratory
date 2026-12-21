"""Configuration loading and fail-fast validation."""
from pathlib import Path
import yaml

DEFAULTS = {"dataset": "bitext/Bitext-customer-support-llm-chatbot-training-dataset", "dataset_revision": "main", "model_revision": "main", "seed": 42, "max_length": 256, "learning_rate": 0.0002, "epochs": 3, "batch_size": 2, "gradient_accumulation": 8, "weight_decay": 0.01, "warmup_ratio": 0.06, "precision": "bf16", "rank": 16, "alpha": 32, "dropout": 0.05, "bottleneck": 64, "target_modules": ["q_proj", "v_proj"], "output_root": "runs"}
ALLOWED = set(DEFAULTS) | {"model", "method", "name"}

ALLOWED.update({'limit_per_label', 'model_source', 'bf16_sgd'})

def validate(raw):
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a mapping")
    unknown = set(raw) - ALLOWED
    if unknown:
        raise ValueError("Unknown configuration keys: " + ", ".join(sorted(unknown)))
    cfg = {**DEFAULTS, **raw}
    if cfg.get("model") not in ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"):
        raise ValueError("model must be a specified Qwen2.5 base model")
    source = cfg.get("model_source")
    if source is not None and (not isinstance(source, str) or not Path(source).is_dir()):
        raise ValueError("model_source must be an existing local directory")
    if cfg.get("method") not in ("full", "lora", "qlora", "adapter"):
        raise ValueError("method must be full, lora, qlora, or adapter")
    if cfg["rank"] not in (4, 8, 16, 32, 64):
        raise ValueError("rank must be 4, 8, 16, 32, or 64")
    if cfg["precision"] not in ("fp32", "fp16", "bf16"):
        raise ValueError("Unsupported precision")
    for key in ("max_length", "epochs", "batch_size", "gradient_accumulation", "bottleneck", "alpha"):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] < 1:
            raise ValueError(key + " must be a positive integer")
    if cfg["learning_rate"] <= 0 or not 0 <= cfg["dropout"] < 1 or not 0 <= cfg["warmup_ratio"] <= 1 or cfg["weight_decay"] < 0:
        raise ValueError("Invalid optimizer or dropout settings")
    if not isinstance(cfg["seed"], int) or not isinstance(cfg["target_modules"], list) or not cfg["target_modules"]:
        raise ValueError("Invalid seed or target modules")
    if "bf16_sgd" in cfg and (type(cfg["bf16_sgd"]) is not bool or
                              cfg["method"] != "full" or cfg["precision"] != "bf16"):
        raise ValueError("bf16_sgd is a boolean option for full bf16 tuning only")
    limit = cfg.get('limit_per_label')
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError('limit_per_label must be a positive integer or null')
    return cfg

def load_config(path):
    with Path(path).open(encoding="utf-8") as f:
        return validate(yaml.safe_load(f))
