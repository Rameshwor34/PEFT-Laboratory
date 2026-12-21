"""Single experiment runner. Each run has an isolated immutable output directory."""
import json
import platform
import time
import traceback
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch
from datasets import Dataset, load_dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed
from .data import split_rows, fingerprint
from .modeling import build_model, counts, save_model

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")

def metrics(pred):
    logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
    y = np.argmax(logits, axis=-1)
    return {"accuracy": float(accuracy_score(pred.label_ids, y)), "macro_f1": float(f1_score(pred.label_ids, y, average="macro", zero_division=0))}

def run(cfg):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["output_root"]) / (stamp + "-" + uuid.uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "config.json", cfg)
    status = {"status": "running", "started_utc": stamp}
    dump(out / "status.json", status)
    try:
        execute(cfg, out)
        status["status"] = "completed"
    except Exception as exc:
        status.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        status["finished_utc"] = datetime.now(timezone.utc).isoformat()
        dump(out / "status.json", status)
        print("Run directory:", out)

def execute(cfg, out):
    set_seed(cfg["seed"])
    if cfg["precision"] == "bf16" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("bf16 requires a supported CUDA device; choose fp32 for CPU")
    if cfg["precision"] == "fp16" and not torch.cuda.is_available():
        raise RuntimeError("fp16 requires CUDA; choose fp32 for CPU")
    raw = load_dataset(cfg["dataset"], revision=cfg["dataset_revision"], split="train")
    splits, manifest = split_rows(raw, cfg["seed"], cfg.get('limit_per_label'))
    labels = sorted({r["label"] for r in splits["train"]})
    if len(labels) < 2:
        raise ValueError("At least two categories are required")
    dump(out / "split_manifest.json", manifest)
    dump(out / "labels.json", labels)
    tok = AutoTokenizer.from_pretrained(cfg.get("model_source") or cfg["model"], revision=cfg["model_revision"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids = {label: i for i, label in enumerate(labels)}
    def encode(batch):
        result = tok(batch["text"], truncation=True, max_length=cfg["max_length"])
        result["labels"] = [ids[x] for x in batch["label"]]
        return result
    ds = {k: Dataset.from_list(v).map(encode, batched=True, remove_columns=["text", "label"]) for k, v in splits.items()}
    gpu = torch.cuda.is_available()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    setup = time.perf_counter()
    model = build_model(cfg, tok, labels)
    params = counts(model)
    options = {"optim": "sgd", "gradient_checkpointing": True} if cfg.get("bf16_sgd") else {}
    args = TrainingArguments(**options, output_dir=str(out / "trainer"), num_train_epochs=cfg["epochs"], per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=cfg["batch_size"], gradient_accumulation_steps=cfg["gradient_accumulation"], learning_rate=cfg["learning_rate"], weight_decay=cfg["weight_decay"], warmup_ratio=cfg["warmup_ratio"], bf16=cfg["precision"] == "bf16", fp16=cfg["precision"] == "fp16", eval_strategy="epoch", save_strategy="no", logging_strategy="steps", logging_steps=50, report_to="none", seed=cfg["seed"], data_seed=cfg["seed"], dataloader_num_workers=0)
    trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["validation"], processing_class=tok, data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
    if gpu: torch.cuda.synchronize()
    setup_seconds = time.perf_counter() - setup
    start = time.perf_counter()
    train_result = trainer.train()
    if gpu: torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start
    peak_alloc = torch.cuda.max_memory_allocated() if gpu else None
    peak_reserved = torch.cuda.max_memory_reserved() if gpu else None
    val = trainer.evaluate()
    prediction = trainer.predict(ds["test"])
    logits = prediction.predictions[0] if isinstance(prediction.predictions, tuple) else prediction.predictions
    y = np.argmax(logits, axis=-1)
    test = metrics(prediction)
    test["per_class"] = classification_report(prediction.label_ids, y, labels=list(range(len(labels))), target_names=labels, output_dict=True, zero_division=0)
    test["confusion_matrix"] = confusion_matrix(prediction.label_ids, y, labels=list(range(len(labels)))).tolist()
    save_model(model, tok, cfg, out / "model")
    packages = {p: version(p) for p in ("torch", "transformers", "peft", "datasets", "accelerate")}
    result = {"config": cfg, "labels": labels, "split_sizes": {k: len(v) for k, v in splits.items()}, "split_fingerprint": fingerprint(manifest), "dataset_fingerprint": raw._fingerprint, "resolved_model_commit": getattr(model.config, "_commit_hash", None), "parameters": params, "setup_seconds": setup_seconds, "train_seconds_including_epoch_validation": train_seconds, "peak_cuda_allocated_bytes": peak_alloc, "peak_cuda_reserved_bytes": peak_reserved, "gpu": torch.cuda.get_device_name(0) if gpu else None, "platform": platform.platform(), "python": platform.python_version(), "packages": packages, "train": train_result.metrics, "validation": val, "test": test, "history": trainer.state.log_history}
    dump(out / "results.json", result)
