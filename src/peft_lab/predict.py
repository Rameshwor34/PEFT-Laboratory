"""Load a completed run and route a single query."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
from peft import PeftModel
from .modeling import attach_adapters

def load(run_dir):
    root = Path(run_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    labels = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    path = root / "model"
    tok = AutoTokenizer.from_pretrained(path)
    if cfg["method"] == "full":
        model = AutoModelForSequenceClassification.from_pretrained(path)
    else:
        kwargs = {}
        if cfg["method"] == "qlora":
            if not torch.cuda.is_available():
                raise RuntimeError("QLoRA inference requires supported CUDA")
            dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg["precision"]]
            kwargs = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype), "device_map": {"": 0}}
        model = AutoModelForSequenceClassification.from_pretrained(cfg.get("model_source") or cfg["model"], revision=cfg["model_revision"], num_labels=len(labels), id2label={i: x for i, x in enumerate(labels)}, label2id={x: i for i, x in enumerate(labels)}, **kwargs)
        model.config.pad_token_id = tok.pad_token_id
        if cfg["method"] == "adapter":
            attach_adapters(model, cfg["bottleneck"])
            state = torch.load(path / "adapter_state.pt", map_location="cpu", weights_only=True)
            expected = {k for k in model.state_dict() if "routing_adapter" in k or k.startswith("score.")}
            if set(state) != expected:
                raise ValueError("Adapter checkpoint keys do not match model")
            model.load_state_dict(state, strict=False)
        else:
            model = PeftModel.from_pretrained(model, path)
    if cfg["method"] != "qlora":
        model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    return model, tok, labels, cfg

def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("text")
    args = p.parse_args()
    model, tok, labels, cfg = load(args.run_dir)
    batch = tok(args.text, truncation=True, max_length=cfg["max_length"], return_tensors="pt")
    batch = {k: v.to(next(model.parameters()).device) for k, v in batch.items()}
    with torch.inference_mode():
        probs = torch.softmax(model(**batch).logits.float(), dim=-1)[0].cpu().tolist()
    order = sorted(range(len(labels)), key=lambda i: probs[i], reverse=True)
    print(json.dumps({"label": labels[order[0]], "scores": {labels[i]: probs[i] for i in order}}, indent=2))

if __name__ == "__main__":
    main()
