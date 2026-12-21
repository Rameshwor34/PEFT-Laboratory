"""Model construction for Qwen routing experiments."""
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

class Bottleneck(nn.Module):
    def __init__(self, width, bottleneck, device, dtype):
        super().__init__()
        self.down = nn.Linear(width, bottleneck, device=device, dtype=dtype)
        self.up = nn.Linear(bottleneck, width, device=device, dtype=dtype)
        self.activation = nn.GELU()
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden):
        return hidden + self.up(self.activation(self.down(hidden)))

def attach_adapters(model, bottleneck):
    """Residual bottlenecks after every decoder block; base stays frozen."""
    for p in model.parameters():
        p.requires_grad = False
    for block in model.model.layers:
        p = next(block.parameters())
        block.add_module("routing_adapter", Bottleneck(model.config.hidden_size, bottleneck, p.device, p.dtype))
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                return (module.routing_adapter(output[0]),) + output[1:]
            return module.routing_adapter(output)
        block.register_forward_hook(hook)
    for p in model.score.parameters():
        p.requires_grad = True
    return model

def build_model(cfg, tokenizer, labels):
    quant = None
    kwargs = {"torch_dtype": torch.bfloat16} if cfg.get("bf16_sgd") else {}
    if cfg["method"] == "qlora":
        if not torch.cuda.is_available():
            raise RuntimeError("QLoRA requires a supported CUDA GPU and bitsandbytes")
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg["precision"]]
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        kwargs.update(quantization_config=quant, device_map={"": 0})
    model = AutoModelForSequenceClassification.from_pretrained(cfg.get("model_source") or cfg["model"], revision=cfg["model_revision"], num_labels=len(labels), id2label={i: x for i, x in enumerate(labels)}, label2id={x: i for i, x in enumerate(labels)}, **kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    if cfg["method"] == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if cfg["method"] in ("lora", "qlora"):
        spec = LoraConfig(task_type=TaskType.SEQ_CLS, r=cfg["rank"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"], target_modules=cfg["target_modules"], modules_to_save=["score"], bias="none")
        model = get_peft_model(model, spec)
    elif cfg["method"] == "adapter":
        model = attach_adapters(model, cfg["bottleneck"])
    return model

def counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_parameters": total, "trainable_parameters": trainable, "trainable_fraction": trainable / total}

def save_model(model, tokenizer, cfg, path):
    path.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(path)
    if cfg["method"] == "adapter":
        state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "routing_adapter" in k or k.startswith("score.")}
        torch.save(state, path / "adapter_state.pt")
    else:
        model.save_pretrained(path, safe_serialization=True)
