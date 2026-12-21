# Research protocol

This is a proposed protocol, not a report of completed experiments. The laboratory compares parameter-efficient adaptation for support-intent routing against full fine-tuning. No performance conclusion follows from the configuration alone.

## Design

- Backbones: Qwen2.5 0.5B and 1.5B sequence classifiers with a newly trained routing head.
- Arms per backbone: full fine-tune, residual bottleneck adapters, LoRA and QLoRA at ranks 4, 8, 16, 32 and 64. The suite contains 24 arms before repetition.
- Hold the dataset revision, normalized-group split, labels, tokenizer, sequence length, seed, batch and evaluation protocol fixed within a comparison. Record all exceptions. Full fine-tuning and PEFT use different learning rates by default; they are not a pure one-variable intervention.
- Pin model and dataset revisions for a study. Use the same split fingerprint across arms and run multiple seeds; report each run and variability rather than selecting only the best seed. The supplied suite is a starting plan, not an optimized or validated benchmark.

## Measurements

- Report test accuracy, macro F1, per-class precision, recall, F1 and support, and the confusion matrix. Macro F1 exposes minority-class behavior that accuracy can conceal.
- Record trainable and total parameter counts, setup time, and synchronized training wall time including epoch validation. Peak CUDA allocated and reserved memory are allocator statistics, not whole-board memory. Record GPU, precision, package versions and competing workloads; use a separate board-level monitor if total VRAM is needed.
- Compare time and memory together with quality; missing measurements are missing, not zero. A QLoRA run requires a supported bitsandbytes and CUDA combination. Failed or out-of-memory runs should be reported, not silently removed.

## Analysis and limitations

- Keep test data untouched during tuning. The deterministic split groups exact normalized instructions to reduce leakage; semantically similar or templated examples can still cross splits. Audit near-duplicates, label noise and distribution shift before interpreting results.
- Repeat seeds and report dispersion. For uncertainty on held-out predictions, use a bootstrap appropriate to the sampling unit; do not treat correlated duplicates as independent. Compare matched conditions and clearly distinguish exploratory findings from preregistered hypotheses.
- Classification head initialization, stochastic training, quantization, batch size, optimizer and precision affect the trade-off. A single consumer GPU and one dataset do not establish generality to other hardware, languages or routing domains.
- Inspect per-class errors and least-supported intents; macro F1 is not a safety guarantee. Evaluate calibration and out-of-distribution behavior separately before deployment.

## Reproducibility record

Retain each config.json, status.json and results.json, model and dataset revisions, split fingerprint, package versions, GPU model and seed. Keep logs from failures and validate checkpoint reload on the target environment. The local desk and plot script use only supplied run records; synthetic UI fixtures are tests, not evidence.
