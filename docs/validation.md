# Validation record

## Diagnostic smoke - 2026-12-21

- Windows, Python 3.12.10, RTX 5060 Laptop GPU; torch 2.11.0+cu128, transformers 4.57.6, PEFT 0.22.0, datasets 3.6.0 and accelerate 1.16.0.
- Qwen2.5-0.5B loaded from a local directory, Bitext support queries, LoRA rank 4, bf16, one epoch. The group-limited split contained 51 train, 49 validation and 50 test rows.
- Training, evaluation, adapter save and a single prediction after reload completed. The classifier head warning is expected when initializing a sequence classifier from the base model; the saved head is part of the adapter checkpoint.
- This is an integration check, not a comparative result. The tiny subset, single seed and unpinned local snapshot cannot support quality or efficiency claims. No generated run artifacts are published.

- A rank-4 QLoRA bf16 smoke on the same small split also completed training, evaluation, save and one reload prediction using bitsandbytes 0.51.0. This does not establish checkpoint parity or method quality.

## Additional operational checks (2026-12-21)

- Tiny full and bottleneck-adapter runs used a local copy of Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, one epoch, bf16 CUDA and a per-label cap of four. The run artifacts were temporary, not published results.
- On reloading each checkpoint offline, the reconstructed dataset and split fingerprints matched its recorded values, and the confusion matrix over 50 test rows matched the saved matrix. Aggregate equality is not per-example prediction or logit parity, and these small runs do not compare method quality.
- For those 50 rows, the full-run saved tokenizer and original local tokenizer yielded identical truncated input IDs. Loading the saved tokenizer emitted a Transformers regex warning; behavior beyond these rows was not established.

## Remaining validation

- Pin model and dataset revisions; compare paired complete splits across methods and seeds. Record failures and hardware conditions.
- Validate full fine-tuning, bottleneck adapters and the 1.5B model independently. Check checkpoint parity on a held-out batch, not just one successful prediction.
- Report accuracy and macro-F1 alongside training time and peak allocated/reserved CUDA memory, with uncertainty and a clear measurement protocol.
