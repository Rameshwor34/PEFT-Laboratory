# A2 PEFT Laboratory

[**Open website**](https://rameshwor34.github.io/PEFT-Laboratory/) · [Research & protocol](https://rameshwor34.github.io/PEFT-Laboratory/research.html)

![Experimental workflow: data, adaptation and measurement](assets/workflow.svg)


Support-query routing experiments comparing full fine-tuning, LoRA, QLoRA and residual bottleneck adapters on Qwen2.5-0.5B and 1.5B. The suite sweeps ranks 4, 8, 16, 32 and 64 for both low-rank methods.

**Status: research prototype.** Twelve dependency-free tests passed locally. One tiny Qwen2.5-0.5B rank-4 LoRA bf16 CUDA smoke completed (51 train, 49 validation, 50 test rows). This checks a single path, not comparative performance. A saved adapter was reloaded for one prediction. A tiny rank-4 QLoRA smoke and one reload prediction also completed on the same subset. Full and adapter arms remain unvalidated. No accuracy, time or VRAM results are claimed. Run a smoke experiment and review before relying on this code.

See [validation record](docs/validation.md) for scope and remaining checks.

## Design

The default Bitext customer-support dataset uses instruction as query and category as label. Identical normalized queries stay together; conflicting labels fail. Groups are stratified by category into approximately 80/10/10 train/validation/test with a deterministic seed and hashed manifest. Fractions refer to unique groups, not necessarily rows.

Full training updates all weights. LoRA updates q_proj and v_proj plus a sequence classification head. QLoRA uses NF4 double quantization with the same targets and head. This targeted variant is not an exact reproduction of all-linear QLoRA. Alpha is twice rank in the suite. The custom adapter arm freezes the base and adds residual GELU bottlenecks after each decoder block plus a trainable head; the up projection starts at zero.

The same seed, length, batch and precision are used across arms. Full training has a smaller starting learning rate. These are starting points, not tuned optima. Tune on validation only and record changes. Suite test scores are exploratory; reserve an untouched external holdout for final selection.

## Setup and usage

Python 3.10+ is required. Create an isolated environment, then install an official PyTorch build matching your GPU using https://pytorch.org/get-started/locally/. Install this package with the quant and dev extras from the Python package index. Model and dataset downloads require network and storage.

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -e ".[quant,dev]"
    python -m unittest discover -s tests -v
    peft-lab suite configs/a2-suite.yaml --dry-run
    peft-lab run configs/smoke.yaml
    peft-lab suite configs/a2-suite.yaml
    peft-lab collect runs comparison.csv
    python -m peft_lab.predict runs/<run-id> "Where is my order?"

The smoke config uses one epoch and at most four normalized query groups per category in each split, selected after splitting. Duplicate rows within a selected group stay together. This is a functional check, not a benchmark; omit limit_per_label for full-dataset experiments. QLoRA requires a supported CUDA device and bitsandbytes build. BF16 needs hardware support; use fp32 on CPU or fp16 on supported CUDA. Full fine-tuning and 1.5B arms may exceed 8 GB. Reduce microbatch/length or use larger hardware, recording all deviations. A suite is expensive; inspect the dry run first.

## Outputs and interpretation

Each run gets a unique directory under runs: config.json, status.json, labels.json, hashed split_manifest.json, results.json and model/. Failed runs record an error and traceback. The suite uses separate processes and continues after failures; collect includes only completed results. Full checkpoints use Hugging Face serialization; PEFT checkpoints store adapters and head; the custom checkpoint stores bottlenecks and head. Non-full arms need the original base for reload. Treat checkpoints as trusted inputs only.

Results include accuracy, macro F1, per-class report, confusion matrix, trainable/total counts, package versions, dataset and split fingerprints, requested revisions, resolved model commit if available, device, setup and training time and CUDA peak allocated/reserved bytes. Training time includes epoch validation but excludes dataset loading, final test and saving. CUDA peaks begin before model construction and end after training. They are PyTorch allocator figures, not total board memory or other processes. Packed quantized parameter counts need care. CPU memory is not measured. Hardware, precision, length, batch, cache and competing processes affect comparisons.

Defaults use mutable main revisions. Replace model_revision and dataset_revision with immutable upstream commits for publishable work; save environment lockfiles, source commit and hardware/driver details. Compare matching split fingerprints and conditions. Repeat across seeds, report variability and uncertainty, and tune on validation. Scores are not calibrated confidence. Near-duplicates beyond exact normalized text may leak; consider semantic deduplication and deployment-shift evaluation.

## Layout and references

src/peft_lab contains configuration, split, modeling, runner, inference and CLI. configs contains the single-run and 24-arm suite. tests cover split and validation only, not third-party training.

- Dataset: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
- LoRA: https://arxiv.org/abs/2106.09685
- QLoRA: https://arxiv.org/abs/2305.14314
- PEFT: https://huggingface.co/docs/peft
- Models: https://huggingface.co/Qwen/Qwen2.5-0.5B and https://huggingface.co/Qwen/Qwen2.5-1.5B

Dataset and model licenses and governance remain with their providers.

Author: Rameshwor Poudel

## Measured figures

After collecting completed runs, install the plot extra and render observed trade-offs:

    python -m pip install -e ".[plot]"
    python scripts/plot_results.py comparison.csv --out figures/tradeoffs

The script writes SVG and PNG, separating model, split fingerprint and GPU. Each point is one run; rank labels apply to LoRA and QLoRA. Empty CUDA panels indicate missing measurements, not zero use. Matching split alone does not ensure comparable precision, revisions or training conditions; inspect each config. Repeat seeds and report uncertainty before drawing conclusions. No sample metrics are shipped as evidence.

## Research desk

Open dashboard/index.html in a modern browser; no server or UI build step is needed. Use Open comparison CSV to load the output of peft-lab collect locally. Filter by model or method and inspect macro F1, training time and peak CUDA reserved memory. The browser does not upload the file. Empty values are not measurements.

Compare runs only when data split, model revision, precision and training conditions match. The dashboard is an explorer, not a statistical analysis or a substitute for repeated seeds. CSV loading and filtering were checked with a temporary synthetic fixture; it is not evidence of performance.

## Core checks

GitHub Actions runs dependency-free split and configuration tests on Python 3.10-3.12, compiles Python sources, and checks the dashboard JavaScript syntax. These checks do not train a model or validate GPU and checkpoint behavior.

For the proposed design, measurement definitions and interpretation limits, see [Research protocol](docs/research-protocol.md).

## Static showcase

Open `index.html` locally, or serve this repository root with any static host. For GitHub Pages, select the `main` branch and `/ (root)` in Settings > Pages; no build step, secrets, or backend are required. The research desk at `dashboard/index.html` reads a chosen CSV in the browser and does not upload it. The rank explorer is an analytic illustration for one square projection, not an empirical result or VRAM estimate. Only publish measured artifacts after validating their provenance.

## Local model source

An optional YAML `model_source` may point to an existing local snapshot directory. The `model` identifier remains the declared base model; the tool does not verify that local weights match it. A Hub revision does not pin local files. Record the snapshot hash separately, preserve the directory for reload, and review paths before sharing run artifacts.
