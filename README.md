# anyvision

An interactive CLI & orchestrator for pulling, verifying, and running **Hugging Face image-classification models** locally.

`anyvision` uses a **hybrid architecture**:
* **Rust CLI & Orchestrator (`src/`)**: Instant startup, two-parallel-lines REPL (`reedline`), slash-command autocomplete, local registry reading, and progress/table rendering.
* **Python ML Worker (`python/anyvision_core/`)**: Persistent `stdin`/`stdout` NDJSON worker powered by `transformers`, `torch`, `huggingface_hub`, and `pillow`—keeping loaded models warm in VRAM or RAM across inference calls.

---

## Features

* **`/pull <HF_MODEL>`** — Pings Hugging Face Hub to verify weights and image-classification config (`id2label`), estimates VRAM for `fp16` / `bf16` / `fp32`, downloads the model, and registers it in `~/.anyvision/models.json`.
* **`/load <model_name> [--dtype fp16|bf16|fp32]`** — Estimates model VRAM, compares against free GPU VRAM (`torch.cuda.mem_get_info()`), loads onto **CUDA** if it fits or falls back to **CPU RAM**, and runs a synthetic dummy-image smoke test before marking the model ready.
* **`/hit <file_or_dir> [--n 5] [--compact] [--recursive|-r] [--json [out.json]]`** —
  * **Single image**: Prints top-`n` predictions (Rank, Class ID, Label, Probability, Confidence bar).
  * **Directory batch**: Scans files (optionally `--recursive`), runs batched inference (`BATCH_SIZE = 16`), skips corrupted or unsupported files with warnings without crashing, and supports `--compact` for a single summary table.
  * **`--json`**: Exports results to `anyvision_hit_<timestamp>.json` or a custom file path.
* **`/list`** — Instantly lists locally pulled models from `~/.anyvision/models.json` without starting the Python worker.
* **`/delete <model_name>`** — Unloads the model if active, removes its cached Hugging Face weights from disk, and removes it from `~/.anyvision/models.json`.
* **`/doctor`**, **`/status`**, **`/unload`**, **`/help`**, **`/quit`** — Inspect Python/ML packages & GPU health, active model state, free VRAM, or exit cleanly.

---

## Architecture

```text
┌─────────────────────────────┐      NDJSON (stdin / stdout)      ┌──────────────────────────────┐
│   anyvision (Rust binary)   │ ◄───────────────────────────────► │  anyvision-core (Python)     │
│                             │  cmd: inspect/pull/load/hit/...   │                              │
│ • Two-line REPL & history   │  evt: progress / ok / error       │ • huggingface_hub API        │
│ • Tab command completion    │                                   │ • AutoModelForImageClass...  │
│ • Instant /list & tables    │                                   │ • VRAM check & GPU/RAM load  │
│ • Worker lifecycle mgmt     │                                   │ • Smoke test & batching      │
└─────────────────────────────┘                                   └──────────────────────────────┘
```

---

## Setup

### Prerequisites
* **Rust** (`rustc` / `cargo`)
* **Python 3.10–3.13** (recommended via [`uv`](https://docs.astral.sh/uv/))

### Install

```bash
git clone https://github.com/parameters-tools/anyvision.git
cd anyvision

# 1. Create Python virtual environment and install anyvision-core
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ./python

# 2. Build & install the global Rust CLI
cargo install --path .
```

*(Alternatively, set `ANYVISION_PYTHON=/path/to/python` if using an external environment with `anyvision-core` installed.)*

---

## Quickstart

```bash
cargo run
```

Inside the `anyvision` prompt:

```text
/pull google/vit-base-patch16-224
/load vit-base-patch16-224
/hit ./sample.jpg --n 5
/hit ./images_folder --n 3 --json results.json
/list
/status
/unload
/quit
```

---

## Development

Run Rust unit tests:

```bash
cargo test
```
