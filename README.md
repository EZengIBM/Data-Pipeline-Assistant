# Data Pipeline Assistant

A local Python/Streamlit application for building and executing **ETL-only** data pipelines. It profiles CSV, JSON, Excel and Parquet inputs, previews transformations, supports feature engineering and optional relational joins, persists results to local SQLite, and exports reusable Python, notebook and SQL artifacts.

The initial foundation-model target is **Google Gemma 4 E2B Instruct** with one ETL LoRA adapter. The deterministic rule engine remains available when model weights or runtime dependencies are not installed. Model files are optional and are not bundled in this repository.

## Features

- Five-stage guided flow: start ETL, ingest/profile, build pipeline, run, export.
- Upload CSV/JSON/Excel/Parquet files or explore generated healthcare, finance, sports and retail samples.
- Cleaning, type conversion, null handling, deduplication, filters, feature engineering and multi-table joins.
- Ten-row before/after preview, streamed execution status, local SQLite persistence.
- Download cleaned CSV/Parquet and export plans, Python scripts, Jupyter notebooks, SQL and ZIP bundles.
- Local inference through llama.cpp when a compatible Gemma GGUF and ETL adapter are installed; deterministic fallback otherwise.

## Quick Start

Needs Python 3.10+ (no GPU, no model download, no API key). The rule-based engine works out of the box.

**Windows:** double-click `start.bat`. It installs the dependencies, starts the app and opens your browser.

**macOS / Linux:** run `./start.sh`.

**Manually (any OS):**
```bash
git clone https://github.com/EZengIBM/Data-Pipeline-Assistant.git
cd Data-Pipeline-Assistant
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app_ui.py
```
Then open http://localhost:8501. Your data stays on your computer.

## Optional: natural-language requests with the local AI model

Without model files, the "Ask for a change" box uses simple rules. With them, it understands free-form requests ("add a column for weight in pounds"). Everything runs locally through llama.cpp.

**Install from a shared folder** (network drive, USB stick, cloud-synced folder, or a web URL):
```bash
python setup_model.py install "D:/shared/gemma-etl"      # or https://example.com/gemma-etl
python setup_model.py status                              # check what is installed
```
It copies the files into `models/`, checks their SHA-256, and unpacks the llama.cpp runtime for your OS. Set the `MODEL_SOURCE` environment variable to skip the argument.

**Create the shared folder** (on a machine that already has the files in `models/`):
```bash
python setup_model.py package "D:/shared/gemma-etl"
```
Run it once on each OS (Windows, macOS, Linux) you want to support; the runtime zips and one manifest accumulate in the same folder.

**By hand**, `models/` needs:

- `gemma-4-E2B-it-Q4_K_M.gguf`: Gemma 4 E2B Instruct, quantized (about 3 GB). Gemma is under Google's license; see `CLAUDE.md` for converting it.
- `gemma4-e2b-etl-lora.gguf`: the ETL adapter (about 47 MB), built with `training/train_lora.py`.
- A llama.cpp `llama-server` in `models/llama-server/` (release b13041 or newer), or `pip install llama-cpp-python`.

The sidebar shows which engine is active. If anything is missing, the app falls back to the rules.

## Verified synthetic corpus (optional)

The corpus generator uses the Anthropic API only for **synthetic** schema/request generation. It never uploads user datasets. Provide `ANTHROPIC_API_KEY` in the environment (or sign in with `ant auth login`), install `requirements-corpus.txt` inside a virtual environment, then run. The teacher model defaults to `claude-opus-5-5`; override it with `--model`. The generator does not read `ANTHROPIC_MODEL`:

```bash
python training/generate_verified_corpus.py --count 100 --output "Training Data"
# Smoke-test one real teacher-generated dataset first:
python training/generate_verified_corpus.py --count 100 --output "Training Data" --limit 1
```

A dataset is kept only if every one of its intents (patch, derive_column, clarification, inspection, refusal) yields the required number of verified examples; otherwise it is marked `failed` in its `validation_report.json` and skipped by the trainer. A derived column must pass SQLGlot parsing and the function allowlist, run in SQLite on the sample without error, pass sanity checks (finite, bounded, not constant), and match the independent unit-conversion calculation.

Each `Training Data/dataset_NNN/` folder contains a sample CSV, schema, requests, independently validated gold targets and a validation report. SQL-derived targets are retained only after SQLGlot parsing, a strict arithmetic syntax/function allowlist, isolated SQLite execution and comparison against an independently computed unit-conversion oracle. Patches are checked against the app operation implementation on synthetic data; generated SQL is not currently routed into or executed by the live app. Failed examples/datasets are reported and excluded. A successful command/API run is required to populate the folders; deterministic test fixtures are not substituted for teacher output.

## Gemma ETL LoRA training

Install a compatible Transformers/PEFT stack (Gemma 4 support requires a recent Transformers build and model access), then:

```bash
python training/train_lora.py --dataset "Training Data" --output_dir models/gemma4-e2b-etl-lora --epochs 1
```

The trainer reads only complete, verified dataset folders, applies Gemma's chat template and masks non-assistant tokens from loss. It dynamically checks projection module suffixes in the loaded checkpoint. Fine-tuning requires appropriate hardware and has not been run as part of setup. `--dry_run` validates dataset shape/config only and does not create model weights. Export dry-run writes only a `dry_run_only` JSON manifest and returns its path; it does not create GGUF weights or prove runtime compatibility.

## Tests

```bash
python -m unittest discover -s tests -v
```

SQLGlot-specific corpus tests are skipped unless `sqlglot` is installed. The full app tests additionally require the runtime dependencies from `requirements.txt`. If a generation run is incomplete, restore package access, install `requirements-corpus.txt`, then rerun the same command; completed folders are validated and resumed.
