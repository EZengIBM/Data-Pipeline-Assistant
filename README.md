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
# Add themed datasets (101 and up) without touching existing folders; themes cycle through
# missing values, deduplication, structural fixes, validation, encoding, units/currency and features:
python training/generate_verified_corpus.py --pack 150 --output "Training Data"
```

### Held-out test set and scoring

```bash
# 50 test datasets in their own folder ("Testing Data/test_001..."), never read by the trainer:
python training/generate_verified_corpus.py --test-set 50 --model claude-advantage-assist
# Score the model in models/ on them (also: --engine rules, or --engine app = model then rules):
python training/score_model.py
```

Test tables use a different seed and id range from every training table (a test checks that none is identical), and each test dataset asks the teacher for one writing style the training prompts never request (terse chat, polite questions, typos, loose column names, ...), so the score measures generalisation, not memorised phrasing. The scorer sends each request with the app's own prompt, validates the reply with the app's `parse_action`, and judges it by its result on the saved sample: a patch is correct if it produces the same table as the gold patch, a derived column if its values match. It prints accuracy by intent, theme and style plus a confusion table, and writes every answer to `Testing Data/score_<engine>.json`.

The pack's patch targets are re-computed with plain pandas as an independent check (rows removed by `drop_nulls`/`deduplicate`/numeric filters, dates parsed with the stated format, cells replaced), and each derived column is compared with a value computed from the parameters its request states (a cap, a rate, band cut-points). Out of scope because the app has no such operation: IQR/z-score outliers, scaling, one-step one-hot, group-by aggregation, joins in the model path, train/test split, near-duplicate matching.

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
