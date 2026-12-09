# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Install the app dependencies (Windows, from the repo root):
```cmd
python -m pip install -r requirements.txt
```

Run the app. `start.bat` also runs `setup_streamlit.py`, installs missing deps, frees port 8501, and opens the browser:
```cmd
python -m streamlit run app_ui.py --server.address=localhost --server.port=8501
```

Run all tests (stdlib `unittest`; the suite is written with `unittest.TestCase`, not pytest-specific features):
```cmd
python -m unittest discover -s tests -v
```

Run one test module or one test:
```cmd
python -m unittest tests.test_pool
python -m unittest tests.test_pool.TestPoolHelpers.test_signature_ignores_title_and_param_order
```
Run these from the repo root so `core` and `llm` import.

SQLGlot-specific corpus tests skip unless `sqlglot` is installed. Full app tests need `requirements.txt`. No linter or formatter is configured.

Optional training pipeline (needs network and the extra requirements files; do not run the paid/API steps casually):
```bash
python training/generate_verified_corpus.py --count 100 --output "Training Data"   # billed API calls; teacher defaults to claude-opus-5-5 (--model to override); add --limit 1 to smoke-test
python training/train_lora.py --dataset "Training Data" --output_dir models/gemma4-e2b-etl-lora --epochs 1   # add --dry_run to validate only
python training/generate_verified_corpus.py --test-set 50 --model claude-advantage-assist   # held-out set -> "Testing Data/test_NNN" (billed)
python training/generate_verified_corpus.py --typing-pack 60                      # data-type validation datasets -> dataset_251+ (billed); retrain afterwards
python training/generate_verified_corpus.py --typing-test-set 12 --model claude-advantage-assist   # held-out typing set -> "Testing Data/test_051+" (billed)
python training/score_model.py [--engine model|base|rules|app]   # score on "Testing Data"; report -> Testing Data/score_<engine>.json
```

Training with tracking and recovery (12 GB GPU; uses `.venv-train`): `training/run_with_retries.sh --output_dir models/lora-v2 --epochs 2 --eval_steps 250 --save_steps 250` resumes from the newest checkpoint if the process dies. `train_lora.py` holds out 4% of the training datasets for validation (never "Testing Data"), logs loss and token accuracy for train and validation to `<output_dir>/metrics.jsonl`, and the training step scores only the answer tokens' logits (same loss, about 1.5 GB less memory). `python training/plot_training.py --metrics models/lora-v2/metrics.jsonl` writes `plots/training_curves.png` and, when `Testing Data/score_base.json` and `score_model.json` exist, `plots/test_comparison.png`. For scoring, a Vulkan build of llama.cpp in `models/llama-server-gpu/` (set `LLAMA_SERVER_BIN`) is about 10x faster than the CPU build. `--engine base` scores the GGUF without the LoRA. Last result on the 1,068-request test set: base 1.8%, fine-tuned 94.6%.

## Architecture

The app is a five-stage Streamlit wizard in `app_ui.py` (1200+ lines). Each stage is an `elif st.session_state.stage == N` block; `init_session_state()` holds the shared state (raw/profiled DataFrames, secondary tables, the plan, `current_df`). Stage 4 runs the pipeline and Stage 5 shows results and exports.

Data flows through these layers:

1. **Profiling** (`core/profiler.py`): `profile_dataset` turns a DataFrame into a `DatasetProfile` whose `ColumnProfile.issues` are string tags such as `unnormalized_name`, `sentinel_null_values`, `numeric_as_text`, `date_as_text`, `contains_nulls`, `inconsistent_casing`, `leading_trailing_whitespace`. These tags are the contract between profiling and recommendations; add a new tag in both places or it is never offered.

2. **Recommendations** (`llm/`): Each suggestion is a `ProposalCard` wrapping a `TransformOp` (an `OpType` plus a params dict). Three sources feed the UI's three sections (`clean`, `features`, `join`):
   - `llm/candidates.py` builds deterministic, column-specific candidates from the profile and secondary tables.
   - Pools and caches are keyed by `profile_fingerprint` (column names, types, issues, counts), never by shape alone: two 520-row samples must not share recommendations. `reset_dataset_state()` in `app_ui.py` clears the plan, requests and shown cards when a new primary dataset is loaded, and stage 3 also re-checks the fingerprint. In the pool, rule-engine feature ideas (BMI, order value, ...) are seeded before generic per-column ones, and generic pairwise products come last.
   - `llm/fallback_engine.py` is the rule-based engine. `LLMClient.generate_categorized_proposals` uses only this path.
   - `LLMClient.start_model_pool` seeds a pool with the two above, then a daemon thread asks the GGUF model for batches (`_run_model_pool` / `_model_round`). Model output goes through `llm/validation.py` (`extract_json_from_llm_response` then `validate_and_sanitize_proposals`, which drops unknown ops and non-existent columns) and is deduplicated by `card_signature` in `merge_into_pool`. Sections are assigned by op type, not by the model's `category`.
   - `generate_custom_tool_proposals` tries the rule splitter first and uses the model only when the prompt names no existing column.
   - `resolve_custom_request` (`app_ui.py`) is what the custom-request box calls. With a model loaded it first calls `LLMClient.generate_action`, which uses `llm/action_adapter.py`: the prompt is built in the exact training format (no `intent` field; `ACTION_SYSTEM_PROMPT` must stay identical to `training/train_lora.py`, a test checks), and the reply is one typed action (`patch`, `derive_column`, `inspection`, `clarification`, `refusal`) validated against the DataFrame and dry-run before it becomes a card. Clarification, refusal and inspection render as notices with no pipeline buttons. Invalid replies, or no model, fall back to the rule path.

   `LLMClient` loads the model in `__init__` from fixed filenames in `models/` (`gemma-4-E2B-it-Q4_K_M.gguf`, plus `gemma4-e2b-etl-lora*` as the adapter). Any failure silently falls back to rules; `backend_status` records which engine is active, and the UI shows it.

3. **Operations** (`core/ops.py`): `OP_REGISTRY` maps op types to handlers `(df, params, context_tables) -> (df, metrics)`. `apply_op` dispatches to it, and `simulate_step` runs it on the first 10 rows for previews. `generate_sql_for_op` is a separate SQL rendering of the same ops.

4. **Execution** (`core/executor.py`): `PipelineExecutor.execute_stream` applies steps in memory and yields `ExecutionEvent`s for the UI. It stops at the first failed step. On completion, it writes the result to `data/pipelines.db` table `clean_data` (replaced on each run).

5. **Export** (`core/code_export.py`): Turns a `PipelinePlan` into `pipeline.py`, a Jupyter notebook, SQL, and a ZIP bundle. Generation is string-based and separate from `ops.py`, so an op's behavior is defined in more than one place. When you change an op's semantics, check its Python and SQL generators too.

`engineer_feature` with `expression_type: "formula"` runs a free-form arithmetic expression (the model's `derive_column`). `core/formula.py` validates it against an allowlisted grammar (columns, numbers, `+ - * / %`, comparisons, `ROUND ABS COALESCE NULLIF IIF POWER`) and evaluates it with stdlib `sqlite3`; integer columns are cast to float first. It exists in four places that must agree: `core/ops.py`, `generate_sql_for_op`, and the Python and SQL generators in `core/code_export.py`. `core/units.py` is a table of unit conversions (mass, length, temperature, volume, time, speed, area); `llm/action_adapter.py` calls `verify_conversion` on every `derive_column` formula and either confirms the constant, replaces a near-miss with the exact one, or leaves unrelated formulas alone. Uploads accept CSV, JSON/JSONL (nested objects flattened to dotted columns), Excel and Parquet via `load_dataset_from_file`.

Schemas live in `core/schema.py` (`OpType`, `TransformOp`, `ProposalCard`, `PipelineStep`/`PipelinePlan`, `DatasetProfile`, `ExecutionEvent`). `ELT` is deliberately not a workflow (`WorkflowType` has only `ETL`).

## Model and training state

- The runtime targets Gemma 4 E2B with an ETL LoRA. `models/` now holds `gemma-4-E2B-it-Q4_K_M.gguf` (base converted from `google/gemma-4-E2B-it` and quantized with llama.cpp b13041) and `gemma4-e2b-etl-lora.gguf` (the trained adapter converted with `convert_lora_to_gguf.py`), plus the PEFT adapter folder `gemma4-e2b-etl-lora/`. Older Qwen artifacts may remain; the runtime ignores them. `models/` is gitignored.
- Backend: `llama-cpp-python` is used if importable. It has no wheels for Python 3.14 and needs a C++ toolchain, so otherwise `llm/server_backend.py` starts llama.cpp's prebuilt `llama-server` from `models/llama-server/` (or `$LLAMA_SERVER_BIN`) once per process, with one slot and a 2048-token context, and `LLMClient.model` becomes a thin client for it. `backend_status` says which one is active.
- While the ETL LoRA is loaded, `LLMClient._proposal_model` is None: the older proposal-array prompts (pool, categorized, single custom proposal) stay on the rule engine because the LoRA only knows typed actions. The model is used through `generate_action`.
- Rebuilding the GGUFs: `convert_hf_to_gguf.py <hf snapshot> --outtype bf16`, then `llama-quantize ... Q4_K_M`; `convert_lora_to_gguf.py --base <hf snapshot> --outtype f16 models/gemma4-e2b-etl-lora`. Use the llama.cpp release matching the `llama-server` binary.
- The corpus and trainer teach single typed JSON targets; `llm/action_adapter.py` bridges them to the UI's cards for the custom-request box only. The background proposal pool still expects proposal-array JSON (`{"proposals": [...]}`), which this adapter does not produce.
- Corpus coverage is narrow: `derive_column` examples are unit conversions only, and `patch` in datasets 1-100 covers trim, nulls, case, rename, replace, cast and filter. It has no `drop_nulls` or `fill_nulls`, so a model trained on those alone invents an op (`remove_rows`) for "remove rows where X is empty". The validator, trainer and `llm/action_adapter.py` now accept `drop_nulls`, `fill_nulls` and `filter_rows` with `is_null`/`is_not_null` (placeholder text such as N/A counts as missing), The themed pack `python training/generate_verified_corpus.py --pack N` writes datasets 101+ (cycling through missing, dedup, structural, validation, encoding, units, features) next to the existing folders; it covers deduplicate, parse_dates with an explicit format, replace_values, numeric filters, cap/range/band/label/flag derive columns, currency and feature formulas, each checked by an independent pandas oracle. Billed calls; retrain afterwards. `build_synthetic_dataset(i)` must stay byte-identical for `with_gaps=False`, since datasets 1-100 were built from it; pack datasets use their own builder `build_pack_dataset`. The test split (`test_dataset`, `TEST_SEED`, `TEST_FIRST`, `TEST_STYLES`) must never be written into or read from `Training Data`; `generate_corpus(test_split=True)` refuses that folder. Load test samples with `score_model.load_sample` (`keep_default_na=False`): plain `pd.read_csv` turns the literal text "N/A" into a missing value and changes what patches do. The typing pack (`--typing-pack N`, datasets 251+, `build_typing_dataset`, theme `typing`) teaches data-type validation: columns typed as text with unit labels or `$1,234.50` (`110 kg` -> 110.0), whole numbers stored as decimals or integers, and "verify that X is all floats". Its patch is always one `cast_types`; the validator (`_check_typing_cast`) compares the result with the numbers the table was built from, not with `core.ops`. A verification request about columns that already have the asked-for type is answered with `inspection` `describe` (no column), which lists every column's type; ambiguous ones ("fix the data types") are clarifications. `cast_types` keeps the one number in a cell and drops other text; cells with no number or several numbers (`5-10`) become empty, and `int` rounds fractions (counted in `cells_rounded_to_whole_numbers`). The typing test split is `test_051+` (`typing_test_dataset`, own summary `test_typing_summary.json`); the themed test split stays `test_001`-`test_050`. Not covered (not in the app): outlier IQR/z-score, scaling, one-step one-hot, group-by aggregation, joins in the model path, train/test split, near-duplicates. Training on a GPU uses `.venv-train` (CUDA torch) and needs `USE_HUB_KERNELS=0` so transformers does not fetch remote kernels.
- Corpus generation uses the Anthropic API only for synthetic data. User datasets are never uploaded. Generated SQL is not executed by the live app.
