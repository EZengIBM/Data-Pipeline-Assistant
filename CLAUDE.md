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
```

## Architecture

The app is a five-stage Streamlit wizard in `app_ui.py` (1200+ lines). Each stage is an `elif st.session_state.stage == N` block; `init_session_state()` holds the shared state (raw/profiled DataFrames, secondary tables, the plan, `current_df`). Stage 4 runs the pipeline and Stage 5 shows results and exports.

Data flows through these layers:

1. **Profiling** (`core/profiler.py`): `profile_dataset` turns a DataFrame into a `DatasetProfile` whose `ColumnProfile.issues` are string tags such as `unnormalized_name`, `sentinel_null_values`, `numeric_as_text`, `date_as_text`, `contains_nulls`, `inconsistent_casing`, `leading_trailing_whitespace`. These tags are the contract between profiling and recommendations; add a new tag in both places or it is never offered.

2. **Recommendations** (`llm/`): Each suggestion is a `ProposalCard` wrapping a `TransformOp` (an `OpType` plus a params dict). Three sources feed the UI's three sections (`clean`, `features`, `join`):
   - `llm/candidates.py` builds deterministic, column-specific candidates from the profile and secondary tables.
   - `llm/fallback_engine.py` is the rule-based engine. `LLMClient.generate_categorized_proposals` uses only this path.
   - `LLMClient.start_model_pool` seeds a pool with the two above, then a daemon thread asks the GGUF model for batches (`_run_model_pool` / `_model_round`). Model output goes through `llm/validation.py` (`extract_json_from_llm_response` then `validate_and_sanitize_proposals`, which drops unknown ops and non-existent columns) and is deduplicated by `card_signature` in `merge_into_pool`. Sections are assigned by op type, not by the model's `category`.
   - `generate_custom_tool_proposals` tries the rule splitter first and uses the model only when the prompt names no existing column.

   `LLMClient` loads the model in `__init__` from fixed filenames in `models/` (`gemma-4-E2B-it-Q4_K_M.gguf`, plus `gemma4-e2b-etl-lora*` as the adapter). Any failure silently falls back to rules; `backend_status` records which engine is active, and the UI shows it.

3. **Operations** (`core/ops.py`): `OP_REGISTRY` maps op types to handlers `(df, params, context_tables) -> (df, metrics)`. `apply_op` dispatches to it, and `simulate_step` runs it on the first 10 rows for previews. `generate_sql_for_op` is a separate SQL rendering of the same ops.

4. **Execution** (`core/executor.py`): `PipelineExecutor.execute_stream` applies steps in memory and yields `ExecutionEvent`s for the UI. It stops at the first failed step. On completion, it writes the result to `data/pipelines.db` table `clean_data` (replaced on each run).

5. **Export** (`core/code_export.py`): Turns a `PipelinePlan` into `pipeline.py`, a Jupyter notebook, SQL, and a ZIP bundle. Generation is string-based and separate from `ops.py`, so an op's behavior is defined in more than one place. When you change an op's semantics, check its Python and SQL generators too.

Schemas live in `core/schema.py` (`OpType`, `TransformOp`, `ProposalCard`, `PipelineStep`/`PipelinePlan`, `DatasetProfile`, `ExecutionEvent`). `ELT` is deliberately not a workflow (`WorkflowType` has only `ETL`).

## Model and training state

- The runtime targets Gemma 4 E2B with an ETL LoRA, but `models/` has no Gemma 4 files. It holds Qwen2.5 artifacts (`qwen2.5-1.5b-etl-q4_k_m.gguf`, `qwen2.5-0.5b-instruct-f16.gguf`) and Qwen-based `lora_etl*` adapters, none of which the runtime loads. Until Gemma 4 weights are added, the app runs on the rule-based fallback. Check `LLMClient.backend_status` before assuming model output.
- The corpus and trainer teach single typed JSON targets, but the live UI consumes proposal-array JSON (`{"proposals": [...]}`). The adapter is not a drop-in replacement for the live proposal path.
- Corpus generation uses the Anthropic API only for synthetic data. User datasets are never uploaded. Generated SQL is not executed by the live app.
