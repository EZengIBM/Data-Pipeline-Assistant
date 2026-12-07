# Plan: On-Device Data Pipeline Assistant (Windows CPU)

## Top-Level Overview
Build a standalone, local, on-device Windows application that guides users step-by-step through designing, building, and executing data cleaning and transformation pipelines (ETL & ELT). The system leverages a local quantized Qwen2.5-1.5B (GGUF Q4_K_M) model with task-specific LoRA adapters (ETL vs ELT) running on CPU via `llama-cpp-python`, backed by an intelligent heuristic fallback engine for instant offline operation. The user interface is a streamlined Streamlit web application bound exclusively to `127.0.0.1`, launchable via a simple Windows double-click `start.bat`.

---

## Architecture & Component Breakdown

```
Data Pipeline Assistant/
├── app_ui.py                 # Streamlit UI with 5-stage stepper, proposal cards, preview, executor
├── start.bat                 # Windows double-click launcher (127.0.0.1)
├── requirements.txt          # Pinned, secure dependencies
├── core/
│   ├── __init__.py
│   ├── schema.py             # Data models for PipelineStep, ProposalCard, RunEvent, PipelinePlan
│   ├── profiler.py           # Dataset profiler: nulls, types, anomalies, 10-row preview samples
│   ├── ops.py                # Cleaning & transformation registry (ETL pandas & ELT SQL engines)
│   ├── executor.py           # Generator-based step executor with live events, metrics, error handling
│   └── grammar.py            # JSON schema constraints and structured proposal generation
├── llm/
│   ├── __init__.py
│   ├── client.py             # llama-cpp-python GGUF loader with LoRA switching & background cache
│   ├── prompts.py            # System & task prompts for ETL/ELT pipeline generation
│   ├── validation.py         # LLM response validator and parameter sanitizer
│   └── fallback_engine.py    # Deterministic rule-based proposal engine when weights are unmounted
├── models/                   # Directory placeholder for GGUF base model and LoRA adapter weights
├── data/                     # Local SQLite database and export storage
└── tests/
    ├── __init__.py
    ├── test_profiler.py      # Profiler unit tests
    ├── test_ops.py           # Cleaning operation unit tests
    ├── test_executor.py      # Pipeline execution & error recovery tests
    └── test_llm_validation.py# LLM parsing and schema validation tests
```

---

## Sub-Tasks

### Sub-Task 1: Project Setup, Dependency Configuration, and Batch Launcher
- **Intent**: Establish the environment configuration, secure dependencies, and Windows launcher.
- **Expected Outcomes**:
  - `requirements.txt` with verified, actively maintained packages (`streamlit`, `pandas`, `pydantic`, `duckdb`, `llama-cpp-python`, `pytest`).
  - `start.bat` configured to bind Streamlit securely to `127.0.0.1` on an available port without telemetry or external network calls.
  - Initial directory tree established.
- **Todo List**:
  1. Create `requirements.txt` with security-compliant, modern library versions.
  2. Create `start.bat` with environment activation, safe port binding (`--server.address=127.0.0.1`), and offline flags (`--browser.gatherUsageStats=false`).
  3. Setup directory structure (`core/`, `llm/`, `models/`, `data/`, `tests/`).
- **Relevant Context**: `requirements.txt`, `start.bat`
- **Status**: `[x] done`

---

### Sub-Task 2: Core Schemas and Dataset Profiler (`core/schema.py`, `core/profiler.py`)
- **Intent**: Define immutable data models and dataset profiling engine capable of identifying data quality issues.
- **Expected Outcomes**:
  - Strict Pydantic models for `DatasetProfile`, `ColumnProfile`, `TransformOp`, `ProposalCard`, `PipelineStep`, `PipelinePlan`, and `ExecutionEvent`.
  - Profiler detecting null counts, blank strings, whitespace inconsistencies, mixed types, date formats, casing mismatches, and duplicates.
  - 10-row before/after sample slice extraction.
- **Todo List**:
  1. Implement `core/schema.py` covering all transformation types (normalize_columns, trim_text, standardize_nulls, drop_nulls, fill_nulls, dedupe, cast_types, parse_dates, standardize_case, rename_column, filter_rows, custom_sql, custom_python).
  2. Implement `core/profiler.py` to analyze uploaded CSV/Excel/Parquet files and compute issue metrics and sample slices.
  3. Write unit tests in `tests/test_profiler.py`.
- **Relevant Context**: `core/schema.py`, `core/profiler.py`, `tests/test_profiler.py`
- **Status**: `[x] done`

---

### Sub-Task 3: Transformation Engine and Operation Handlers (`core/ops.py`)
- **Intent**: Implement robust, deterministic cleaning transformations for both in-memory ETL (Pandas/Polars) and database ELT (DuckDB/SQLite SQL).
- **Expected Outcomes**:
  - Modular operation registry supporting dry-run previews on 10 rows and full-table execution.
  - Complete operation suite: column normalization, string trimming, null imputation/dropping, deduplication, type casting, date parsing, case conversion, renaming, and custom filters.
  - Plain-language metrics reporting (e.g., `rows_removed`, `cells_modified`, `columns_renamed`).
- **Todo List**:
  1. Implement `core/ops.py` with operation functions for every cleaning type.
  2. Support both ETL (in-memory transformation) and ELT (SQL generation and execution) modes.
  3. Implement `simulate_step(df, op)` for fast 10-row before/after previews.
  4. Write unit tests in `tests/test_ops.py`.
- **Relevant Context**: `core/ops.py`, `tests/test_ops.py`
- **Status**: `[x] done`

---

### Sub-Task 4: Step Executor and Live Progress Event Generator (`core/executor.py`)
- **Intent**: Build an event-driven pipeline execution engine with step-by-step progress, undo/rollback state, error recovery, and persistence.
- **Expected Outcomes**:
  - `PipelineExecutor` yielding `ExecutionEvent` (status, step_index, total_steps, progress_pct, rows_in, rows_out, metrics, error_details).
  - Safe error trapping with user-friendly diagnostics and options to retry, edit parameters, or skip failed steps.
  - SQLite persistence export and downloadable CSV/Parquet generation.
  - JSON serialization/deserialization for re-running saved pipeline plans.
- **Todo List**:
  1. Implement generator `execute_pipeline(df, plan, db_connection)` in `core/executor.py`.
  2. Implement step history tracking for undo/redo state management.
  3. Implement SQLite table creation and export writers in `core/executor.py`.
  4. Write unit tests in `tests/test_executor.py`.
- **Relevant Context**: `core/executor.py`, `tests/test_executor.py`
- **Status**: `[x] done`

---

### Sub-Task 5: LLM Client, LoRA Adapter Management, and Heuristic Fallback (`llm/`)
- **Intent**: Provide fast local AI suggestions using `llama-cpp-python` with ETL and ELT LoRA adapter switching, cached background generation, and an intelligent deterministic fallback engine.
- **Expected Outcomes**:
  - `LLMClient` that initializes Qwen2.5-1.5B-GGUF with LoRA adapter support.
  - Heuristic fallback engine producing identical structured `ProposalCard` outputs from dataset profile when GGUF files are absent.
  - Proposal generator offering 2-4 actionable options per step with title, rationale, and measured impact.
  - Structured output parsing and parameter validation preventing hallucinated or invalid operations.
- **Todo List**:
  1. Implement `llm/prompts.py` tailored for ETL (in-memory clean/transform) and ELT (extract-load-SQL-transform).
  2. Implement `llm/fallback_engine.py` to deterministically generate ranked proposal cards based on profiler findings.
  3. Implement `llm/validation.py` to validate and sanitize JSON proposal structures.
  4. Implement `llm/client.py` wrapping `llama-cpp-python`, LoRA adapter switching, background task caching, and fallback routing.
  5. Write unit tests in `tests/test_llm_validation.py`.
- **Relevant Context**: `llm/client.py`, `llm/prompts.py`, `llm/validation.py`, `llm/fallback_engine.py`
- **Status**: `[x] done`

---

### Sub-Task 6: Interactive Streamlit UI (`app_ui.py`)
- **Intent**: Assemble the comprehensive user interface delivering the 5-stage guided wizard.
- **Expected Outcomes**:
  - Stage 1: Workflow Selection (ETL vs ELT cards with visual diagrams).
  - Stage 2: Data Ingestion (Upload CSV/Excel/Parquet with profile summary and issue radar).
  - Stage 3: Pipeline Builder (Propose-choose-direct cards, before/after 10-row preview diff, manual step editor with add/edit/reorder/delete/undo).
  - Stage 4: Execution Monitor (Live progress bar, event metrics stream, safe error handler with edit/skip).
  - Stage 5: Done & Export (SQLite table browser, download clean data, export run log, save pipeline plan JSON).
  - Guided vs Auto modes (approve step-by-step or one-click full pipeline approval).
- **Todo List**:
  1. Build multi-stage wizard stepper and session state management in `app_ui.py`.
  2. Render proposal cards with before/after 10-row comparison tables and custom instruction inputs.
  3. Build manual pipeline builder tools (reorder, edit, delete, insert manual step).
  4. Connect live event generator to Streamlit progress indicators and metrics counters.
  5. Provide export tools (SQLite query viewer, CSV/Parquet downloads, JSON plan download/load).
- **Relevant Context**: `app_ui.py`, `core/`, `llm/`
- **Status**: `[x] done`

---

### Sub-Task 7: End-to-End Validation, Test Suite Execution, and Documentation
- **Intent**: Validate end-to-end functionality across sample ETL and ELT datasets, run automated test suites, and write documentation.
- **Expected Outcomes**:
  - All test suites passing with zero errors.
  - Sample messy datasets included for instant user testing.
  - Complete `README.md` with startup instructions, offline verification, and architectural guide.
- **Todo List**:
  1. Create synthetic messy test datasets in `data/sample_dirty_data.csv`.
  2. Run `pytest` across all test files.
  3. Complete `README.md` with setup and user instructions.
- **Relevant Context**: `tests/`, `README.md`, `data/sample_dirty_data.csv`
- **Status**: `[x] done`
