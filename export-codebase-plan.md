# Plan: Developer Codebase Export for Data Pipelines

## Top-Level Overview
Enable developers and data practitioners to download and interact with the complete codebase of their pipeline. The platform automatically synthesizes clean, standalone, fully runnable Python scripts (`pipeline.py`), interactive Jupyter Notebooks (`pipeline_notebook.ipynb`), SQL migration scripts (`pipeline_sql.sql`), configuration files, and datasets packaged into a ready-to-run ZIP archive (`pipeline_codebase.zip`).

---

## Sub-Tasks

### Sub-Task 1: Code Generation Engine (`core/code_export.py`)
- **Intent**: Build the core code transpilation engine that translates every `TransformOp` and `PipelinePlan` into readable, modular Python, SQL, and Jupyter Notebook code.
- **Expected Outcomes**:
  - `generate_python_script(plan, ...)` creates clean, modular, self-contained Python code with docstrings, type hints, and parameter validation for all 13 `OpType` operations.
  - `generate_jupyter_notebook(plan, ...)` produces a valid `.ipynb` JSON string with markdown narrative cells and code execution blocks.
  - `generate_sql_script(plan, dialect=...)` generates pure SQL transformations (DuckDB / SQLite / PostgreSQL).
  - `build_codebase_zip(...)` packages `pipeline.py`, `notebook.ipynb`, `pipeline_sql.sql`, `requirements.txt`, `README.md`, and raw CSV datasets into an in-memory ZIP archive.
- **Status**: `[x] done`

---

### Sub-Task 2: Stage 5 Developer Codebase Export UI (`app_ui.py`)
- **Intent**: Provide a rich developer interface in Stage 5 for downloading and previewing the generated codebase.
- **Expected Outcomes**:
  - Added a new tab in Stage 5: **`💻 Developer Codebase & Scripts`**.
  - Provided a **1-Click Download Complete Codebase (`.zip`)** button.
  - Provided individual file download buttons for `pipeline.py`, `pipeline_notebook.ipynb`, and `pipeline_sql.sql`.
  - Displayed live syntax-highlighted code viewers (`st.code(..., language="python")`) with copy-to-clipboard support.
- **Status**: `[x] done`

---

### Sub-Task 3: Live Code Inspector in Pipeline Builder (Stage 3)
- **Intent**: Allow developers to inspect the generated Python/SQL code in real-time as they add, edit, reorder, or remove steps in Stage 3.
- **Expected Outcomes**:
  - Developers can expand a "💻 Live Generated Pipeline Code" viewer in Stage 3 to see how their pipeline translates to code before running it.
- **Status**: `[x] done`

---

### Sub-Task 4: Automated Testing & Dynamic Execution Validation (`tests/test_code_export.py`)
- **Intent**: Verify that the generated Python script, Jupyter notebook, and ZIP bundle are valid, and confirm that the generated Python script actually executes and produces correct output when run.
- **Expected Outcomes**:
  - Unit tests covering all transformation operations in Python generation.
  - Dynamic execution test: executes generated Python script on sample data via `exec()` and asserts that the transformed DataFrame matches expected outputs.
  - Validates JSON schema for generated `.ipynb` files.
  - Validates ZIP extraction and structure.
- **Status**: `[x] done`
