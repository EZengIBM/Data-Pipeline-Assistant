"""ETL pipeline executor with streamed events and SQLite persistence."""
import gc
import json
import os
import sqlite3
from typing import Any, Dict, Generator, List, Optional, Tuple

import pandas as pd

from core.ops import apply_op
from core.schema import ExecutionEvent, PipelinePlan, PipelineStep


def explain_error_in_plain_language(step: PipelineStep, exc: Exception) -> str:
    """Translate common transformation errors into actionable guidance."""
    msg = str(exc)
    op_type = step.op.op_type.value
    params = step.op.params
    if "KeyError" in type(exc).__name__ or "not found" in msg.lower():
        missing_col = params.get("columns") or params.get("column") or "a column"
        return f"The step tried to access column '{missing_col}' which does not exist in the current dataset. You can edit this step to select an existing column, or skip it."
    if "could not convert" in msg.lower() or "invalid literal" in msg.lower():
        return "Type conversion failed because some values could not be cast with the current format. Consider cleaning text or standardizing nulls first, or skip this step."
    if "syntax error" in msg.lower():
        return "There is a syntax error in the custom expression. Please check the expression and try again."
    return f"Operation '{op_type}' encountered an issue: {msg}. You can adjust its settings or skip this step."


class PipelineExecutor:
    """Executes ETL PipelinePlans step-by-step, emitting progress events."""

    def __init__(self, db_path: str = "data/pipelines.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.history: List[pd.DataFrame] = []

    def execute_stream(
        self,
        df_initial: pd.DataFrame,
        plan: PipelinePlan,
        context_tables: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Generator[Tuple[pd.DataFrame, ExecutionEvent], None, Tuple[pd.DataFrame, bool]]:
        """Execute the in-memory ETL plan and persist its final output."""
        return (yield from self.execute_etl_stream(df_initial, plan, context_tables))

    def execute_etl_stream(
        self,
        df_initial: pd.DataFrame,
        plan: PipelinePlan,
        context_tables: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Generator[Tuple[pd.DataFrame, ExecutionEvent], None, Tuple[pd.DataFrame, bool]]:
        """Apply transformations in memory, yielding started/success/failed events."""
        current_df = df_initial.copy()
        self.history = [current_df.copy()]
        total_steps = len(plan.steps)
        all_succeeded = True
        if total_steps == 0:
            event = ExecutionEvent(
                step_index=0, total_steps=0, step_id="none", step_title="Empty Plan",
                status="success", progress_pct=100.0, rows_in=len(current_df), rows_out=len(current_df),
                metrics={}, message="No steps to execute.",
            )
            yield current_df, event
            self.save_to_sqlite(current_df)
            return current_df, True

        for idx, step in enumerate(plan.steps):
            if step.status == "skipped":
                event = ExecutionEvent(
                    step_index=idx, total_steps=total_steps, step_id=step.id, step_title=step.title,
                    status="skipped", progress_pct=((idx + 1) / total_steps) * 100,
                    rows_in=len(current_df), rows_out=len(current_df), metrics={},
                    message=f"Step '{step.title}' was skipped.",
                )
                yield current_df, event
                continue

            step.status = "running"
            yield current_df, ExecutionEvent(
                step_index=idx, total_steps=total_steps, step_id=step.id, step_title=step.title,
                status="started", progress_pct=(idx / total_steps) * 100,
                rows_in=len(current_df), rows_out=len(current_df), metrics={},
                message=f"Executing: {step.title}...",
            )
            rows_in = len(current_df)
            try:
                next_df, metrics = apply_op(current_df, step.op, context_tables)
                rows_out = len(next_df)
                step.status = "completed"
                step.metrics = metrics
                step.error_message = None
                current_df = next_df
                self.history.append(current_df.copy())
                yield current_df, ExecutionEvent(
                    step_index=idx, total_steps=total_steps, step_id=step.id, step_title=step.title,
                    status="success", progress_pct=((idx + 1) / total_steps) * 100,
                    rows_in=rows_in, rows_out=rows_out, metrics=metrics,
                    message=f"Completed: {step.title} (in: {rows_in}, out: {rows_out})",
                )
            except Exception as exc:
                step.status = "failed"
                plain_error = explain_error_in_plain_language(step, exc)
                step.error_message = plain_error
                all_succeeded = False
                yield current_df, ExecutionEvent(
                    step_index=idx, total_steps=total_steps, step_id=step.id, step_title=step.title,
                    status="failed", progress_pct=((idx + 1) / total_steps) * 100,
                    rows_in=rows_in, rows_out=rows_in, metrics={}, message=f"Failed: {step.title}",
                    error_details=plain_error,
                )
                break

        self.save_to_sqlite(current_df, table_name="clean_data")
        return current_df, all_succeeded

    def save_to_sqlite(self, df: pd.DataFrame, table_name: str = "clean_data") -> int:
        """Persist a DataFrame to a safely named local SQLite table."""
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        safe_table_name = "".join(c if c.isalnum() or c == "_" else "_" for c in table_name) or "clean_data"
        conn = sqlite3.connect(self.db_path)
        try:
            df.to_sql(safe_table_name, conn, if_exists="replace", index=False)
        finally:
            conn.close()
            gc.collect()
        return len(df)

    def read_from_sqlite(self, table_name: str = "clean_data", limit: Optional[int] = None) -> pd.DataFrame:
        """Read a local SQLite table."""
        safe_table_name = "".join(c if c.isalnum() or c == "_" else "_" for c in table_name)
        conn = sqlite3.connect(self.db_path)
        try:
            query = f"SELECT * FROM {safe_table_name}"
            if limit is not None and limit > 0:
                query += f" LIMIT {int(limit)}"
            result = pd.read_sql_query(query, conn)
        finally:
            conn.close()
            gc.collect()
        return result

    def export_dataset(self, df: pd.DataFrame, output_path: str, format: str = "csv") -> str:
        """Export a result as CSV or Parquet."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        if format.lower() == "parquet":
            df.to_parquet(output_path, index=False)
        else:
            df.to_csv(output_path, index=False)
        return output_path


def save_pipeline_plan_json(plan: PipelinePlan, filepath: str) -> str:
    """Serialize a pipeline plan to JSON."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as handle:
        json.dump(plan.model_dump(), handle, indent=2)
    return filepath


def load_pipeline_plan_json(filepath: str) -> PipelinePlan:
    """Load a serialized pipeline plan."""
    with open(filepath, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return PipelinePlan(**data)
