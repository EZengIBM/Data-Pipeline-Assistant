"""Data models and schemas for the Data Pipeline Assistant."""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class WorkflowType(str, Enum):
    """Supported data-processing mode. ELT is intentionally not an app workflow."""
    ETL = "ETL"


class OpType(str, Enum):
    NORMALIZE_COLUMNS = "normalize_columns"
    TRIM_TEXT = "trim_text"
    STANDARDIZE_NULLS = "standardize_nulls"
    DROP_NULLS = "drop_nulls"
    FILL_NULLS = "fill_nulls"
    DEDUPLICATE = "deduplicate"
    CAST_TYPES = "cast_types"
    PARSE_DATES = "parse_dates"
    STANDARDIZE_CASE = "standardize_case"
    REPLACE_VALUES = "replace_values"
    RENAME_COLUMN = "rename_column"
    FILTER_ROWS = "filter_rows"
    ENGINEER_FEATURE = "engineer_feature"
    JOIN_DATASETS = "join_datasets"
    CUSTOM_SQL = "custom_sql"
    CUSTOM_PYTHON = "custom_python"


class TransformOp(BaseModel):
    op_type: OpType
    params: Dict[str, Any] = Field(default_factory=dict)


class ProposalCard(BaseModel):
    id: str
    title: str
    reason: str
    measured_impact: str
    op: TransformOp
    category: str = "cleaning"  # "cleaning", "feature_engineering", "join"
    estimated_rows_affected: Optional[int] = 0


class PipelineStep(BaseModel):
    id: str
    title: str
    op: TransformOp
    status: str = "pending"  # pending, running, completed, failed, skipped
    reason: Optional[str] = ""
    is_custom: bool = False
    custom_prompt: Optional[str] = None
    error_message: Optional[str] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)


class PipelinePlan(BaseModel):
    name: str = "Data Pipeline"
    workflow: WorkflowType = WorkflowType.ETL
    created_at: str = ""
    steps: List[PipelineStep] = Field(default_factory=list)
    target_table: str = "clean_data"


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    total_count: int
    null_count: int
    null_pct: float
    blank_count: int
    unique_count: int
    sample_values: List[Any] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)


class DatasetProfile(BaseModel):
    name: str = "primary_dataset"
    row_count: int
    column_count: int
    columns: List[ColumnProfile] = Field(default_factory=list)
    duplicate_rows: int = 0
    total_null_cells: int = 0
    summary_issues: List[str] = Field(default_factory=list)
    sample_head_10: List[Dict[str, Any]] = Field(default_factory=list)


class ExecutionEvent(BaseModel):
    step_index: int
    total_steps: int
    step_id: str
    step_title: str
    status: str  # started, progress, success, failed, skipped
    progress_pct: float
    rows_in: int
    rows_out: int
    metrics: Dict[str, Any] = Field(default_factory=dict)
    message: str = ""
    error_details: Optional[str] = None
