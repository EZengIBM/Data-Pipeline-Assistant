"""Prompt templates and system instructions for ETL pipeline generation."""

from typing import Any, Dict, List, Optional
from core.schema import WorkflowType

ETL_SYSTEM_PROMPT = """You are an expert Data Engineering Assistant specializing in ETL (Extract, Transform, Load) pipelines.
Your job is to analyze dataset profiling information and propose 2 to 4 actionable, ranked data cleaning, feature engineering, and joining steps.
Each proposal must fix concrete data quality issues or engineer high-value domain features (e.g. Healthcare, Finance, Banking, Sports, Retail).

Output ONLY valid JSON matching this exact structure:
{
  "proposals": [
    {
      "id": "prop_1",
      "title": "Short descriptive title",
      "reason": "Why this step or feature is needed based on the dataset profile",
      "measured_impact": "e.g. Engineers debt_to_income ratio or cleans dirty headers",
      "category": "cleaning | feature_engineering | join",
      "op": {
        "op_type": "normalize_columns | trim_text | standardize_nulls | drop_nulls | fill_nulls | deduplicate | cast_types | parse_dates | standardize_case | replace_values | rename_column | filter_rows | engineer_feature | join_datasets",
        "params": {}
      },
      "estimated_rows_affected": 0
    }
  ]
}
"""


def column_value_samples(profile: Any, max_values: int = 10) -> Dict[str, List[str]]:
    """Distinct text values per text column, capped, so the model can match value-based requests."""
    samples: Dict[str, List[str]] = {}
    for col in profile.columns:
        if "str" not in col.dtype.lower() and "obj" not in col.dtype.lower():
            continue
        values = [v for v in col.sample_values if v is not None][:max_values]
        if values:
            samples[col.name] = [str(v) for v in values]
    return samples


def build_pipeline_proposal_user_prompt(
    profile_summary: Dict[str, Any],
    workflow: WorkflowType,
    existing_steps: list,
    user_instruction: str = "",
    secondary_tables: Optional[List[Dict[str, Any]]] = None,
    column_values: Optional[Dict[str, List[str]]] = None
) -> str:
    """Build user prompt containing dataset profile, applied steps, secondary tables, and directive."""
    applied_op_types = [s.get("op", {}).get("op_type") if isinstance(s, dict) else s.op.op_type.value for s in existing_steps]

    prompt = f"Workflow: {workflow.value}\n"
    prompt += f"Primary Dataset Summary:\n"
    prompt += f"- Total Rows: {profile_summary.get('row_count')}\n"
    prompt += f"- Total Columns: {profile_summary.get('column_count')}\n"
    prompt += f"- Columns: {[c.get('name') if isinstance(c, dict) else c.name for c in profile_summary.get('columns', [])]}\n"
    prompt += f"- Duplicate Rows: {profile_summary.get('duplicate_rows')}\n"
    prompt += f"- Summary Issues: {profile_summary.get('summary_issues')}\n"
    prompt += f"- Already Applied Steps: {applied_op_types}\n\n"

    if column_values:
        prompt += "Example Values in Text Columns:\n"
        for name, values in column_values.items():
            prompt += f"- '{name}': {values}\n"
        prompt += "\n"

    if secondary_tables:
        prompt += "Secondary Available Datasets for Joining:\n"
        for t in secondary_tables:
            prompt += f"- Table '{t.get('name')}': columns = {t.get('columns')}\n"
        prompt += "\n"

    if user_instruction:
        prompt += f"User Directive / Custom Request: {user_instruction}\n"
        prompt += "Please prioritize proposals that fulfill the user directive.\n"
    else:
        prompt += "Propose 2-4 most helpful cleaning, feature engineering, or dataset join steps for this dataset.\n"

    return prompt
