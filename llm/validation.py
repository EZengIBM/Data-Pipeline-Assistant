"""Validation and sanitization for LLM-generated pipeline proposals."""

import json
import re
import uuid
from typing import Any, Dict, List, Optional
from core.schema import DatasetProfile, OpType, ProposalCard, TransformOp


def extract_json_from_llm_response(text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON object from LLM response text, handling code blocks or raw JSON."""
    if not text:
        return None

    # Try regex match for ```json ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    candidate = match.group(1) if match else text

    # Try direct parse
    try:
        data = json.loads(candidate.strip())
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    # Try finding first { and last }
    first_brace = candidate.find("{")
    last_brace = candidate.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        try:
            data = json.loads(candidate[first_brace : last_brace + 1])
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    return None


def validate_and_sanitize_proposals(
    raw_data: Dict[str, Any],
    profile: Optional[DatasetProfile] = None
) -> List[ProposalCard]:
    """Validate JSON data and convert to verified ProposalCard objects."""
    if not isinstance(raw_data, dict):
        return []

    proposals_list = raw_data.get("proposals")
    if not isinstance(proposals_list, list):
        return []

    valid_col_names = {c.name for c in profile.columns} if profile else set()
    verified_proposals: List[ProposalCard] = []

    for item in proposals_list:
        if not isinstance(item, dict):
            continue

        prop_id = f"prop_{uuid.uuid4().hex[:8]}"
        title = str(item.get("title", "Proposed Cleaning Step"))
        reason = str(item.get("reason", "Improves dataset quality"))
        impact = str(item.get("measured_impact", "Standardizes data"))
        category = str(item.get("category", "cleaning"))
        op_dict = item.get("op")

        if not isinstance(op_dict, dict):
            continue

        raw_op_type = str(op_dict.get("op_type", "")).lower().strip()
        params = op_dict.get("params", {})
        if not isinstance(params, dict):
            params = {}

        # Match to valid OpType
        matched_op_type = None
        for member in OpType:
            if member.value == raw_op_type or member.name.lower() == raw_op_type:
                matched_op_type = member
                break

        if not matched_op_type:
            continue

        # Sanitize columns in params if profile is present and not a join/feature create
        if profile and valid_col_names and matched_op_type not in (OpType.JOIN_DATASETS, OpType.ENGINEER_FEATURE):
            if "columns" in params and isinstance(params["columns"], list):
                params["columns"] = [c for c in params["columns"] if c in valid_col_names]
            if "column" in params and params["column"] not in valid_col_names:
                params.pop("column", None)

        try:
            op_obj = TransformOp(op_type=matched_op_type, params=params)
            card = ProposalCard(
                id=prop_id,
                title=title,
                reason=reason,
                measured_impact=impact,
                category=category,
                op=op_obj,
                estimated_rows_affected=int(item.get("estimated_rows_affected", 0))
            )
            verified_proposals.append(card)
        except Exception:
            continue

    return verified_proposals
