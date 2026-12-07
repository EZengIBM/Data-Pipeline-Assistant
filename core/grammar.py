"""Grammar and schema constraints for LLM proposal outputs."""

import json
from typing import Any, Dict

PROPOSAL_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "reason": {"type": "string"},
                    "measured_impact": {"type": "string"},
                    "op": {
                        "type": "object",
                        "properties": {
                            "op_type": {"type": "string"},
                            "params": {"type": "object"}
                        },
                        "required": ["op_type", "params"]
                    },
                    "estimated_rows_affected": {"type": "integer"}
                },
                "required": ["id", "title", "reason", "measured_impact", "op"]
            },
            "minItems": 2,
            "maxItems": 4
        }
    },
    "required": ["proposals"]
}


def get_json_grammar_schema_str() -> str:
    """Return JSON string representation of the proposal schema."""
    return json.dumps(PROPOSAL_SCHEMA, indent=2)
