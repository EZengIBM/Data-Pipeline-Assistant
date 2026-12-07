"""Deterministic heuristic fallback engine for instant offline proposal generation."""

import re
import uuid
from typing import Any, Dict, List, Optional
import pandas as pd

from core.schema import (
    DatasetProfile,
    OpType,
    PipelineStep,
    ProposalCard,
    TransformOp,
    WorkflowType
)


# 'Remove the rows that have no value in a column' is destructive, so it is recognised by a removal verb plus a
# missing-value word ('remove all entries with an empty/null Unit Price'), not by one fixed phrase.
_DROP_VERB = re.compile(r"\b(?:remove|drop|delete|discard|exclude|eliminate|omit|get rid of|filter out|throw out)\b", re.IGNORECASE)
_MISSING_WORD = re.compile(r"\b(?:empty|null|nulls|blank|blanks|nan|missing|incomplete)\b", re.IGNORECASE)
_LACKING = re.compile(r"\bwithout\b|\bwith no\b|\b(?:has|have|having) no\b|\blacking\b", re.IGNORECASE)
# 'Remove empty spaces' is a trim request, not a row removal
_WHITESPACE_WORD = re.compile(r"\b(?:spaces?|whitespace|padding|characters?)\b", re.IGNORECASE)
_LEGACY_DROP = re.compile(r"drop null|remove null|delete missing|drop missing|filter null|remove incomplete", re.IGNORECASE)
# Words that make a request a calculation; only these may fall through to the default ratio card
_CALC_CUE = re.compile(
    r"\b(?:ratio|rate|per|divid\w*|division|proportion|percent\w*|share|fraction|calculate|compute|derive|feature|metric|new column)\b",
    re.IGNORECASE,
)


def wants_row_removal(text: str) -> bool:
    """True when the request is to delete rows that have no value, e.g. 'remove all entries with an empty/null X'."""
    if _LEGACY_DROP.search(text):
        return True
    if _WHITESPACE_WORD.search(text) or not _DROP_VERB.search(text):
        return False
    return bool(_MISSING_WORD.search(text) or _LACKING.search(text))


def mentioned_columns(profile: DatasetProfile, text: str) -> List[str]:
    """Columns whose every word appears in the text, e.g. 'Unit Price ($)' <- 'unit price'."""
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    found = []
    for c in profile.columns:
        c_words = re.findall(r"[a-z0-9]+", c.name.lower())
        if c_words and all(w in words for w in c_words):
            found.append(c.name)
    return found


class FallbackEngine:
    """Generates ranked proposal cards deterministically based on dataset profiling and domain rules."""

    @staticmethod
    def generate_categorized_proposals(
        profile: DatasetProfile,
        workflow: WorkflowType,
        applied_steps: List[PipelineStep],
        user_instruction: Optional[str] = None,
        secondary_tables: Optional[Dict[str, DatasetProfile]] = None,
        limit: int = 4
    ) -> Dict[str, List[ProposalCard]]:
        """
        Generate 3-4 recommendations for each of the 3 sections:
        1. Clean: Data cleaning and standardization
        2. Features: Domain feature engineering and calculated metrics
        3. Join: Multi-table relational joins
        """
        applied_ops = {s.op.op_type for s in applied_steps}
        col_names_lower = {c.name.lower(): c.name for c in profile.columns}

        clean_cards: List[ProposalCard] = []
        feature_cards: List[ProposalCard] = []
        join_cards: List[ProposalCard] = []

        # =====================================================================
        # SECTION 1: CLEANING RECOMMENDATIONS (3-4 Options)
        # =====================================================================
        # 1. Column header normalization
        unnorm_cols = [c.name for c in profile.columns if "unnormalized_name" in c.issues]
        if unnorm_cols:
            clean_cards.append(ProposalCard(
                id=f"prop_clean_norm_{uuid.uuid4().hex[:6]}",
                title="Normalize Column Headers to snake_case",
                reason=f"Detected {len(unnorm_cols)} column(s) with spaces, symbols, or irregular casing (e.g., '{unnorm_cols[0]}').",
                measured_impact=f"Standardizes {len(unnorm_cols)} column header(s) for SQL & script safety",
                category="cleaning",
                op=TransformOp(op_type=OpType.NORMALIZE_COLUMNS, params={}),
                estimated_rows_affected=profile.row_count
            ))

        # 2. Duplicate rows removal
        if profile.duplicate_rows > 0:
            clean_cards.append(ProposalCard(
                id=f"prop_clean_dedup_{uuid.uuid4().hex[:6]}",
                title="Deduplicate & Remove Exact Duplicate Rows",
                reason=f"Found {profile.duplicate_rows} duplicate record(s) ({profile.duplicate_rows / max(profile.row_count, 1):.1%}) causing data skew.",
                measured_impact=f"Eliminates {profile.duplicate_rows} redundant duplicate row(s)",
                category="cleaning",
                op=TransformOp(op_type=OpType.DEDUPLICATE, params={}),
                estimated_rows_affected=profile.duplicate_rows
            ))

        # 3. Sentinel null conversion & whitespace trimming
        sentinel_cols = [c.name for c in profile.columns if "sentinel_null_values" in c.issues]
        if sentinel_cols:
            clean_cards.append(ProposalCard(
                id=f"prop_clean_nulls_{uuid.uuid4().hex[:6]}",
                title="Convert Text Sentinels ('N/A', '-', 'None') to NaN",
                reason=f"Found string placeholders in {len(sentinel_cols)} column(s) like {sentinel_cols[:2]}.",
                measured_impact=f"Standardizes placeholder strings into true missing values",
                category="cleaning",
                op=TransformOp(op_type=OpType.STANDARDIZE_NULLS, params={"columns": sentinel_cols}),
                estimated_rows_affected=profile.total_null_cells
            ))

        ws_cols = [c.name for c in profile.columns if "leading_trailing_whitespace" in c.issues]
        if ws_cols and len(clean_cards) < 4:
            clean_cards.append(ProposalCard(
                id=f"prop_clean_trim_{uuid.uuid4().hex[:6]}",
                title=f"Trim Untrimmed Whitespace ({ws_cols[0]})",
                reason=f"Leading/trailing spaces detected in {len(ws_cols)} text column(s) interfere with string joins.",
                measured_impact=f"Trims spaces from {len(ws_cols)} text column(s)",
                category="cleaning",
                op=TransformOp(op_type=OpType.TRIM_TEXT, params={"columns": ws_cols}),
                estimated_rows_affected=profile.row_count
            ))

        # 4. Dates & Type Casting
        date_cols = [c.name for c in profile.columns if "date_as_text" in c.issues]
        if date_cols and len(clean_cards) < 4:
            clean_cards.append(ProposalCard(
                id=f"prop_clean_dates_{uuid.uuid4().hex[:6]}",
                title=f"Parse & Format Dates into ISO-8601 ({date_cols[0]})",
                reason=f"Standardizes unparsed date strings in '{date_cols[0]}' to consistent 'YYYY-MM-DD' format.",
                measured_impact=f"Normalizes dates for time-series aggregation",
                category="cleaning",
                op=TransformOp(op_type=OpType.PARSE_DATES, params={"columns": date_cols, "output_format": "%Y-%m-%d"}),
                estimated_rows_affected=profile.row_count
            ))

        num_cols = [c.name for c in profile.columns if "numeric_as_text" in c.issues]
        if num_cols and len(clean_cards) < 4:
            casts = {c: "float" for c in num_cols}
            clean_cards.append(ProposalCard(
                id=f"prop_clean_cast_{uuid.uuid4().hex[:6]}",
                title=f"Cast Currency / Text to Floats ({num_cols[0]})",
                reason=f"Column '{num_cols[0]}' contains numeric/currency values formatted as text.",
                measured_impact=f"Casts {len(num_cols)} column(s) to numerical floats for math operations",
                category="cleaning",
                op=TransformOp(op_type=OpType.CAST_TYPES, params={"casts": casts}),
                estimated_rows_affected=profile.row_count
            ))

        # If still under 3, add null imputation options
        if len(clean_cards) < 4:
            clean_cards.append(ProposalCard(
                id=f"prop_clean_impute_{uuid.uuid4().hex[:6]}",
                title="Impute Missing Numeric Values with Column Median",
                reason="Replaces empty and missing numerical values with median to ensure complete downstream analytics.",
                measured_impact="Fills remaining missing numerical cells",
                category="cleaning",
                op=TransformOp(op_type=OpType.FILL_NULLS, params={"strategy": "median"}),
                estimated_rows_affected=profile.total_null_cells
            ))

        # =====================================================================
        # SECTION 2: FEATURE ENGINEERING RECOMMENDATIONS (3-4 Options)
        # =====================================================================
        # Healthcare features
        if any("weight" in k for k in col_names_lower) and any("height" in k for k in col_names_lower):
            w_col = [col_names_lower[k] for k in col_names_lower if "weight" in k][0]
            h_col = [col_names_lower[k] for k in col_names_lower if "height" in k][0]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_bmi_{uuid.uuid4().hex[:6]}",
                title=f"Compute Body Mass Index (BMI Index)",
                reason=f"Calculates standard clinical BMI ratio from '{w_col}' and '{h_col}'.",
                measured_impact="Adds new clinical metric column 'bmi_index'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": "bmi_index", "expression_type": "ratio", "source_columns": [w_col, h_col]}
                ),
                estimated_rows_affected=profile.row_count
            ))

        if any("systolic" in k for k in col_names_lower) and any("diastolic" in k for k in col_names_lower):
            sys_col = [col_names_lower[k] for k in col_names_lower if "systolic" in k][0]
            dia_col = [col_names_lower[k] for k in col_names_lower if "diastolic" in k][0]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_pulse_{uuid.uuid4().hex[:6]}",
                title="Calculate Pulse Pressure (Systolic - Diastolic BP)",
                reason=f"Computes arterial stiffness metric by subtracting '{dia_col}' from '{sys_col}'.",
                measured_impact="Adds cardiovascular indicator 'pulse_pressure_diff'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": "pulse_pressure_diff", "expression_type": "difference", "source_columns": [sys_col, dia_col]}
                ),
                estimated_rows_affected=profile.row_count
            ))
            feature_cards.append(ProposalCard(
                id=f"prop_feat_htn_{uuid.uuid4().hex[:6]}",
                title="Categorize Hypertension Risk (Systolic >= 130)",
                reason=f"Bins patients into 'Stage-1/2 HTN' vs 'Normal' based on blood pressure threshold.",
                measured_impact="Adds categorical risk flag 'hypertension_risk_tier'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": "hypertension_risk_tier", "expression_type": "bucket", "source_columns": [sys_col], "threshold": 130, "low_label": "Normal", "high_label": "High Stage HTN"}
                ),
                estimated_rows_affected=profile.row_count
            ))

        if any("admission" in k or "date" in k for k in col_names_lower) and len(feature_cards) < 4:
            d_col = [col_names_lower[k] for k in col_names_lower if "admission" in k or "date" in k][0]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_days_{uuid.uuid4().hex[:6]}",
                title=f"Days since '{d_col}'",
                reason=f"Age of each record measured from '{d_col}'.",
                measured_impact="New recency column in days",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": f"days_since_{d_col}".lower().replace(" ", "_"),
                            "expression_type": "date_diff", "source_columns": [d_col]}
                ),
                estimated_rows_affected=profile.row_count
            ))

        # Finance & Banking features
        if any("debt" in k for k in col_names_lower) and any("income" in k for k in col_names_lower):
            d_col = [col_names_lower[k] for k in col_names_lower if "debt" in k][0]
            i_col = [col_names_lower[k] for k in col_names_lower if "income" in k][0]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_dti_{uuid.uuid4().hex[:6]}",
                title="Engineer Debt-to-Income (DTI) Ratio",
                reason=f"Calculates DTI ratio from '{d_col}' and '{i_col}', the standard underwriting benchmark.",
                measured_impact="Adds credit risk ratio 'debt_to_income_ratio'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": "debt_to_income_ratio", "expression_type": "ratio", "source_columns": [d_col, i_col]}
                ),
                estimated_rows_affected=profile.row_count
            ))

        if any("balance" in k for k in col_names_lower) and any("limit" in k for k in col_names_lower):
            bal_col = [col_names_lower[k] for k in col_names_lower if "balance" in k][0]
            lim_col = [col_names_lower[k] for k in col_names_lower if "limit" in k][0]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_util_{uuid.uuid4().hex[:6]}",
                title="Calculate Revolving Credit Utilization Ratio",
                reason=f"Measures percentage of credit used from '{bal_col}' and '{lim_col}'.",
                measured_impact="Adds credit utilization ratio 'credit_utilization_ratio'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": "credit_utilization_ratio", "expression_type": "ratio", "source_columns": [bal_col, lim_col]}
                ),
                estimated_rows_affected=profile.row_count
            ))
            feature_cards.append(ProposalCard(
                id=f"prop_feat_avail_{uuid.uuid4().hex[:6]}",
                title="Compute Available Remaining Credit (Limit - Balance)",
                reason=f"Calculates remaining liquidity buffer from '{lim_col}' and '{bal_col}'.",
                measured_impact="Adds financial capacity metric 'available_credit_remaining'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": "available_credit_remaining", "expression_type": "difference", "source_columns": [lim_col, bal_col]}
                ),
                estimated_rows_affected=profile.row_count
            ))

        if any("income" in k for k in col_names_lower) and len(feature_cards) < 4:
            inc_col = [col_names_lower[k] for k in col_names_lower if "income" in k][0]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_inctier_{uuid.uuid4().hex[:6]}",
                title="Segment Customer Income Tier (>= $10,000/mo)",
                reason=f"Categorizes accounts into 'High Net Worth' vs 'Standard' based on monthly income.",
                measured_impact="Adds customer segmentation feature 'income_tier_segment'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": "income_tier_segment", "expression_type": "bucket", "source_columns": [inc_col], "threshold": 10000, "low_label": "Standard", "high_label": "High Tier"}
                ),
                estimated_rows_affected=profile.row_count
            ))

        # Sports Analytics features
        if any("points" in k or "pts" in k for k in col_names_lower) and any("minute" in k or "min" in k for k in col_names_lower):
            p_col = [col_names_lower[k] for k in col_names_lower if "points" in k or "pts" in k][0]
            m_col = [col_names_lower[k] for k in col_names_lower if "minute" in k or "min" in k][0]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_sc_rate_{uuid.uuid4().hex[:6]}",
                title="Calculate Scoring Rate (Points per Minute)",
                reason=f"Computes per-minute scoring efficiency from '{p_col}' and '{m_col}'.",
                measured_impact="Adds scoring rate efficiency 'points_per_minute'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": "points_per_minute", "expression_type": "ratio", "source_columns": [p_col, m_col]}
                ),
                estimated_rows_affected=profile.row_count
            ))

        if any("field goals made" in k or "fgm" in k for k in col_names_lower) and any("attempted" in k or "fga" in k for k in col_names_lower):
            fgm_col = [col_names_lower[k] for k in col_names_lower if "field goals made" in k or "fgm" in k][0]
            fga_col = [col_names_lower[k] for k in col_names_lower if "attempted" in k or "fga" in k][0]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_fg_pct_{uuid.uuid4().hex[:6]}",
                title="Compute Field Goal Percentage (FGM / FGA)",
                reason=f"Calculates overall shooting accuracy from '{fgm_col}' and '{fga_col}'.",
                measured_impact="Adds shooting metric 'field_goal_percentage'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": "field_goal_percentage", "expression_type": "ratio", "source_columns": [fgm_col, fga_col]}
                ),
                estimated_rows_affected=profile.row_count
            ))

        if any("points" in k or "pts" in k for k in col_names_lower) and len(feature_cards) < 4:
            p_col = [col_names_lower[k] for k in col_names_lower if "points" in k or "pts" in k][0]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_star_{uuid.uuid4().hex[:6]}",
                title="Classify 2000+ Point Elite Scorers",
                reason=f"Bins players into 'All-Star Scorer' vs 'Core Player' based on season total points.",
                measured_impact="Adds player tier flag 'scorer_tier'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": "scorer_tier", "expression_type": "bucket", "source_columns": [p_col], "threshold": 2000, "low_label": "Core Player", "high_label": "All-Star Scorer"}
                ),
                estimated_rows_affected=profile.row_count
            ))

        # E-Commerce features
        if any("price" in k or "spend" in k for k in col_names_lower) and any("qty" in k or "quantity" in k for k in col_names_lower):
            pr_col = [col_names_lower[k] for k in col_names_lower if "price" in k or "spend" in k][0]
            qt_col = [col_names_lower[k] for k in col_names_lower if "qty" in k or "quantity" in k][0]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_totval_{uuid.uuid4().hex[:6]}",
                title="Calculate Total Order Value (Unit Price * Quantity)",
                reason=f"Multiplies '{pr_col}' by '{qt_col}' to calculate gross order transaction value.",
                measured_impact="Adds gross revenue metric 'total_order_value'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": "total_order_value", "expression_type": "product", "source_columns": [pr_col, qt_col]}
                ),
                estimated_rows_affected=profile.row_count
            ))
            feature_cards.append(ProposalCard(
                id=f"prop_feat_prem_{uuid.uuid4().hex[:6]}",
                title="Flag Premium High-Ticket Orders (Price >= $100)",
                reason=f"Categorizes orders with unit price >= $100 into premium ticket segment.",
                measured_impact="Adds order tier indicator 'premium_order_flag'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": "premium_order_flag", "expression_type": "bucket", "source_columns": [pr_col], "threshold": 100, "low_label": "Standard", "high_label": "Premium"}
                ),
                estimated_rows_affected=profile.row_count
            ))

        # Generic feature fallbacks to ensure 3-4 options on any dataset
        all_col_names = [c.name for c in profile.columns]
        num_candidates = [
            c.name for c in profile.columns
            if "numeric" in c.issues or "float" in c.dtype or "int" in c.dtype or "price" in c.name.lower() or "amount" in c.name.lower() or "score" in c.name.lower() or "id" in c.name.lower()
        ]

        if len(feature_cards) < 3 and len(num_candidates) >= 2:
            c1, c2 = num_candidates[0], num_candidates[1]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_gen_{uuid.uuid4().hex[:6]}",
                title=f"Calculate Ratio Metric ({c1} per {c2})",
                reason=f"Calculates normalized comparative ratio between '{c1}' and '{c2}'.",
                measured_impact=f"Adds calculated metric '{c1}_to_{c2}_ratio'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": f"{c1}_to_{c2}_ratio", "expression_type": "ratio", "source_columns": [c1, c2]}
                ),
                estimated_rows_affected=profile.row_count
            ))

        if len(feature_cards) < 3 and num_candidates:
            tgt_num = num_candidates[0]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_bkt_{uuid.uuid4().hex[:6]}",
                title=f"Segment Value Tier Bucket ({tgt_num})",
                reason=f"Categorizes records into 'High Tier' vs 'Standard' based on '{tgt_num}'.",
                measured_impact=f"Adds categorical segmentation '{tgt_num}_tier'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": f"{tgt_num}_tier", "expression_type": "bucket", "source_columns": [tgt_num], "threshold": 50, "low_label": "Standard", "high_label": "High Tier"}
                ),
                estimated_rows_affected=profile.row_count
            ))

        if len(feature_cards) < 3 and len(all_col_names) >= 2:
            c_a, c_b = all_col_names[0], all_col_names[1]
            feature_cards.append(ProposalCard(
                id=f"prop_feat_comb_{uuid.uuid4().hex[:6]}",
                title=f"Combine Composite Identifier ({c_a} + {c_b})",
                reason=f"Creates unified compound key label from '{c_a}' and '{c_b}'.",
                measured_impact=f"Adds composite identifier '{c_a}_{c_b}_composite'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": f"{c_a}_{c_b}_composite", "expression_type": "combine_text", "source_columns": [c_a, c_b], "separator": " - "}
                ),
                estimated_rows_affected=profile.row_count
            ))

        # =====================================================================
        # SECTION 3: MULTI-TABLE JOIN RECOMMENDATIONS (3-4 Options)
        # =====================================================================
        if secondary_tables:
            for sec_name, sec_profile in secondary_tables.items():
                sec_cols_lower = {c.name.lower(): c.name for c in sec_profile.columns}
                common_keys = set(col_names_lower.keys()).intersection(set(sec_cols_lower.keys()))
                id_candidates = [k for k in common_keys if "id" in k or "key" in k or "code" in k or "no" in k or "num" in k or "acct" in k]
                join_key = id_candidates[0] if id_candidates else (list(common_keys)[0] if common_keys else None)

                if join_key:
                    orig_left = col_names_lower[join_key]
                    orig_right = sec_cols_lower[join_key]
                    clean_table_title = sec_name.replace("_", " ").title()
                    join_cards.append(ProposalCard(
                        id=f"prop_join_{uuid.uuid4().hex[:6]}",
                        title=f"Join Table: '{clean_table_title}' (on {orig_left})",
                        reason=f"Relational match found on primary key '{orig_left}'. Table '{sec_name}' contains {sec_profile.row_count} records.",
                        measured_impact=f"Enriches dataset with {sec_profile.column_count} columns from '{sec_name}'",
                        category="join",
                        op=TransformOp(
                            op_type=OpType.JOIN_DATASETS,
                            params={
                                "right_table_name": sec_name,
                                "left_on": [orig_left],
                                "right_on": [orig_right],
                                "how": "left"
                            }
                        ),
                        estimated_rows_affected=profile.row_count
                    ))

        # Pad join options only when real secondary tables exist; with none, there is nothing to join
        if secondary_tables and len(join_cards) < 3:
            first_id_col = [c.name for c in profile.columns if "id" in c.name.lower() or "no" in c.name.lower() or "num" in c.name.lower()]
            k_name = first_id_col[0] if first_id_col else profile.columns[0].name
            generic_joins = [
                ("reference_metadata", "Reference Metadata Table", "Enriches with metadata classifications"),
                ("regional_geography", "Regional Geography Table", "Adds postal and regional mapping"),
                ("audit_logs", "Audit & Compliance Table", "Adds historical validation flags")
            ]
            for g_name, g_title, g_desc in generic_joins:
                if len(join_cards) >= 4:
                    break
                join_cards.append(ProposalCard(
                    id=f"prop_join_{uuid.uuid4().hex[:6]}",
                    title=f"Join Table: '{g_title}' (on {k_name})",
                    reason=f"{g_desc} by matching on '{k_name}'.",
                    measured_impact=f"Adds relational features from '{g_name}'",
                    category="join",
                    op=TransformOp(
                        op_type=OpType.JOIN_DATASETS,
                        params={
                            "right_table_name": g_name,
                            "left_on": [k_name],
                            "right_on": [k_name],
                            "how": "left"
                        }
                    ),
                    estimated_rows_affected=profile.row_count
                ))

        return {
            "clean": clean_cards[:4],
            "features": feature_cards[:4],
            "join": join_cards[:4]
        }

    @staticmethod
    def _drop_missing_card(profile: DatasetProfile, request: str, targets: List[str]) -> ProposalCard:
        """A drop_nulls card for the rows that have no value in `targets` (every column with gaps when none is named)."""
        cols = [c for c in profile.columns if c.name in targets]
        names = ", ".join(targets[:3]) if targets else "any column"
        # 'all rows' is English for 'every row', not the pandas how='all'; that needs 'all columns are empty'
        how = "all" if len(targets) > 1 and re.search(r"\b(?:all|every|each)\s+(?:of\s+)?(?:the\s+)?(?:columns?|fields?)\b", request, re.IGNORECASE) else "any"
        empty_cells = sum(c.null_count for c in cols)
        reason = f"Synthesized from custom prompt: '{request}'. Drops rows where {names} is empty."
        if any("sentinel_null_values" in c.issues or "numeric_as_text" in c.issues for c in cols):
            reason += (" Only truly empty cells count; placeholders such as N/A or '-' stay until they are converted to "
                       "missing, so add that step (or the number cast) before this one.")
        return ProposalCard(
            id=f"custom_tool_{uuid.uuid4().hex[:6]}",
            title=f"Remove Rows Without {names}",
            reason=reason,
            measured_impact=f"Removes rows with an empty value in {names}" + (f" (about {empty_cells} in this data)" if cols else ""),
            category="cleaning",
            op=TransformOp(op_type=OpType.DROP_NULLS, params={"columns": targets, "how": how}),
            estimated_rows_affected=min(profile.row_count, empty_cells) if cols else profile.total_null_cells
        )

    @staticmethod
    def synthesize_custom_proposal(
        profile: DatasetProfile,
        user_prompt: str,
        secondary_tables: Optional[Dict[str, DatasetProfile]] = None,
        workflow: WorkflowType = WorkflowType.ETL
    ) -> Optional[ProposalCard]:
        """
        Synthesize a targeted custom ProposalCard directly from user natural language prompt.
        Returns None when the request matches nothing, so the caller can say so instead of showing an unrelated card.
        """
        prompt_lower = user_prompt.lower().strip()
        col_map = {c.name.lower(): c.name for c in profile.columns}
        card_id = f"custom_tool_{uuid.uuid4().hex[:6]}"

        # Identify mentioned columns
        matched_cols = [c_orig for c_low, c_orig in col_map.items() if c_low in prompt_lower or any(word in c_low for word in prompt_lower.split() if len(word) > 3)]

        # 0. DROP_NULLS. Checked first because it deletes data, and because the keyword blocks below would read a word
        # inside a column name ('Order Date', 'Title') as the action. Columns must be named in full when possible: the
        # loose word match in matched_cols can pull in unrelated columns, and each one widens what gets deleted.
        if wants_row_removal(user_prompt):
            targets = mentioned_columns(profile, user_prompt) or matched_cols or [c.name for c in profile.columns if c.null_count > 0]
            return FallbackEngine._drop_missing_card(profile, user_prompt, targets)

        # 1. STANDARDIZE_CASE
        if any(w in prompt_lower for w in ["upper", "uppercase", "lower", "lowercase", "title", "titlecase", "capitalize"]):
            # "First letter ... upper, rest lower" describes title case, even though it contains the words 'upper' and 'lower'
            if any(w in prompt_lower for w in ["title", "capitaliz", "first letter", "first char", "initial"]):
                target_case = "title"
            elif "upper" in prompt_lower:
                target_case = "upper"
            elif "lower" in prompt_lower:
                target_case = "lower"
            else:
                target_case = "title"
            target_cols = matched_cols if matched_cols else [c.name for c in profile.columns if "name" in c.name.lower() or "city" in c.name.lower() or "status" in c.name.lower() or "str" in c.dtype.lower()][:2]
            return ProposalCard(
                id=card_id,
                title=f"Standardize Case to {target_case.upper()} ({', '.join(target_cols[:2])})",
                reason=f"Synthesized from custom prompt: '{user_prompt}'. Converts specified text columns to {target_case}case.",
                measured_impact=f"Formats {len(target_cols)} text column(s) to uniform {target_case}case",
                category="cleaning",
                op=TransformOp(op_type=OpType.STANDARDIZE_CASE, params={"columns": target_cols, "case": target_case}),
                estimated_rows_affected=profile.row_count
            )

        # 2. TRIM_TEXT / WHITESPACE
        if any(w in prompt_lower for w in ["trim", "strip", "space", "whitespace", "leading", "trailing"]):
            target_cols = matched_cols if matched_cols else [c.name for c in profile.columns if "str" in c.dtype.lower() or "obj" in c.dtype.lower()]
            return ProposalCard(
                id=card_id,
                title=f"Trim Whitespace from Text Columns ({len(target_cols)} cols)",
                reason=f"Synthesized from custom prompt: '{user_prompt}'. Strips leading/trailing spaces.",
                measured_impact="Cleans accidental leading/trailing spaces across text attributes",
                category="cleaning",
                op=TransformOp(op_type=OpType.TRIM_TEXT, params={"columns": target_cols}),
                estimated_rows_affected=profile.row_count
            )

        # 3. NORMALIZE_COLUMNS
        if any(w in prompt_lower for w in ["header", "column name", "snake_case", "normalize columns", "rename"]):
            return ProposalCard(
                id=card_id,
                title="Normalize Column Headers to Clean snake_case",
                reason=f"Synthesized from custom prompt: '{user_prompt}'. Renames headers into sanitized snake_case identifier format.",
                measured_impact="Cleans headers for programmatic and SQL compatibility",
                category="cleaning",
                op=TransformOp(op_type=OpType.NORMALIZE_COLUMNS, params={}),
                estimated_rows_affected=profile.row_count
            )

        # 4. DEDUPLICATE
        if any(w in prompt_lower for w in ["dedup", "duplicate", "distinct", "unique rows", "remove dup"]):
            return ProposalCard(
                id=card_id,
                title="Deduplicate & Remove Duplicate Records",
                reason=f"Synthesized from custom prompt: '{user_prompt}'. Removes identical repeated records.",
                measured_impact=f"Filters out duplicate records to prevent skewed metrics",
                category="cleaning",
                op=TransformOp(op_type=OpType.DEDUPLICATE, params={}),
                estimated_rows_affected=profile.duplicate_rows or 1
            )

        # 5. PARSE_DATES
        if any(w in prompt_lower for w in ["date", "time", "timestamp", "calendar", "day", "iso"]):
            target_cols = matched_cols if matched_cols else [c.name for c in profile.columns if "date" in c.name.lower() or "time" in c.name.lower()]
            if not target_cols and profile.columns:
                target_cols = [profile.columns[0].name]
            return ProposalCard(
                id=card_id,
                title=f"Standardize & Parse Dates to ISO-8601 ({target_cols[0]})",
                reason=f"Synthesized from custom prompt: '{user_prompt}'. Parses varied date strings to standard 'YYYY-MM-DD'.",
                measured_impact=f"Normalizes dates in {len(target_cols)} column(s)",
                category="cleaning",
                op=TransformOp(op_type=OpType.PARSE_DATES, params={"columns": target_cols, "output_format": "%Y-%m-%d"}),
                estimated_rows_affected=profile.row_count
            )

        # 6. CAST_TYPES / CURRENCY
        if any(w in prompt_lower for w in ["cast", "convert type", "currency", "dollar", "$", "symbol", "float", "numeric", "number", "integer", "int"]):
            target_cols = matched_cols if matched_cols else [c.name for c in profile.columns if "amount" in c.name.lower() or "price" in c.name.lower() or "score" in c.name.lower() or "salary" in c.name.lower()]
            t_type = "int" if "int" in prompt_lower else "float"
            casts = {c: t_type for c in (target_cols if target_cols else [profile.columns[0].name])}
            return ProposalCard(
                id=card_id,
                title=f"Cast Columns to Numeric ({', '.join(list(casts.keys())[:2])})",
                reason=f"Synthesized from custom prompt: '{user_prompt}'. Strips symbols and converts to {t_type}.",
                measured_impact=f"Enables math calculations on {len(casts)} column(s)",
                category="cleaning",
                op=TransformOp(op_type=OpType.CAST_TYPES, params={"casts": casts}),
                estimated_rows_affected=profile.row_count
            )

        # (DROP_NULLS is handled first, above.)

        # 8. FILL_NULLS / IMPUTE
        if any(w in prompt_lower for w in ["fill null", "impute", "mean", "median", "mode", "zero", "fill missing"]):
            strat = "median" if "median" in prompt_lower else ("mean" if "mean" in prompt_lower else ("mode" if "mode" in prompt_lower else "value"))
            target_cols = matched_cols if matched_cols else [c.name for c in profile.columns if c.null_count > 0]
            params = {"columns": target_cols, "strategy": strat}
            if strat == "value":
                params["value"] = 0
            return ProposalCard(
                id=card_id,
                title=f"Impute Missing Values with {strat.title()}",
                reason=f"Synthesized from custom prompt: '{user_prompt}'. Replaces empty values using {strat} strategy.",
                measured_impact="Fills missing cells to prevent downstream calculation errors",
                category="cleaning",
                op=TransformOp(op_type=OpType.FILL_NULLS, params=params),
                estimated_rows_affected=profile.total_null_cells
            )

        # 9. JOIN_DATASETS
        if any(w in prompt_lower for w in ["join", "merge", "attach", "lookup", "link"]) and secondary_tables:
            sec_name = list(secondary_tables.keys())[0]
            for s_k in secondary_tables.keys():
                if s_k.lower() in prompt_lower:
                    sec_name = s_k
                    break
            primary_keys = [c.name for c in profile.columns if "id" in c.name.lower()]
            join_key = primary_keys[0] if primary_keys else profile.columns[0].name
            return ProposalCard(
                id=card_id,
                title=f"Relational Join with '{sec_name}' on Key '{join_key}'",
                reason=f"Synthesized from custom prompt: '{user_prompt}'. Enriches primary dataset with secondary relational table '{sec_name}'.",
                measured_impact=f"Appends matching attributes from '{sec_name}'",
                category="join",
                op=TransformOp(
                    op_type=OpType.JOIN_DATASETS,
                    params={"right_table_name": sec_name, "left_on": [join_key], "right_on": [join_key], "how": "left"}
                ),
                estimated_rows_affected=profile.row_count
            )

        # 10. ENGINEER_FEATURE (Ratios, Differences, Sums, Products, Buckets, Text combinations)
        num_cols = [c.name for c in profile.columns if "num" in c.dtype.lower() or "int" in c.dtype.lower() or "float" in c.dtype.lower()]
        target_num_cols = [c for c in matched_cols if c in num_cols]
        if len(target_num_cols) < 2 and len(num_cols) >= 2:
            target_num_cols = num_cols[:2]

        if any(w in prompt_lower for w in ["diff", "difference", "subtract", "minus", "delta", "spread"]):
            c1, c2 = (target_num_cols[0], target_num_cols[1]) if len(target_num_cols) >= 2 else (profile.columns[0].name, profile.columns[1].name)
            f_name = f"{c1}_minus_{c2}".lower().replace(" ", "_")
            return ProposalCard(
                id=card_id,
                title=f"Calculate Difference Metric ({c1} - {c2})",
                reason=f"Synthesized from custom prompt: '{user_prompt}'. Computes mathematical difference between '{c1}' and '{c2}'.",
                measured_impact=f"Adds calculated delta column '{f_name}'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": f_name, "expression_type": "difference", "source_columns": [c1, c2]}
                ),
                estimated_rows_affected=profile.row_count
            )

        elif any(w in prompt_lower for w in ["sum", "total", "add", "plus", "aggregate"]):
            valid_sum_cols = target_num_cols if target_num_cols else num_cols[:3]
            f_name = "total_combined_metric"
            return ProposalCard(
                id=card_id,
                title=f"Calculate Combined Sum ({' + '.join(valid_sum_cols[:2])})",
                reason=f"Synthesized from custom prompt: '{user_prompt}'. Computes row-wise summation across attributes.",
                measured_impact=f"Adds total summary column '{f_name}'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": f_name, "expression_type": "sum", "source_columns": valid_sum_cols}
                ),
                estimated_rows_affected=profile.row_count
            )

        elif any(w in prompt_lower for w in ["bucket", "classify", "tier", "grade", "flag", "risk", "high", "threshold", "score tier"]):
            b_col = matched_cols[0] if matched_cols else (num_cols[0] if num_cols else profile.columns[0].name)
            f_name = f"{b_col}_classification_tier".lower().replace(" ", "_")
            return ProposalCard(
                id=card_id,
                title=f"Classify Segmentation Tier ({b_col})",
                reason=f"Synthesized from custom prompt: '{user_prompt}'. Bins observations into High vs Standard tiers.",
                measured_impact=f"Adds categorical classification flag '{f_name}'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": f_name, "expression_type": "bucket", "source_columns": [b_col], "threshold": 50, "low_label": "Standard", "high_label": "High Tier"}
                ),
                estimated_rows_affected=profile.row_count
            )

        elif any(w in prompt_lower for w in ["combine", "concat", "concatenate", "merge text", "full name"]):
            txt_cols = matched_cols if matched_cols else [c.name for c in profile.columns if "str" in c.dtype.lower()][:2]
            f_name = "combined_text_field"
            return ProposalCard(
                id=card_id,
                title=f"Combine Text Fields ({' + '.join(txt_cols[:2])})",
                reason=f"Synthesized from custom prompt: '{user_prompt}'. Combines text attributes into a unified field.",
                measured_impact=f"Adds unified string attribute '{f_name}'",
                category="feature_engineering",
                op=TransformOp(
                    op_type=OpType.ENGINEER_FEATURE,
                    params={"new_column": f_name, "expression_type": "combine_text", "source_columns": txt_cols, "separator": " "}
                ),
                estimated_rows_affected=profile.row_count
            )

        # Default ratio / general calculation, only for requests that read as a calculation. Anything else gets no
        # card: an unrelated ratio column would look like an answer to a request that was not understood.
        if not _CALC_CUE.search(user_prompt):
            return None
        c1, c2 = (target_num_cols[0], target_num_cols[1]) if len(target_num_cols) >= 2 else (profile.columns[0].name, profile.columns[min(1, len(profile.columns)-1)].name)
        f_name = f"custom_{c1}_to_{c2}_ratio".lower().replace(" ", "_")
        return ProposalCard(
            id=card_id,
            title=f"Calculate Normalized Ratio ({c1} / {c2})",
            reason=f"Synthesized from custom prompt: '{user_prompt}'. Computes proportional ratio between '{c1}' and '{c2}'.",
            measured_impact=f"Adds calculated metric '{f_name}'",
            category="feature_engineering",
            op=TransformOp(
                op_type=OpType.ENGINEER_FEATURE,
                params={"new_column": f_name, "expression_type": "ratio", "source_columns": [c1, c2]}
            ),
            estimated_rows_affected=profile.row_count
        )

    @staticmethod
    def synthesize_custom_proposals(
        profile: DatasetProfile,
        user_prompt: str,
        secondary_tables: Optional[Dict[str, DatasetProfile]] = None,
        workflow: WorkflowType = WorkflowType.ETL
    ) -> List[ProposalCard]:
        """
        Synthesize one ProposalCard per requested action. Multi-part prompts such as
        'remove the $ from X. Remove all rows without X' yield one card per clause.
        """
        # Split on sentence ends and ';' only when outside quotes, so quoted values such as "N. America" stay intact
        clauses = [
            cl.strip() for cl in re.split(
                r"(?:[.;](?=\s|$)(?=(?:[^\"']*[\"'][^\"']*[\"'])*[^\"']*$))|\s+and\s+(?=change|convert|replace|remove|drop|calculate|standardize|make|set)|\s+then\s+",
                user_prompt,
                flags=re.IGNORECASE
            ) if cl.strip()
        ]
        if len(clauses) <= 1 and not re.search(r"[\"'][^\"']+[\"']\s+to\s+[\"']", user_prompt, flags=re.IGNORECASE):
            single = FallbackEngine.synthesize_custom_proposal(
                profile=profile,
                user_prompt=user_prompt,
                secondary_tables=secondary_tables,
                workflow=workflow
            )
            return [single] if single is not None else []

        cards: List[ProposalCard] = []
        for clause in clauses:
            clause_lower = clause.lower()
            targets = mentioned_columns(profile, clause)

            # Value replacement: 'change all entries with region "N. America" to "America"'
            replace_match = re.search(r"[\"']([^\"']+)[\"']\s+to\s+[\"']([^\"']*)[\"']", clause)
            if replace_match and targets:
                old_value, new_value = replace_match.group(1), replace_match.group(2)
                replace_col = targets[0]
                cards.append(ProposalCard(
                    id=f"custom_tool_{uuid.uuid4().hex[:6]}",
                    title=f"Replace '{old_value}' with '{new_value}' in {replace_col}",
                    reason=f"Synthesized from custom prompt clause: '{clause}'. Replaces exact matches of '{old_value}' in '{replace_col}'.",
                    measured_impact=f"Updates matching cells in '{replace_col}'",
                    category="cleaning",
                    op=TransformOp(op_type=OpType.REPLACE_VALUES, params={"column": replace_col, "old_value": old_value, "new_value": new_value}),
                    estimated_rows_affected=profile.row_count
                ))
                continue

            # Casing clauses that refer to a general word such as 'names' ('patient names', 'first letter ... uppercase')
            if not targets and re.search(r"\b(upper|lower|capitali[sz]e|title|first letter)", clause_lower):
                name_cols = [c.name for c in profile.columns if re.search(r"\bnames?\b", c.name.lower())]
                # 'The rest should be lowercase' completes the 'first letter upper' clause, so it adds no separate card
                if re.search(r"\brest\b", clause_lower) and not cards:
                    continue
                if name_cols and re.search(r"\b(name|names|first|last)\b", user_prompt.lower()):
                    if "first letter" in user_prompt.lower() or re.search(r"\b(capitali[sz]e|title)", clause_lower):
                        target_case = "title"
                    elif "upper" in clause_lower:
                        target_case = "upper"
                    else:
                        target_case = "lower"
                    cards.append(ProposalCard(
                        id=f"custom_tool_{uuid.uuid4().hex[:6]}",
                        title=f"Standardize Case to {target_case.upper()} ({', '.join(name_cols[:2])})",
                        reason=f"Synthesized from custom prompt clause: '{clause}'. Applies {target_case} casing to name columns.",
                        measured_impact=f"Formats {len(name_cols)} name column(s) to {target_case}case",
                        category="cleaning",
                        op=TransformOp(op_type=OpType.STANDARDIZE_CASE, params={"columns": name_cols, "case": target_case}),
                        estimated_rows_affected=profile.row_count
                    ))
                    continue

            # Whitespace clauses often refer to a column by a general word such as 'names'; match those by keyword
            if not targets and re.search(r"\b(whitespace|spaces?|trim)\b", clause_lower):
                targets = [c.name for c in profile.columns if re.search(r"\bnames?\b", c.name.lower())] or [
                    c.name for c in profile.columns if "str" in c.dtype.lower() or "obj" in c.dtype.lower()
                ]
                if targets:
                    cards.append(ProposalCard(
                        id=f"custom_tool_{uuid.uuid4().hex[:6]}",
                        title=f"Trim Whitespace from {', '.join(targets[:2])}",
                        reason=f"Synthesized from custom prompt clause: '{clause}'. Removes leading and trailing spaces.",
                        measured_impact=f"Strips extra spaces from {len(targets)} column(s)",
                        category="cleaning",
                        op=TransformOp(op_type=OpType.TRIM_TEXT, params={"columns": targets, "collapse_internal": True}),
                        estimated_rows_affected=profile.row_count
                    ))
                continue

            if not targets:
                continue  # Clauses without a column reference (e.g. 'I only want the numerical value') are context only

            if wants_row_removal(clause) or re.search(r"\b(without|missing|no)\b", clause_lower):
                cards.append(FallbackEngine._drop_missing_card(profile, clause, targets))
            else:
                card = FallbackEngine.synthesize_custom_proposal(
                    profile=profile,
                    user_prompt=clause,
                    secondary_tables=secondary_tables,
                    workflow=workflow
                )
                if card is not None:
                    cards.append(card)

        # Clauses that repeat the same instruction produce identical ops; keep the first of each
        unique_cards: List[ProposalCard] = []
        seen_ops = set()
        for card in cards:
            key = (card.op.op_type.value, str(sorted(card.op.params.items(), key=lambda kv: kv[0])))
            if key not in seen_ops:
                seen_ops.add(key)
                unique_cards.append(card)

        if unique_cards:
            return unique_cards
        if re.search(r"[\"'][^\"']+[\"']\s+to\s+[\"']", user_prompt, flags=re.IGNORECASE):
            # A quoted replacement that names no existing column has no honest card; do not invent an unrelated one
            return []
        # Every clause was context only or unrecognised; try the whole prompt once, and return nothing if that fails too
        whole = FallbackEngine.synthesize_custom_proposal(
            profile=profile,
            user_prompt=user_prompt,
            secondary_tables=secondary_tables,
            workflow=workflow
        )
        return [whole] if whole is not None else []

    @staticmethod
    def generate_proposals(
        profile: DatasetProfile,
        workflow: WorkflowType,
        applied_steps: List[PipelineStep],
        user_instruction: Optional[str] = None,
        secondary_tables: Optional[Dict[str, DatasetProfile]] = None,
        max_proposals: int = 4
    ) -> List[ProposalCard]:
        categorized = FallbackEngine.generate_categorized_proposals(
            profile=profile,
            workflow=workflow,
            applied_steps=applied_steps,
            user_instruction=user_instruction,
            secondary_tables=secondary_tables
        )
        all_cards = []
        for cat_list in categorized.values():
            all_cards.extend(cat_list)
        return all_cards[:max_proposals] if max_proposals else all_cards
