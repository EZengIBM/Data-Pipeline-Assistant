"""Data Pipeline Assistant - Local On-Device Streamlit Application."""

import io
import uuid

import json
import os
import time
from typing import Dict, List, Optional
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from core.schema import (
    DatasetProfile,
    OpType,
    PipelinePlan,
    PipelineStep,
    ProposalCard,
    TransformOp,
    WorkflowType
)
from core.profiler import load_dataset_from_file, profile_dataset
from core.ops import apply_op, simulate_step
from core.sample_data import get_domain_demo_data
from core.visualizer import (
    render_null_distribution_chart,
    render_correlation_heatmap,
    render_distribution_insights,
    render_interactive_chart_builder
)
from core.executor import (
    PipelineExecutor,
    load_pipeline_plan_json,
    save_pipeline_plan_json
)
from core.code_export import (
    generate_python_script,
    generate_jupyter_notebook,
    generate_sql_script,
    build_codebase_zip
)
from llm.client import LLMClient
from llm.fallback_engine import FallbackEngine

st.set_page_config(
    page_title="Data Pipeline Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stDeployButton, [data-testid="stDeployButton"], [data-testid="stToolbarActions"], [data-testid="stDecoration"] { display: none !important; }
    .main-title { font-size: 2.2rem; font-weight: 800; color: #38bdf8; margin-bottom: 0.2rem; }
    .subtitle { color: #94a3b8; font-size: 1.05rem; margin-bottom: 1.5rem; }
    .workflow-card { background: rgba(248, 250, 252, 0.05); border: 1px solid #cbd5e1; border-radius: 10px; padding: 18px 22px; margin-bottom: 16px; min-height: 200px; }
    .stepper-container { display: flex; justify-content: space-between; margin-bottom: 2rem; background: #f8fafc; padding: 12px 20px; border-radius: 10px; border: 1px solid #e2e8f0; }
    .step-badge { font-weight: 600; padding: 6px 14px; border-radius: 6px; font-size: 0.9rem; }
    .step-active { background: #3b82f6; color: white; }
    .step-done { background: #10b981; color: white; }
    .step-inactive { background: #e2e8f0; color: #64748b; }
    .card-proposal { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px; margin-bottom: 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
    .card-title { font-size: 1.05rem; font-weight: 600; color: #0f172a; }
    .card-reason { color: #475569; font-size: 0.92rem; margin-top: 4px; }
    .card-impact { color: #0284c7; font-weight: 600; font-size: 0.88rem; margin-top: 6px; }
    .tag-cleaning { background: #e0f2fe; color: #0369a1; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 600; }
    .tag-feature, .tag-featureengineering { background: #fef3c7; color: #b45309; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 600; }
    .tag-join { background: #ede9fe; color: #6d28d9; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 600; }
    .tag-custom { background: #f3e8ff; color: #7e22ce; border: 1px solid #d8b4fe; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    if "stage" not in st.session_state:
        st.session_state.stage = 1
    # Migrate any stale session state from the removed ELT selector.
    st.session_state.workflow = WorkflowType.ETL
    if "raw_df" not in st.session_state:
        st.session_state.raw_df = None
    if "current_df" not in st.session_state:
        st.session_state.current_df = None
    if "profile" not in st.session_state:
        st.session_state.profile = None
    if "secondary_dfs" not in st.session_state:
        st.session_state.secondary_dfs = {}
    if "secondary_profiles" not in st.session_state:
        st.session_state.secondary_profiles = {}
    if "pipeline_steps" not in st.session_state:
        st.session_state.pipeline_steps = []
    # Rebuild the cached client if it predates the current LLMClient code (Streamlit keeps session state across code edits)
    if ("llm_client" not in st.session_state
            or not hasattr(st.session_state.llm_client, "start_model_pool")
            or st.session_state.get("llm_backend_version") != 2):
        st.session_state.llm_client = LLMClient(models_dir="models")
        st.session_state.llm_backend_version = 2
    if "run_logs" not in st.session_state:
        st.session_state.run_logs = []
    if "execution_succeeded" not in st.session_state:
        st.session_state.execution_succeeded = False
    if "active_preview" not in st.session_state:
        st.session_state.active_preview = None
    if "custom_requests" not in st.session_state:
        st.session_state.custom_requests = []
    if "custom_prompt_counter" not in st.session_state:
        st.session_state.custom_prompt_counter = 0
    if "editing_request_id" not in st.session_state:
        st.session_state.editing_request_id = None
    if "rec_round" not in st.session_state:
        st.session_state.rec_round = 0
    if "rec_shown" not in st.session_state:
        st.session_state.rec_shown = None
    if "last_viewed_stage" not in st.session_state:
        st.session_state.last_viewed_stage = None

init_session_state()


def scroll_to_top(stage: int):
    """Scroll the viewport and parent containers to the top of the webpage across all browsers."""
    components.html(
        f"""
        <!-- scroll token: stage {stage} -->
        <script>
            function scrollAppToTop() {{
                try {{
                    const parentDoc = window.parent.document;
                    // Streamlit's scrolling container changes between versions, so reset every scrolled element
                    const scrollTargets = [
                        ...parentDoc.querySelectorAll('*'),
                        parentDoc.documentElement,
                        parentDoc.body,
                        window.parent,
                        window
                    ];
                    scrollTargets.forEach(el => {{
                        if (el) {{
                            try {{
                                if (typeof el.scrollTo === 'function') {{
                                    el.scrollTo({{top: 0, left: 0, behavior: 'instant'}});
                                }}
                            }} catch (err) {{}}
                            try {{
                                el.scrollTop = 0;
                                el.scrollLeft = 0;
                            }} catch (err) {{}}
                        }}
                    }});
                }} catch (e) {{
                    try {{
                        window.scrollTo(0, 0);
                        document.documentElement.scrollTop = 0;
                        document.body.scrollTop = 0;
                    }} catch (err) {{}}
                }}
            }}
            // Stage content renders after this script starts, so retry while the page settles
            [0, 100, 250, 500, 900].forEach(ms => setTimeout(scrollAppToTop, ms));
        </script>
        """,
        height=0,
        width=0,
    )


# Demo datasets loaded dynamically from core.sample_data


# Navigation Header & Stepper
st.markdown('<div class="main-title">⚡ On-Device Data Pipeline Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">ETL data pipeline builder with Feature Engineering & Multi-Table Joins, designed for Gemma 4 E2B LoRA.</div>', unsafe_allow_html=True)

stages = [
    (1, "1. Start"),
    (2, "2. Upload & Profile"),
    (3, "3. Build Pipeline"),
    (4, "4. Run Pipeline"),
    (5, "5. Done & Export")
]
stepper_html = '<div class="stepper-container">'
for s_num, s_name in stages:
    if st.session_state.stage == s_num:
        badge_class = "step-active"
    elif st.session_state.stage > s_num:
        badge_class = "step-done"
    else:
        badge_class = "step-inactive"
    stepper_html += f'<span class="step-badge {badge_class}">{s_name}</span>'
stepper_html += '</div>'
st.markdown(stepper_html, unsafe_allow_html=True)

# Auto-scroll to top when transitioning to a new stage/step of the pipeline
if st.session_state.get("last_viewed_stage") != st.session_state.stage:
    st.session_state.last_viewed_stage = st.session_state.stage
    scroll_to_top(st.session_state.stage)

# Sidebar
with st.sidebar:
    st.header("⚙️ Local System & Model")
    st.info("**Pipeline Mode:** ETL (in-memory transformations)")
    st.caption(f"🔒 **Security:** Local inference; SQLite persistence. Backend: {st.session_state.llm_client.backend_status}")

    st.markdown("---")
    st.subheader("Navigation")
    col_nav1, col_nav2 = st.columns(2)
    with col_nav1:
        if st.button("⏪ Previous Stage", disabled=st.session_state.stage <= 1):
            st.session_state.stage -= 1
            st.rerun()
    with col_nav2:
        if st.button("Next Stage ⏩", disabled=st.session_state.stage >= 5 or (st.session_state.stage == 2 and st.session_state.raw_df is None)):
            st.session_state.stage += 1
            st.rerun()

    if st.button("🔄 Reset Project"):
        st.session_state.stage = 1
        st.session_state.raw_df = None
        st.session_state.current_df = None
        st.session_state.profile = None
        st.session_state.secondary_dfs = {}
        st.session_state.secondary_profiles = {}
        st.session_state.pipeline_steps = []
        st.session_state.run_logs = []
        st.session_state.execution_succeeded = False
        st.rerun()


# ==========================================
# STAGE 1: ETL PROJECT START
# ==========================================
if st.session_state.stage == 1:
    st.header("Stage 1: Start an ETL Pipeline")
    st.write("Transform data in memory with Pandas, then persist or export the cleaned result.")
    st.markdown("""
    <div class="workflow-card">
        <ul style="margin: 0; padding-left: 20px;">
            <li style="margin-bottom: 8px;"><strong>How it works:</strong> Profile flat files, apply previewable Python/Pandas transformations, then persist results locally.</li>
            <li style="margin-bottom: 8px;"><strong>Capabilities:</strong> Cleaning, safe feature engineering, and optional multi-table joins.</li>
            <li><strong>Model:</strong> Gemma 4 E2B Instruct with an ETL LoRA when trained weights are installed; deterministic rules remain available as fallback.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Start ETL Pipeline", type="primary", use_container_width=True, key="btn_start_etl"):
        st.session_state.workflow = WorkflowType.ETL
        st.session_state.stage = 2
        st.rerun()


# ==========================================
# STAGE 2: UPLOAD & PROFILE
# ==========================================
elif st.session_state.stage == 2:
    st.header("Stage 2: Ingest & Profile Datasets")
    st.write("Upload primary and secondary datasets, or load curated domain demo data.")

    col_up1, col_up2 = st.columns([3, 2])
    with col_up1:
        st.subheader("📁 Primary Dataset")
        uploaded_file = st.file_uploader("Upload Primary CSV/Excel/Parquet", type=["csv", "xlsx", "xls", "parquet"], key="primary_up")
        if uploaded_file is not None:
            # Rerun-safe: reset join tables only when a different primary file is uploaded, not on every rerun
            if st.session_state.get("primary_upload_name") != uploaded_file.name:
                df = load_dataset_from_file(uploaded_file, uploaded_file.name)
                st.session_state.raw_df = df
                st.session_state.current_df = df.copy()
                st.session_state.profile = profile_dataset(df)
                st.session_state.secondary_dfs = {}
                st.session_state.secondary_profiles = {}
                st.session_state.primary_upload_name = uploaded_file.name
            st.success(f"Uploaded primary table `{uploaded_file.name}` ({len(st.session_state.raw_df)} rows).")

        st.subheader("🔗 Secondary Table (Optional - for Joins)")
        sec_file = st.file_uploader("Upload Secondary Table to Join", type=["csv", "xlsx", "xls", "parquet"], key="sec_up")
        if sec_file is not None:
            s_df = load_dataset_from_file(sec_file, sec_file.name)
            t_name = os.path.splitext(sec_file.name)[0]
            st.session_state.secondary_dfs[t_name] = s_df
            st.session_state.secondary_profiles[t_name] = profile_dataset(s_df)
            st.success(f"Loaded secondary table `{t_name}` ({len(s_df)} rows).")

    st.markdown("---")
    st.subheader("🎯 Playground: Sample Domain Datasets")
    st.caption("Optional. Load a sample dataset to explore what the app does. Your own uploads above are the main path.")
    domain_choice = st.selectbox("Select Industry Domain", ["Healthcare", "Finance & Banking", "Sports Analytics", "E-Commerce & Retail"])
    if st.button(f"Load {domain_choice} Sample Data (500+ Rows)", type="secondary"):
        p_df, s_dict = get_domain_demo_data(domain_choice, n_rows=520)
        st.session_state.raw_df = p_df
        st.session_state.current_df = p_df.copy()
        st.session_state.profile = profile_dataset(p_df)
        st.session_state.secondary_dfs = s_dict
        st.session_state.secondary_profiles = {k: profile_dataset(v) for k, v in s_dict.items()}
        st.session_state.primary_upload_name = None
        st.success(f"Loaded {domain_choice} sample primary dataset ({len(p_df)} rows) and relational secondary tables!")

    if st.session_state.raw_df is not None:
        prof: DatasetProfile = st.session_state.profile
        st.markdown("---")
        st.subheader("📊 Primary Dataset Quality Summary")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Rows", prof.row_count)
        m2.metric("Total Columns", prof.column_count)
        m3.metric("Duplicate Rows", prof.duplicate_rows)
        m4.metric("Null / Sentinel Cells", prof.total_null_cells)

        if prof.summary_issues:
            st.warning("⚠️ **Detected Data Issues:**\n" + "\n".join([f"- {issue}" for issue in prof.summary_issues]))

        tab_p_table, tab_p_viz = st.tabs([
            "📋 Data Table & Quality Audit",
            "🧩 Missing Values & Quality Matrix"
        ])

        with tab_p_table:
            with st.expander(f"🔍 Primary Dataset Preview ({len(st.session_state.raw_df)} Rows, {len(st.session_state.raw_df.columns)} Columns — Scrollable)", expanded=True):
                st.caption("Showing top rows below. Scroll vertically to explore all rows, or horizontally to inspect all columns.")
                st.dataframe(st.session_state.raw_df, use_container_width=True, height=450)

            with st.expander("📋 Detailed Column Quality & Null Breakdown", expanded=False):
                col_quality_data = []
                for col_p in prof.columns:
                    col_quality_data.append({
                        "Column Name": col_p.name,
                        "Data Type": col_p.dtype,
                        "Null Count": col_p.null_count,
                        "Null Pct (%)": f"{col_p.null_pct:.1f}%",
                        "Sentinel Nulls ('N/A', '-')": col_p.blank_count,
                        "Unique Values": col_p.unique_count,
                        "Detected Issues": ", ".join(col_p.issues) if col_p.issues else "Clean"
                    })
                st.dataframe(pd.DataFrame(col_quality_data), use_container_width=True, height=300)

        with tab_p_viz:
            render_null_distribution_chart(st.session_state.raw_df)

        if st.session_state.secondary_dfs:
            st.subheader(f"🔗 Relational Tables Available for Joining ({len(st.session_state.secondary_dfs)} Tables)")
            for s_name, s_table in st.session_state.secondary_dfs.items():
                with st.expander(f"📁 Table: '{s_name}' ({len(s_table)} rows, {len(s_table.columns)} cols — Scrollable)", expanded=False):
                    st.dataframe(s_table, use_container_width=True, height=320)

        if st.button("Proceed to Build Pipeline ⏩", type="primary"):
            st.session_state.stage = 3
            st.rerun()


# ==========================================
# STAGE 3: BUILD PIPELINE (PROPOSE, CHOOSE, DIRECT)
# ==========================================
elif st.session_state.stage == 3:
    st.header("Stage 3: Build & Refine Pipeline")

    if st.session_state.raw_df is None:
        st.warning("Please upload a dataset first.")
        if st.button("Go to Stage 2"):
            st.session_state.stage = 2
            st.rerun()
        st.stop()

    # User Directive at Top
    st.subheader("💡 LLM Recommendations: Clean, Features & Join")
    st.caption(f"Local ETL assistant ({st.session_state.llm_client.backend_status}). Each section offers tailored transformation options.")

    user_directive = st.text_input(
        "🎯 Custom Directive / Direct Request (Optional):",
        placeholder="e.g. 'Calculate DTI ratio', 'Join with lab_results', 'Standardize and drop nulls'"
    )

    # Full candidate pool per section; each refresh moves to the next window of it so the set keeps changing
    REC_WINDOW = 4
    pool_key = user_directive
    if st.session_state.rec_shown is None or st.session_state.get("rec_pool_key") != pool_key:
        st.session_state.rec_pool_key = pool_key
        st.session_state.rec_round = 0
        st.session_state.rec_shown = None
    pool_args = dict(
        profile=st.session_state.profile,
        workflow=st.session_state.workflow,
        applied_steps=st.session_state.pipeline_steps,
        user_instruction=user_directive,
        secondary_tables=st.session_state.secondary_profiles,
    )
    st.session_state.llm_pool_key = st.session_state.llm_client.start_model_pool(**pool_args)
    pool = st.session_state.llm_client.get_model_pool(st.session_state.llm_pool_key)

    @st.fragment(run_every=2)
    def show_pool_progress():
        status = st.session_state.llm_client.get_pool_status(st.session_state.llm_pool_key)
        if status["state"] == "running":
            st.caption(f"Model is building recommendations: {status['cards']} cards so far (round {status['rounds']}).")
        else:
            st.caption(f"Recommendation pool ready: {status['cards']} cards from the model and rule engine.")
            if st.session_state.get("llm_pool_reported") != st.session_state.llm_pool_key:
                st.session_state.llm_pool_reported = st.session_state.llm_pool_key
                st.rerun()

    show_pool_progress()

    def window_of(cards: List[ProposalCard], round_idx: int) -> List[ProposalCard]:
        if not cards:
            return []
        start = (round_idx * REC_WINDOW) % len(cards)
        ordered = cards[start:] + cards[:start]
        return ordered[:REC_WINDOW]

    if st.session_state.rec_shown is None:
        st.session_state.rec_shown = {
            section: window_of(pool.get(src, []), st.session_state.rec_round)
            for section, src in (("clean", "clean"), ("feat", "features"), ("join", "join"))
        }
    shown = st.session_state.rec_shown
    clean_cards = shown["clean"]
    feature_cards = shown["feat"]
    join_cards = shown["join"]

    # Main Builder & Plan Layout
    col_build, col_plan = st.columns([7, 3])

    with col_build:
        # 3 Dedicated Recommendation Sections
        rec_tab_clean, rec_tab_feat, rec_tab_join = st.tabs([
            f"🧹 1. Clean Recommendations ({len(clean_cards)} Options)",
            f"✨ 2. Feature Engineering ({len(feature_cards)} Options)",
            f"🔗 3. Multi-Table Joins ({len(join_cards)} Options)"
        ])

        def render_proposal_card_deck(section_key: str, source_pool: List[ProposalCard]):
            cards = st.session_state.rec_shown[section_key]

            ctrl_refresh, ctrl_add = st.columns([1, 1])
            with ctrl_refresh:
                if st.button("🔄 Refresh Recommendations", key=f"refresh_{section_key}"):
                    st.session_state.rec_round += 1
                    st.session_state.rec_shown[section_key] = window_of(source_pool, st.session_state.rec_round)
                    st.rerun()
            with ctrl_add:
                with st.popover("➕ Add Custom Recommendation"):
                    new_rec_text = st.text_input("Describe the change", key=f"add_rec_text_{section_key}")
                    if st.button("Add", key=f"add_rec_btn_{section_key}", type="primary"):
                        if new_rec_text.strip():
                            added = FallbackEngine.synthesize_custom_proposals(
                                profile=st.session_state.profile,
                                user_prompt=new_rec_text,
                                secondary_tables=st.session_state.secondary_profiles,
                                workflow=st.session_state.workflow
                            )
                            st.session_state.rec_shown[section_key] = cards + added
                            st.rerun()

            for idx, card in enumerate(cards):
                with st.container():
                    tag_class = f"tag-{card.category.lower().replace('_', '')}"
                    tag_label = card.category.replace("_", " ").title()

                    st.markdown(f"""
                    <div class="card-proposal">
                        <span class="{tag_class}">[{tag_label}]</span>
                        <div class="card-title" style="margin-top: 6px;">Option {idx+1}: {card.title}</div>
                        <div class="card-reason">{card.reason}</div>
                        <div class="card-impact">Impact: {card.measured_impact}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    c_act1, c_act2, c_act3 = st.columns([1, 1, 1])
                    with c_act1:
                        if st.button(f"➕ Accept Option {idx+1}", key=f"accept_{section_key}_{card.id}_{idx}", type="primary"):
                            step = PipelineStep(
                                id=f"step_{len(st.session_state.pipeline_steps)+1}",
                                title=card.title,
                                reason=card.reason,
                                op=card.op
                            )
                            st.session_state.pipeline_steps.append(step)
                            st.success(f"Added '{card.title}' to pipeline!")
                            st.rerun()

                    with c_act2:
                        if st.button(f"🔄 Refresh Option {idx+1}", key=f"refresh_card_{section_key}_{card.id}_{idx}"):
                            shown_ids = {c.id for sec in st.session_state.rec_shown.values() for c in sec}
                            replacement = next((c for c in source_pool if c.id not in shown_ids), None)
                            if replacement is None:
                                st.toast("No other recommendations are available for this section.")
                            else:
                                new_cards = list(cards)
                                new_cards[idx] = replacement
                                st.session_state.rec_shown[section_key] = new_cards
                                st.rerun()

                    with c_act3:
                        if st.button("🗑️ Delete", key=f"del_{section_key}_{card.id}_{idx}"):
                            st.session_state.rec_shown[section_key] = [c for c in cards if c.id != card.id]
                            st.rerun()

        with rec_tab_clean:
            st.markdown("##### 🧹 Data Cleaning & Normalization Recommendations")
            st.caption("Standardize dirty headers, remove duplicates, fix sentinels, parse dates, and cast formatted values.")
            render_proposal_card_deck("clean", pool.get("clean", []))

        with rec_tab_feat:
            st.markdown("##### ✨ Domain Feature Engineering Recommendations")
            st.caption("Calculate domain ratios, score differences, product interactions, and risk classifications.")
            render_proposal_card_deck("feat", pool.get("features", []))

        with rec_tab_join:
            st.markdown("##### 🔗 Multi-Table Relational Join Recommendations")
            st.caption("Enrich primary dataset by joining secondary clinical, financial, athletic, or logistic tables on matching keys.")
            render_proposal_card_deck("join", pool.get("join", []))

        # Live preview: only the changes the user has accepted into the pipeline, applied in order
        live_ops = [step.op for step in st.session_state.pipeline_steps]
        st.markdown("---")
        st.markdown("#### 🔬 Live Preview: Accepted Changes Combined")
        if not live_ops:
            st.caption("No changes accepted yet. The table below shows the original dataset. Accept a recommendation or add a custom request to see its effect.")
            st.dataframe(st.session_state.raw_df.head(min(len(st.session_state.raw_df), 20)), use_container_width=True, height=300)
        else:
            st.caption(f"Applies {len(live_ops)} accepted change(s) in order. Updates as you accept or remove changes.")
            live_sample = st.session_state.raw_df.head(min(len(st.session_state.raw_df), 20)).copy()
            live_before = live_sample.copy()
            live_after = live_sample
            live_error = None
            for live_op in live_ops:
                try:
                    live_after, _ = apply_op(live_after, live_op, st.session_state.secondary_dfs)
                except Exception as live_exc:
                    live_error = f"'{live_op.op_type.value}' could not be applied: {live_exc}"
                    break
            if live_error:
                st.warning(live_error)
            else:
                lp1, lp2, lp3 = st.columns(3)
                lp1.metric("Rows Before", len(live_before))
                lp2.metric("Rows After", len(live_after))
                lp3.metric("Columns After", len(live_after.columns))
                st.dataframe(live_after, use_container_width=True, height=300)

        st.markdown("---")
        st.subheader("🛠️ Custom AI & Manual Pipeline Tools")

        tab_ai_prompt, tab_feat, tab_join, tab_null, tab_clean = st.tabs([
            "🤖 AI Prompt Studio (Custom Fixes & Features)",
            "✨ Manual Feature Builder",
            "🔗 Join Secondary Table",
            "🧩 Decide on Null Values",
            "🧹 Other Cleaning"
        ])

        with tab_ai_prompt:
            st.markdown("#### 🤖 Prompt-to-Transformation Studio")
            st.caption("Write a prompt describing any custom feature calculation, data fix, casing change, or transformation. The local LLM will automate this task and generate a custom pipeline tool.")

            prompt_key = f"ai_custom_prompt_area_{st.session_state.custom_prompt_counter}"
            custom_prompt_input = st.text_area(
                "💬 What would you like the assistant to do?",
                placeholder="Examples:\n- 'Calculate Debt-to-Income ratio between monthly_debt and gross_income'\n- 'Convert all patient names to UPPERCASE'\n- 'Classify orders with unit_price >= 100 as Premium vs Standard'\n- 'Calculate patient BMI from weight_lbs and height_in'\n- 'Parse and convert admission_date into standard ISO dates'",
                key=prompt_key,
                height=110
            )

            if st.button("✨ Add Custom Request", type="primary", key="btn_gen_custom_tool"):
                if not custom_prompt_input.strip():
                    st.warning("Please enter a description of what you'd like to accomplish.")
                else:
                    with st.spinner("🤖 LLM analyzing dataset attributes and synthesizing custom tool..."):
                        synthesized_cards = st.session_state.llm_client.generate_custom_tool_proposals(
                            profile=st.session_state.profile,
                            user_prompt=custom_prompt_input,
                            workflow=st.session_state.workflow,
                            secondary_tables=st.session_state.secondary_profiles
                        )
                    st.session_state.custom_requests.append({
                        "id": f"req_{uuid.uuid4().hex[:6]}",
                        "prompt": custom_prompt_input,
                        "cards": synthesized_cards
                    })
                    # Advancing the counter gives the text area a new key, which clears it for the next request
                    st.session_state.custom_prompt_counter += 1
                    st.rerun()

            for req in list(st.session_state.custom_requests):
                st.markdown("---")
                is_editing = st.session_state.editing_request_id == req["id"]

                if is_editing:
                    edited_prompt = st.text_area(
                        "✏️ Edit request",
                        value=req["prompt"],
                        key=f"edit_area_{req['id']}",
                        height=110
                    )
                    col_e1, col_e2 = st.columns([1, 1])
                    with col_e1:
                        if st.button("💾 Save Changes", key=f"btn_save_{req['id']}", type="primary"):
                            if not edited_prompt.strip():
                                st.warning("Please enter a description of what you'd like to accomplish.")
                            else:
                                with st.spinner("🤖 Regenerating steps for the edited request..."):
                                    new_cards = st.session_state.llm_client.generate_custom_tool_proposals(
                                        profile=st.session_state.profile,
                                        user_prompt=edited_prompt,
                                        workflow=st.session_state.workflow,
                                        secondary_tables=st.session_state.secondary_profiles
                                    )
                                # Replace the request in place so its position in the list is kept
                                for r in st.session_state.custom_requests:
                                    if r["id"] == req["id"]:
                                        r["prompt"] = edited_prompt
                                        r["cards"] = new_cards
                                st.session_state.editing_request_id = None
                                # Any open preview of this request is now stale
                                if st.session_state.active_preview and st.session_state.active_preview.get("id") == f"custom_{req['id']}":
                                    st.session_state.active_preview = None
                                st.rerun()
                    with col_e2:
                        if st.button("Cancel", key=f"btn_cancel_{req['id']}"):
                            st.session_state.editing_request_id = None
                            st.rerun()
                    continue

                st.markdown(f"**Request:** \"{req['prompt']}\"")
                for card_item in req["cards"]:
                    st.markdown(f"""
                    <div class="card-proposal" style="border: 2px solid #8a3ffc; background-color: #faf5ff;">
                        <span class="tag-custom">[Custom Tool]</span>
                        <div class="card-title" style="margin-top: 6px; color: #581c87;">{card_item.title}</div>
                        <div class="card-reason" style="color: #3b0764;"><strong>Description:</strong> {card_item.reason}</div>
                        <div class="card-impact" style="color: #7e22ce;"><strong>Impact:</strong> {card_item.measured_impact}</div>
                    </div>
                    """, unsafe_allow_html=True)

                col_c_act1, col_c_act2, col_c_act3, col_c_act4 = st.columns([1, 1, 1, 1])
                with col_c_act1:
                    if st.button("➕ Add to Pipeline", key=f"btn_accept_{req['id']}", type="primary"):
                        for card_item in req["cards"]:
                            st.session_state.pipeline_steps.append(PipelineStep(
                                id=f"step_{len(st.session_state.pipeline_steps)+1}",
                                title=f"[Custom Tool] {card_item.title}",
                                reason=card_item.reason,
                                is_custom=True,
                                custom_prompt=req["prompt"],
                                op=card_item.op
                            ))
                        st.session_state.custom_requests = [r for r in st.session_state.custom_requests if r["id"] != req["id"]]
                        if st.session_state.active_preview and st.session_state.active_preview.get("id") == f"custom_{req['id']}":
                            st.session_state.active_preview = None
                        st.rerun()

                with col_c_act2:
                    preview_id = f"custom_{req['id']}"
                    is_c_active = st.session_state.active_preview is not None and st.session_state.active_preview.get("id") == preview_id
                    btn_c_label = "👁️ Hide Visual Diff" if is_c_active else "👁️ Preview Changes on Table"
                    if st.button(btn_c_label, key=f"btn_prev_{req['id']}"):
                        if is_c_active:
                            st.session_state.active_preview = None
                        else:
                            # Preview every step of the request, applied in order
                            st.session_state.active_preview = {
                                "id": preview_id,
                                "title": f"[Custom Request] {req['prompt'][:60]}",
                                "reason": f"{len(req['cards'])} step(s): " + "; ".join(c.title for c in req["cards"]),
                                "op": req["cards"][0].op,
                                "ops": [c.op for c in req["cards"]]
                            }
                        st.rerun()

                with col_c_act3:
                    if st.button("✏️ Edit", key=f"btn_edit_{req['id']}"):
                        st.session_state.editing_request_id = req["id"]
                        st.rerun()

                with col_c_act4:
                    if st.button("🗑️ Remove", key=f"btn_remove_{req['id']}"):
                        st.session_state.custom_requests = [r for r in st.session_state.custom_requests if r["id"] != req["id"]]
                        if st.session_state.active_preview and st.session_state.active_preview.get("id") == f"custom_{req['id']}":
                            st.session_state.active_preview = None
                        st.rerun()

        with tab_feat:
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                new_f_name = st.text_input("New Feature Name", value="engineered_metric")
                f_type = st.selectbox("Calculation Type", ["ratio", "difference", "sum", "product", "combine_text", "date_diff", "bucket"])
            with f_col2:
                avail_cols = list(st.session_state.raw_df.columns)
                f_src_cols = st.multiselect("Source Columns for Feature", options=avail_cols)

            if st.button("➕ Add Feature Step", type="secondary"):
                if f_src_cols:
                    step = PipelineStep(
                        id=f"step_{len(st.session_state.pipeline_steps)+1}",
                        title=f"Engineer Feature: {new_f_name} ({f_type})",
                        op=TransformOp(
                            op_type=OpType.ENGINEER_FEATURE,
                            params={
                                "new_column": new_f_name,
                                "expression_type": f_type,
                                "source_columns": f_src_cols
                            }
                        )
                    )
                    st.session_state.pipeline_steps.append(step)
                    st.success(f"Added feature step '{new_f_name}'!")
                    st.rerun()
                else:
                    st.error("Please select at least one source column.")

        with tab_join:
            if not st.session_state.secondary_dfs:
                st.info("No secondary tables uploaded. You can upload secondary tables in Stage 2.")
            else:
                j_table = st.selectbox("Select Secondary Table", list(st.session_state.secondary_dfs.keys()))
                j_how = st.selectbox("Join Type", ["left", "inner", "right", "outer"])
                p_cols = list(st.session_state.raw_df.columns)
                s_cols = list(st.session_state.secondary_dfs[j_table].columns)

                j_col_l, j_col_r = st.columns(2)
                with j_col_l:
                    l_key = st.selectbox("Primary Table Key", p_cols)
                with j_col_r:
                    r_key = st.selectbox("Secondary Table Key", s_cols)

                if st.button("🔗 Add Join Step", type="secondary"):
                    step = PipelineStep(
                        id=f"step_{len(st.session_state.pipeline_steps)+1}",
                        title=f"Join with '{j_table}' on {l_key} = {r_key}",
                        op=TransformOp(
                            op_type=OpType.JOIN_DATASETS,
                            params={
                                "right_table_name": j_table,
                                "left_on": [l_key],
                                "right_on": [r_key],
                                "how": j_how
                            }
                        )
                    )
                    st.session_state.pipeline_steps.append(step)
                    st.success("Join step added to pipeline!")
                    st.rerun()

        with tab_null:
            st.markdown("#### 🧩 Custom Null Value Decision Center")
            st.caption("Decide how to treat missing, empty, and sentinel null values across your dataset.")

            all_cols = list(st.session_state.raw_df.columns)
            cols_with_missing = [
                c.name for c in st.session_state.profile.columns
                if c.null_count > 0 or c.blank_count > 0
            ]
            default_null_targets = cols_with_missing if cols_with_missing else all_cols

            null_target_cols = st.multiselect(
                "Target Columns for Null Handling:",
                options=all_cols,
                default=default_null_targets,
                key="null_target_cols"
            )

            null_strategy = st.selectbox(
                "Select How to Handle Nulls:",
                [
                    "Standardize Text Sentinels ('N/A', '-', 'None', '?') to NaN",
                    "Drop Rows containing Nulls (Drop Incomplete Rows)",
                    "Impute with Mean (Average - for Numeric Columns)",
                    "Impute with Median (Middle Value - for Numeric Columns)",
                    "Impute with Mode (Most Frequent Value - for Categorical/Status)",
                    "Fill with Custom Constant Value (e.g. 0, 'Unknown')",
                    "Forward Fill (Propagate Last Known Value)",
                    "Backward Fill (Propagate Next Known Value)"
                ],
                key="null_strategy_select"
            )

            null_op = None
            step_title = ""

            if null_strategy == "Standardize Text Sentinels ('N/A', '-', 'None', '?') to NaN":
                st.info("Converts strings like `'N/A'`, `'None'`, `'-'`, `'?'`, `'missing'` into true `NaN` values so numerical calculations and drop/fill logic function properly.")
                null_op = TransformOp(op_type=OpType.STANDARDIZE_NULLS, params={"columns": null_target_cols})
                step_title = f"Standardize text sentinels to NaN ({len(null_target_cols)} cols)"

            elif null_strategy == "Drop Rows containing Nulls (Drop Incomplete Rows)":
                drop_mode = st.radio("Drop Condition:", ["Drop if ANY selected column is null", "Drop if ALL selected columns are null"], horizontal=True)
                how_val = "any" if "ANY" in drop_mode else "all"
                null_op = TransformOp(op_type=OpType.DROP_NULLS, params={"columns": null_target_cols, "how": how_val})
                step_title = f"Drop rows with nulls (how='{how_val}')"

            elif null_strategy == "Impute with Mean (Average - for Numeric Columns)":
                st.info("Replaces `NaN` with the arithmetic mean of each numeric column.")
                null_op = TransformOp(op_type=OpType.FILL_NULLS, params={"columns": null_target_cols, "strategy": "mean"})
                step_title = f"Impute nulls with column Mean"

            elif null_strategy == "Impute with Median (Middle Value - for Numeric Columns)":
                st.info("Replaces `NaN` with the median, which is resilient to outliers and extreme values.")
                null_op = TransformOp(op_type=OpType.FILL_NULLS, params={"columns": null_target_cols, "strategy": "median"})
                step_title = f"Impute nulls with column Median"

            elif null_strategy == "Impute with Mode (Most Frequent Value - for Categorical/Status)":
                st.info("Replaces `NaN` with the most frequently occurring value in each column.")
                null_op = TransformOp(op_type=OpType.FILL_NULLS, params={"columns": null_target_cols, "strategy": "mode"})
                step_title = f"Impute nulls with column Mode"

            elif null_strategy == "Fill with Custom Constant Value (e.g. 0, 'Unknown')":
                const_type = st.radio("Value Type:", ["Text / String", "Number"], horizontal=True)
                if const_type == "Number":
                    custom_fill_val = st.number_input("Fill Numeric Value", value=0.0)
                else:
                    custom_fill_val = st.text_input("Fill Text Value", value="Unknown")
                null_op = TransformOp(op_type=OpType.FILL_NULLS, params={"columns": null_target_cols, "strategy": "value", "value": custom_fill_val})
                step_title = f"Fill nulls with '{custom_fill_val}'"

            elif null_strategy == "Forward Fill (Propagate Last Known Value)":
                st.info("Carries the last valid observation forward.")
                null_op = TransformOp(op_type=OpType.FILL_NULLS, params={"columns": null_target_cols, "strategy": "ffill"})
                step_title = "Forward fill nulls (ffill)"

            elif null_strategy == "Backward Fill (Propagate Next Known Value)":
                st.info("Carries the next valid observation backward.")
                null_op = TransformOp(op_type=OpType.FILL_NULLS, params={"columns": null_target_cols, "strategy": "bfill"})
                step_title = "Backward fill nulls (bfill)"

            c_null1, c_null2 = st.columns([1, 1])
            with c_null1:
                if st.button("➕ Add Null Handling Step", type="secondary", key="btn_add_null"):
                    if null_op and null_target_cols:
                        step = PipelineStep(
                            id=f"step_{len(st.session_state.pipeline_steps)+1}",
                            title=step_title,
                            op=null_op
                        )
                        st.session_state.pipeline_steps.append(step)
                        st.success(f"Added step: '{step_title}'!")
                        st.rerun()
                    else:
                        st.error("Please select at least one target column.")

            with c_null2:
                if st.checkbox("Preview Null Operation Diff", key="prev_null_diff"):
                    if null_op:
                        _, after_sample, _ = simulate_step(
                            st.session_state.raw_df,
                            null_op,
                            sample_size=10,
                            context_tables=st.session_state.secondary_dfs
                        )
                        st.caption("Preview after applying null handling:")
                        st.dataframe(after_sample.head(5), use_container_width=True)

        with tab_clean:
            op_choice = st.selectbox("Operation Type", [op.value for op in OpType if op not in (OpType.ENGINEER_FEATURE, OpType.JOIN_DATASETS)])
            new_title = st.text_input("Step Title", value=f"Manual {op_choice.replace('_', ' ').title()}")
            selected_cols = st.multiselect("Target Column(s)", options=list(st.session_state.raw_df.columns), key="clean_cols")

            params = {}
            if op_choice == OpType.TRIM_TEXT.value:
                params["columns"] = selected_cols
            elif op_choice == OpType.DROP_NULLS.value:
                params["columns"] = selected_cols
                params["how"] = "any"
            elif op_choice == OpType.STANDARDIZE_CASE.value:
                params["columns"] = selected_cols
                params["case"] = "title"
            elif op_choice == OpType.PARSE_DATES.value:
                params["columns"] = selected_cols
                params["output_format"] = "%Y-%m-%d"
            elif op_choice == OpType.CAST_TYPES.value:
                params["casts"] = {c: "float" for c in selected_cols}

            if st.button("Add Cleaning Step", type="secondary"):
                step = PipelineStep(
                    id=f"step_{len(st.session_state.pipeline_steps)+1}",
                    title=new_title,
                    op=TransformOp(op_type=OpType(op_choice), params=params)
                )
                st.session_state.pipeline_steps.append(step)
                st.success("Cleaning step added!")
                st.rerun()

    with col_plan:
        st.subheader("📋 Pipeline Step Plan")
        if not st.session_state.pipeline_steps:
            st.info("No steps added yet. Accept proposal cards or add custom steps on the left.")
        else:
            for s_idx, step in enumerate(st.session_state.pipeline_steps):
                expander_title = f"{s_idx+1}. {step.title}"
                with st.expander(expander_title, expanded=True):
                    if step.is_custom:
                        st.markdown(
                            f"<div style='background-color:#faf5ff; border-left:4px solid #8a3ffc; padding:8px 10px; margin-bottom:8px; border-radius:4px; font-size:0.88rem;'>"
                            f"<span style='background:#7e22ce; color:white; padding:1px 6px; border-radius:3px; font-size:0.75rem; font-weight:bold;'>Custom AI Tool</span> "
                            f"<strong>Description:</strong> {step.reason or 'User defined transformation'}"
                            + (f"<br><span style='color:#6b21a8; font-size:0.8rem; font-style:italic;'><strong>Prompt:</strong> \"{step.custom_prompt}\"</span>" if step.custom_prompt else "")
                            + f"</div>",
                            unsafe_allow_html=True
                        )
                    elif step.reason:
                        st.caption(f"💡 **Description:** {step.reason}")

                    st.caption(f"⚙️ Op: `{step.op.op_type.value}` | Params: `{step.op.params}`")
                    p_col1, p_col2, p_col3 = st.columns(3)
                    with p_col1:
                        if st.button("⬆️ Up", key=f"up_{s_idx}", disabled=s_idx == 0):
                            st.session_state.pipeline_steps[s_idx - 1], st.session_state.pipeline_steps[s_idx] = (
                                st.session_state.pipeline_steps[s_idx],
                                st.session_state.pipeline_steps[s_idx - 1]
                            )
                            st.rerun()
                    with p_col2:
                        if st.button("⬇️ Down", key=f"down_{s_idx}", disabled=s_idx == len(st.session_state.pipeline_steps) - 1):
                            st.session_state.pipeline_steps[s_idx + 1], st.session_state.pipeline_steps[s_idx] = (
                                st.session_state.pipeline_steps[s_idx],
                                st.session_state.pipeline_steps[s_idx + 1]
                            )
                            st.rerun()
                    with p_col3:
                        if st.button("🗑️ Delete", key=f"del_{s_idx}"):
                            st.session_state.pipeline_steps.pop(s_idx)
                            st.rerun()

        st.markdown("---")
        col_exec_btn1, col_exec_btn2 = st.columns(2)
        with col_exec_btn1:
            if st.button("🚀 Approve & Run Pipeline", type="primary", disabled=len(st.session_state.pipeline_steps) == 0):
                st.session_state.stage = 4
                st.rerun()
        with col_exec_btn2:
            if st.button("⚡ Quick Auto-Approve Top 3"):
                if not st.session_state.pipeline_steps:
                    for top_card in (clean_cards[:1] + feature_cards[:1] + join_cards[:1]):
                        st.session_state.pipeline_steps.append(
                            PipelineStep(
                                id=f"step_{len(st.session_state.pipeline_steps)+1}",
                                title=top_card.title,
                                reason=top_card.reason,
                                op=top_card.op
                            )
                        )
                st.session_state.stage = 4
                st.rerun()

    # =========================================================================
    # EXPANDED FULL-WIDTH VISUALIZATION CANVAS (TAKES UP MAJOR SPACE IN UI)
    # =========================================================================
    if st.session_state.active_preview is not None:
        prev_data = st.session_state.active_preview
        st.markdown("---")
        st.markdown(f"### 🔬 Table Change Visualizer: `{prev_data['title']}`")
        st.caption(f"Reason: {prev_data.get('reason', '')} — Inspect the full table before and after transformation below.")

        # A preview holds one op, or a list of ops for a multi-step request; run them in order on the same sample
        preview_ops = prev_data.get("ops") or [prev_data["op"]]
        preview_sample = st.session_state.raw_df.head(min(len(st.session_state.raw_df), 100)).copy()
        before_df = preview_sample.copy()
        after_df = preview_sample
        metrics_data = {}
        for preview_op in preview_ops:
            after_df, step_metrics = apply_op(after_df, preview_op, st.session_state.secondary_dfs)
            metrics_data[preview_op.op_type.value] = step_metrics

        v_m1, v_m2, v_m3, v_m4, v_m5 = st.columns(5)
        v_m1.metric("Rows In", len(before_df))
        v_m2.metric("Rows Out", len(after_df))
        v_m3.metric("Columns Before", len(before_df.columns))
        v_m4.metric("Columns After", len(after_df.columns))
        delta_cols = len(after_df.columns) - len(before_df.columns)
        v_m5.metric("Net New Columns", f"{'+' if delta_cols > 0 else ''}{delta_cols}")

        viz_tabs = st.tabs([
            "⚡ Transformed Dataset Preview (Full Scrollable View)",
            "🔄 Side-by-Side Comparison (Before vs After)",
            "📊 Transformation Metrics & Column Impact"
        ])

        with viz_tabs[0]:
            st.markdown(f"**Transformed Output Preview ({len(after_df)} Rows, {len(after_df.columns)} Columns):**")
            st.dataframe(after_df, use_container_width=True, height=420)

        with viz_tabs[1]:
            col_b_viz, col_a_viz = st.columns(2)
            with col_b_viz:
                st.markdown("**Original Input Data:**")
                st.dataframe(before_df, use_container_width=True, height=380)
            with col_a_viz:
                st.markdown("**Transformed Output Data:**")
                st.dataframe(after_df, use_container_width=True, height=380)

        with viz_tabs[2]:
            st.markdown("**Operation Details & Metrics:**")
            st.json(metrics_data)

        col_act_p1, col_act_p2 = st.columns([2, 8])
        with col_act_p1:
            if st.button("➕ Accept This Transformation", key="btn_accept_viz", type="primary"):
                for preview_op in preview_ops:
                    st.session_state.pipeline_steps.append(
                        PipelineStep(
                            id=f"step_{len(st.session_state.pipeline_steps)+1}",
                            title=prev_data["title"],
                            reason=prev_data.get("reason", ""),
                            op=preview_op
                        )
                    )
                st.session_state.active_preview = None
                st.success(f"Added '{prev_data['title']}' to pipeline!")
                st.rerun()
        with col_act_p2:
            if st.button("❌ Close Visualizer", key="btn_close_viz"):
                st.session_state.active_preview = None
                st.rerun()


# ==========================================
# STAGE 4: RUN PIPELINE & LIVE PROGRESS
# ==========================================
elif st.session_state.stage == 4:
    st.header("Stage 4: Executing Pipeline")

    plan = PipelinePlan(
        name="Data Pipeline Plan",
        workflow=st.session_state.workflow,
        steps=st.session_state.pipeline_steps
    )

    progress_bar = st.progress(0)
    status_text = st.empty()
    logs_area = st.expander("Execution Logs", expanded=True)

    executor = PipelineExecutor(db_path="data/pipelines.db")
    run_logs = []
    final_df = st.session_state.raw_df
    execution_success = True

    with st.spinner("Executing pipeline steps safely on CPU..."):
        for df_step, event in executor.execute_stream(
            st.session_state.raw_df,
            plan,
            context_tables=st.session_state.secondary_dfs
        ):
            progress_bar.progress(int(event.progress_pct))
            status_text.markdown(f"**Status:** {event.message}")
            run_logs.append(f"[{event.status.upper()}] Step {event.step_index+1}/{event.total_steps}: {event.step_title} -> {event.message}")

            if event.status == "failed":
                execution_success = False
                st.error(f"❌ Error at Step {event.step_index+1}: {event.error_details}")
                break

            final_df = df_step

    st.session_state.current_df = final_df
    st.session_state.run_logs = run_logs
    st.session_state.execution_succeeded = execution_success

    with logs_area:
        for log in run_logs:
            st.text(log)

    if execution_success:
        st.success("🎉 Pipeline executed successfully!")
        executor.save_to_sqlite(final_df, table_name="clean_data")

        if st.button("View Clean Results & Export ⏩", type="primary"):
            st.session_state.stage = 5
            st.rerun()
    else:
        st.warning("Execution stopped due to an error.")
        if st.button("Back to Builder"):
            st.session_state.stage = 3
            st.rerun()


# ==========================================
# STAGE 5: DONE & EXPORT
# ==========================================
elif st.session_state.stage == 5:
    st.header("Stage 5: Pipeline Results & Exports")

    if st.session_state.current_df is not None:
        tab_res_table, tab_res_studio, tab_res_dist, tab_res_quality, tab_res_code = st.tabs([
            "📋 Clean Output Table",
            "🎨 Interactive Visual Studio",
            "📈 Distributions & Heatmaps",
            "✅ Quality & Null Audit",
            "💻 Developer Codebase & Scripts"
        ])

        with tab_res_table:
            st.subheader(f"✨ Clean Output Preview ({len(st.session_state.current_df)} Rows, {len(st.session_state.current_df.columns)} Columns — Scrollable)")
            st.caption("Scroll vertically through the entire cleaned dataset or horizontally across all engineered and joined features.")
            st.dataframe(st.session_state.current_df, use_container_width=True, height=480)

        with tab_res_studio:
            render_interactive_chart_builder(st.session_state.current_df)

        with tab_res_dist:
            render_distribution_insights(st.session_state.current_df)
            st.markdown("---")
            render_correlation_heatmap(st.session_state.current_df)

        with tab_res_quality:
            st.subheader("🔍 Post-Pipeline Cleanliness Audit")
            render_null_distribution_chart(st.session_state.current_df)

        with tab_res_code:
            st.subheader("💻 Standalone Developer Codebase Export")
            st.caption("Export a complete, standalone Python & SQL project to run in your IDE (VS Code, PyCharm), notebook environments, or CI/CD pipelines.")

            current_plan = PipelinePlan(
                name="Data Pipeline Plan",
                workflow=st.session_state.workflow,
                steps=st.session_state.pipeline_steps
            )

            # Generate ZIP bundle
            zip_bytes = build_codebase_zip(
                plan=current_plan,
                raw_df=st.session_state.raw_df,
                secondary_dfs=st.session_state.secondary_dfs,
                workflow=st.session_state.workflow
            )

            st.download_button(
                label="📦 Download Complete Codebase Bundle (.ZIP)",
                data=zip_bytes,
                file_name="pipeline_codebase.zip",
                mime="application/zip",
                type="primary"
            )

            st.markdown("---")
            st.markdown("#### 📂 Codebase File Inspector & Individual Downloads")
            c_tab_py, c_tab_nb, c_tab_sql = st.tabs([
                "🐍 pipeline.py (Python Script)",
                "📓 pipeline_notebook.ipynb (Jupyter Notebook)",
                "🗄️ pipeline_sql.sql (SQL Script)"
            ])

            with c_tab_py:
                sec_names = {t: f"data/{t}.csv" for t in st.session_state.secondary_dfs.keys()}
                py_script_str = generate_python_script(current_plan, secondary_filenames=sec_names)
                st.download_button(
                    "📥 Download pipeline.py",
                    data=py_script_str,
                    file_name="pipeline.py",
                    mime="text/x-python"
                )
                st.code(py_script_str, language="python")

            with c_tab_nb:
                nb_script_str = generate_jupyter_notebook(current_plan)
                st.download_button(
                    "📥 Download pipeline_notebook.ipynb",
                    data=nb_script_str,
                    file_name="pipeline_notebook.ipynb",
                    mime="application/x-ipynb+json"
                )
                st.caption("Interactive Jupyter Notebook JSON preview:")
                st.code(nb_script_str, language="json")

            with c_tab_sql:
                sql_script_str = generate_sql_script(current_plan)
                st.download_button(
                    "📥 Download pipeline_sql.sql",
                    data=sql_script_str,
                    file_name="pipeline_sql.sql",
                    mime="text/x-sql"
                )
                st.code(sql_script_str, language="sql")

        m1, m2, m3 = st.columns(3)
        m1.metric("Final Row Count", len(st.session_state.current_df))
        m2.metric("Final Column Count", len(st.session_state.current_df.columns))
        m3.metric("SQLite Table", "clean_data (in data/pipelines.db)")

        st.markdown("---")
        st.subheader("💾 Download & Export Artifacts")

        col_dl1, col_dl2, col_dl3 = st.columns(3)

        with col_dl1:
            csv_data = st.session_state.current_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download Clean CSV",
                data=csv_data,
                file_name="clean_dataset.csv",
                mime="text/csv"
            )

        with col_dl2:
            parquet_buffer = io.BytesIO()
            st.session_state.current_df.to_parquet(parquet_buffer, index=False)
            st.download_button(
                "📥 Download Clean Parquet",
                data=parquet_buffer.getvalue(),
                file_name="clean_dataset.parquet",
                mime="application/octet-stream"
            )

        with col_dl3:
            plan = PipelinePlan(
                name="Data Pipeline Plan",
                workflow=st.session_state.workflow,
                steps=st.session_state.pipeline_steps
            )
            plan_json_str = json.dumps(plan.model_dump(), indent=2)
            st.download_button(
                "📋 Download Pipeline Plan (JSON)",
                data=plan_json_str,
                file_name="pipeline_plan.json",
                mime="application/json"
            )

        with st.expander("🔍 Query SQLite Table Directly", expanded=False):
            executor = PipelineExecutor(db_path="data/pipelines.db")
            sql_query = st.text_area("SQL Query", value="SELECT * FROM clean_data LIMIT 10")
            if st.button("Run Query"):
                try:
                    df_queried = executor.read_from_sqlite("clean_data", limit=50)
                    st.dataframe(df_queried, use_container_width=True)
                except Exception as e:
                    st.error(f"SQL Error: {e}")

        if st.button("Start New Pipeline 🔄"):
            st.session_state.stage = 1
            st.session_state.raw_df = None
            st.session_state.current_df = None
            st.session_state.secondary_dfs = {}
            st.session_state.secondary_profiles = {}
            st.session_state.pipeline_steps = []
            st.session_state.custom_requests = []
            st.session_state.rec_shown = None
            st.rerun()
