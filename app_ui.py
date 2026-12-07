"""Data Pipeline Assistant - Local On-Device Streamlit Application."""

import html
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
from llm.action_adapter import run_inspection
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
from llm.client import LLMClient, profile_fingerprint
from llm.fallback_engine import FallbackEngine

st.set_page_config(
    page_title="Data Pipeline Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styling
st.markdown("""
<style>
    :root { --ink:#1e293b; --muted:#64748b; --line:#e6e8f2; --brand:#4f46e5; --brand2:#7c3aed; --bg:#f7f8fc; }
    html, body, .stApp, [class*="css"] { font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif; color: var(--ink); }
    .stApp { background: var(--bg); }
    [data-testid="stToolbar"], .stDeployButton, [data-testid="stDeployButton"], [data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1180px; padding-top: 1.2rem; padding-bottom: 4rem; }
    section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--line); }

    /* top bar + stepper */
    .ps-top { display:flex; align-items:center; justify-content:space-between; gap:24px; margin-bottom:1.6rem; }
    .ps-brand { font-size:1.15rem; font-weight:800; letter-spacing:-.01em; background:linear-gradient(135deg,#4f46e5,#c026d3); -webkit-background-clip:text; background-clip:text; color:transparent; white-space:nowrap; }
    .ps-stepper { display:flex; align-items:center; gap:8px; }
    .ps-step { display:flex; align-items:center; gap:8px; font-size:.85rem; font-weight:600; color:#94a3b8; }
    .ps-dot { width:26px; height:26px; border-radius:50%; display:inline-flex; align-items:center; justify-content:center; font-size:.78rem; background:#e8eaf4; color:#64748b; }
    .ps-step.active { color:var(--brand); }
    .ps-step.active .ps-dot { background:linear-gradient(135deg,#4f46e5,#7c3aed); color:#fff; box-shadow:0 4px 12px rgba(79,70,229,.35); }
    .ps-step.done { color:#059669; }
    .ps-step.done .ps-dot { background:#10b981; color:#fff; }
    .ps-bar { width:34px; height:3px; border-radius:2px; background:#e3e6f3; }
    .ps-bar.done { background:#10b981; }

    /* typography */
    .ps-title { font-size:1.75rem; font-weight:800; letter-spacing:-.02em; margin:.1rem 0 .15rem; }
    .ps-sub { color:var(--muted); font-size:.98rem; margin-bottom:1.1rem; }
    .ps-h { font-size:1.05rem; font-weight:700; margin:.2rem 0 .6rem; }
    .ps-muted { color:var(--muted); font-size:.85rem; }

    /* hero */
    .ps-hero { text-align:center; padding:2rem 0 1.8rem; }
    .ps-hero h1 { font-size:4.6rem; font-weight:850; letter-spacing:-.035em; line-height:1.1; margin:0 0 .8rem; background:linear-gradient(135deg,#1e1b4b 0%,#4f46e5 50%,#c026d3 100%); -webkit-background-clip:text; background-clip:text; color:transparent; }
    .ps-hero p { color:var(--muted); font-size:1.6rem; line-height:1.45; max-width:760px; margin:0 auto 2rem; }
    .ps-feature { background:#fff; border:1px solid var(--line); border-radius:18px; padding:20px 18px; text-align:center; box-shadow:0 1px 2px rgba(16,24,40,.04),0 8px 24px rgba(79,70,229,.06); height:100%; }
    .ps-feature .ico { font-size:2.4rem; margin-bottom:6px; }
    .ps-feature b { display:block; font-size:1.3rem; margin-bottom:2px; }
    .ps-feature span { color:var(--muted); font-size:1.05rem; }

    /* cards */
    [class*="st-key-card"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding:1.05rem 1.2rem; box-shadow:0 1px 2px rgba(16,24,40,.04),0 6px 18px rgba(16,24,40,.04); margin-bottom:.7rem; }
    .ps-card-title { font-size:.98rem; font-weight:700; margin-bottom:.5rem; }
    .ps-rec-title { font-size:1rem; font-weight:650; margin:.45rem 0 .15rem; line-height:1.3; min-height:2.6em; }
    .ps-rec-sub { color:var(--muted); font-size:.86rem; line-height:1.4; min-height:2.8em; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }
    .ps-rec-impact { color:#4f46e5; font-size:.8rem; font-weight:600; margin:.4rem 0 .5rem; min-height:1.2em; }

    /* chips */
    .ps-chip { display:inline-block; font-size:.72rem; font-weight:700; padding:2px 10px; border-radius:999px; letter-spacing:.02em; margin-right:6px; }
    .ps-sky { background:#e0f2fe; color:#0369a1; } .ps-amber { background:#fef3c7; color:#b45309; }
    .ps-violet { background:#ede9fe; color:#6d28d9; } .ps-pink { background:#fce7f3; color:#be185d; }
    .ps-green { background:#d1fae5; color:#047857; } .ps-gray { background:#eceff6; color:#475569; }
    .ps-red { background:#fee2e2; color:#b91c1c; } .ps-indigo { background:#e0e7ff; color:#4338ca; }

    /* stat tiles */
    .ps-kpi { min-height:100px; background:#fff; border:1px solid var(--line); border-left:4px solid var(--tone,#4f46e5); border-radius:14px; padding:14px 18px; box-shadow:0 1px 2px rgba(16,24,40,.04); }
    .ps-kpi .v { font-size:1.7rem; font-weight:800; letter-spacing:-.02em; line-height:1.15; }
    .ps-kpi .l { color:var(--muted); font-size:.8rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em; }
    .ps-kpi .s { color:var(--muted); font-size:.78rem; margin-top:2px; }

    .ps-compact .ps-rec-title, .ps-compact .ps-rec-sub, .ps-compact .ps-rec-impact { min-height:0; }
    [class*="st-key-card_upload"], [class*="st-key-card_sample"] { min-height:172px; }
    [class*="st-key-card_step"] .stButton > button, [class*="st-key-card_step"] [data-testid="stPopover"] button { padding:.3rem .1rem; min-height:2.1rem; }

    /* callouts and rows */
    .ps-callout { border-radius:12px; padding:10px 14px; font-size:.92rem; margin:.4rem 0 .6rem; border:1px solid transparent; }
    .ps-callout.info { background:#eef2ff; border-color:#c7d2fe; color:#3730a3; }
    .ps-callout.warn { background:#fffbeb; border-color:#fde68a; color:#92400e; }
    .ps-callout.stop { background:#fef2f2; border-color:#fecaca; color:#991b1b; }
    .ps-callout.ok { background:#ecfdf5; border-color:#a7f3d0; color:#065f46; }
    .ps-empty { border:2px dashed #d5d9ee; border-radius:14px; padding:22px; text-align:center; color:var(--muted); font-size:.92rem; }
    .ps-steprow { display:flex; align-items:center; gap:10px; }
    .ps-num { flex:0 0 auto; width:24px; height:24px; border-radius:50%; background:#eef2ff; color:#4338ca; font-weight:800; font-size:.78rem; display:inline-flex; align-items:center; justify-content:center; }
    .ps-steptitle { font-weight:600; font-size:.92rem; line-height:1.3; }
    .ps-run { display:flex; align-items:center; gap:10px; padding:8px 4px; font-size:.95rem; }

    /* widgets */
    .stButton > button, .stDownloadButton > button { border-radius:10px; font-weight:600; border:1px solid var(--line); background:#fff; color:var(--ink); padding:.45rem 1rem; transition:all .15s ease; }
    .stButton > button:hover, .stDownloadButton > button:hover { border-color:var(--brand); color:var(--brand); transform:translateY(-1px); box-shadow:0 4px 12px rgba(79,70,229,.15); }
    .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"],
    [data-testid="stBaseButton-primary"] { background:linear-gradient(135deg,#4f46e5,#7c3aed) !important; color:#fff !important; border:none !important; }
    .stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover { box-shadow:0 6px 18px rgba(79,70,229,.4); color:#fff !important; }
    .stButton > button:disabled { opacity:.45; transform:none; box-shadow:none; }
    [data-testid="stFileUploaderDropzone"] { border:2px dashed #c7cdea; border-radius:14px; background:#fafaff; }
    button[data-baseweb="tab"] { font-weight:600; }
    div[data-baseweb="tab-highlight"] { background:var(--brand); height:3px; border-radius:3px; }
    [data-testid="stExpander"] { border:1px solid var(--line); border-radius:14px; background:#fff; }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    textarea, [data-baseweb="select"] > div { border-radius:12px !important; }
    [data-testid="stProgress"] > div > div > div { background:linear-gradient(90deg,#4f46e5,#c026d3); }
</style>
""", unsafe_allow_html=True)


def reset_dataset_state():
    """Forget everything tied to the previously loaded primary dataset (plan, requests, shown recommendations)."""
    st.session_state.pipeline_steps = []
    st.session_state.custom_requests = []
    st.session_state.rec_shown = None
    st.session_state.rec_round = 0
    st.session_state.rec_data_sig = None
    st.session_state.active_preview = None
    st.session_state.editing_request_id = None


def resolve_custom_request(prompt: str):
    """Turn a natural-language request into (cards, notice).

    With a model loaded, the fine-tuned model picks one action first. Patch / derive_column become cards;
    clarification, refusal and inspection become a notice the UI shows instead. With no model, or when the model's
    answer fails validation, the rule-based engine handles the request exactly as before."""
    client = st.session_state.llm_client
    action = client.generate_action(st.session_state.raw_df, prompt)
    if action is not None:
        if action.kind in ("patch", "derive_column"):
            return action.cards, None
        if action.kind in ("clarification", "refusal", "inspection"):
            return [], {"kind": action.kind, "text": action.message, "query": action.inspection}
        fallback_note = {"kind": "fallback", "text": action.message, "query": None}
    else:
        fallback_note = None
    cards = client.generate_custom_tool_proposals(
        profile=st.session_state.profile,
        user_prompt=prompt,
        workflow=st.session_state.workflow,
        secondary_tables=st.session_state.secondary_profiles
    )
    if not cards:
        # Say so rather than showing nothing, or an unrelated card
        return cards, {"kind": "unmatched", "text": "I couldn't turn this into a pipeline step. Tap Edit and name the column "
                       "and the action, e.g. \"remove rows where Unit Price is empty\" or \"remove the $ from Unit Price\".",
                       "query": None}
    return cards, fallback_note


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


# ==========================================
# Small UI helpers
# ==========================================
def esc(value) -> str:
    """HTML-escape text once (some card text is already escaped by the action adapter)."""
    return html.escape(html.unescape(str(value)))


def chip(text: str, tone: str = "gray") -> str:
    return f'<span class="ps-chip ps-{tone}">{esc(text)}</span>'


def page_title(title: str, sub: str = ""):
    st.markdown(f'<div class="ps-title">{esc(title)}</div>' + (f'<div class="ps-sub">{esc(sub)}</div>' if sub else ""),
                unsafe_allow_html=True)


def callout(text: str, tone: str = "info"):
    st.markdown(f'<div class="ps-callout {tone}">{esc(text)}</div>', unsafe_allow_html=True)


def kpi_row(items):
    """items: (label, value, color, sub). One stat tile per column."""
    for col, (label, value, color, sub) in zip(st.columns(len(items)), items):
        col.markdown(
            f'<div class="ps-kpi" style="--tone:{color}"><div class="l">{esc(label)}</div>'
            f'<div class="v">{esc(value)}</div>' + (f'<div class="s">{esc(sub)}</div>' if sub else "") + '</div>',
            unsafe_allow_html=True)


def show_df(df, height=None, **kwargs):
    """st.dataframe at full width, across Streamlit versions."""
    if height is not None:
        kwargs["height"] = height
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kwargs)


def rec_html(tag: str, tone: str, title: str, sub: str = "", impact: str = "", compact: bool = False) -> str:
    return (f'<div class="{"ps-compact" if compact else ""}">{chip(tag, tone)}<div class="ps-rec-title">{esc(title)}</div>'
            + (f'<div class="ps-rec-sub">{esc(sub)}</div>' if sub else "")
            + (f'<div class="ps-rec-impact">{esc(impact)}</div>' if impact else "") + '</div>')


ISSUE_WORDS = {
    "unnormalized_name": "messy name", "sentinel_null_values": "placeholders", "numeric_as_text": "numbers as text",
    "date_as_text": "dates as text", "contains_nulls": "missing values", "inconsistent_casing": "mixed casing",
    "leading_trailing_whitespace": "extra spaces",
}


def issue_summary(prof: DatasetProfile):
    """Short chips for what is wrong with a dataset: (label, count)."""
    counts = {}
    for col in prof.columns:
        for tag in col.issues:
            if tag in ISSUE_WORDS:
                counts[ISSUE_WORDS[tag]] = counts.get(ISSUE_WORDS[tag], 0) + 1
    if prof.duplicate_rows:
        counts["duplicate rows"] = prof.duplicate_rows
    return sorted(counts.items(), key=lambda kv: -kv[1])


def full_reset():
    reset_dataset_state()
    st.session_state.stage = 1
    st.session_state.raw_df = None
    st.session_state.current_df = None
    st.session_state.profile = None
    st.session_state.secondary_dfs = {}
    st.session_state.secondary_profiles = {}
    st.session_state.run_logs = []
    st.session_state.execution_succeeded = False
    st.session_state.primary_upload_name = None
    st.session_state.data_label = None


# ==========================================
# Top bar, stepper and sidebar
# ==========================================
STEPS = [(1, "Start"), (2, "Data"), (3, "Build"), (4, "Run"), (5, "Export")]
current_stage = st.session_state.stage
stepper = []
for i, (num, name) in enumerate(STEPS):
    state = "done" if current_stage > num else "active" if current_stage == num else "todo"
    stepper.append(f'<div class="ps-step {state}"><span class="ps-dot">{"✓" if state == "done" else num}</span><span>{name}</span></div>')
    if i < len(STEPS) - 1:
        stepper.append(f'<div class="ps-bar {"done" if current_stage > num else ""}"></div>')
st.markdown(f'<div class="ps-top"><div class="ps-brand">⚡ Pipeline Assistant</div>'
            f'<div class="ps-stepper">{"".join(stepper)}</div></div>', unsafe_allow_html=True)

# Auto-scroll to top when transitioning to a new stage/step of the pipeline
if st.session_state.get("last_viewed_stage") != st.session_state.stage:
    st.session_state.last_viewed_stage = st.session_state.stage
    scroll_to_top(st.session_state.stage)

with st.sidebar:
    ai_on = st.session_state.llm_client.model is not None
    st.markdown(chip("● AI model on" if ai_on else "● Rules only", "green" if ai_on else "gray"), unsafe_allow_html=True)
    with st.expander("Model details"):
        st.caption(st.session_state.llm_client.backend_status)
    if st.session_state.stage > 1:
        # Leaving the run/export pages goes back to the builder (stage 4 would just run the pipeline again)
        if st.button("← Back", key="btn_back", use_container_width=True):
            st.session_state.stage = 3 if st.session_state.stage >= 4 else st.session_state.stage - 1
            st.rerun()
    if st.button("Start over", key="btn_reset", use_container_width=True):
        full_reset()
        st.rerun()


# ==========================================
# STAGE 1: START
# ==========================================
if st.session_state.stage == 1:
    st.markdown('<div style="height:9vh"></div>', unsafe_allow_html=True)  # vertically centre the landing content
    st.markdown("""
    <div class="ps-hero">
        <h1>Clean your data<br>by describing it</h1>
        <p>Upload a file, say what you want, export the code. Everything runs on your computer.</p>
    </div>
    """, unsafe_allow_html=True)
    _, mid, _ = st.columns([2, 1.3, 2])
    with mid:
        if st.button("Get started →", type="primary", use_container_width=True, key="btn_start_etl"):
            st.session_state.workflow = WorkflowType.ETL
            st.session_state.stage = 2
            st.rerun()
    st.write("")
    for col, (ico, name, text) in zip(st.columns(4), [
        ("🧹", "Clean", "Spaces, duplicates, formats"),
        ("✨", "Create", "New columns from a sentence"),
        ("🔗", "Join", "Combine your tables"),
        ("📦", "Export", "Python, SQL, notebook"),
    ]):
        col.markdown(f'<div class="ps-feature"><div class="ico">{ico}</div><b>{name}</b><span>{text}</span></div>',
                     unsafe_allow_html=True)


# ==========================================
# STAGE 2: DATA
# ==========================================
elif st.session_state.stage == 2:
    page_title("Bring your data", "CSV, JSON, Excel or Parquet")

    col_up, col_sample = st.columns([3, 2], gap="large")
    with col_up:
        with st.container(key="card_upload"):
            st.markdown('<div class="ps-card-title">Upload a file</div>', unsafe_allow_html=True)
            uploaded_file = st.file_uploader("Dataset file", type=["csv", "json", "jsonl", "xlsx", "xls", "parquet"],
                                             key="primary_up", label_visibility="collapsed")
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
                    st.session_state.data_label = uploaded_file.name
                    reset_dataset_state()
    with col_sample:
        with st.container(key="card_sample"):
            st.markdown('<div class="ps-card-title">No file? Try a sample</div>', unsafe_allow_html=True)
            domain_choice = st.selectbox("Sample dataset", ["Healthcare", "Finance & Banking", "Sports Analytics", "E-Commerce & Retail"],
                                         key="sample_domain", label_visibility="collapsed")
            if st.button("Load sample", key="btn_load_sample", use_container_width=True):
                p_df, s_dict = get_domain_demo_data(domain_choice, n_rows=520)
                st.session_state.raw_df = p_df
                st.session_state.current_df = p_df.copy()
                st.session_state.profile = profile_dataset(p_df)
                st.session_state.secondary_dfs = s_dict
                st.session_state.secondary_profiles = {k: profile_dataset(v) for k, v in s_dict.items()}
                st.session_state.primary_upload_name = None
                st.session_state.data_label = f"{domain_choice} sample"
                reset_dataset_state()
                st.toast(f"{domain_choice} sample loaded", icon="✅")

    with st.expander("＋ Join another table (optional)"):
        sec_file = st.file_uploader("Second table", type=["csv", "json", "jsonl", "xlsx", "xls", "parquet"],
                                    key="sec_up", label_visibility="collapsed")
        if sec_file is not None:
            s_df = load_dataset_from_file(sec_file, sec_file.name)
            t_name = os.path.splitext(sec_file.name)[0]
            st.session_state.secondary_dfs[t_name] = s_df
            st.session_state.secondary_profiles[t_name] = profile_dataset(s_df)
            st.toast(f"Table {t_name} added", icon="🔗")

    if st.session_state.raw_df is not None:
        prof: DatasetProfile = st.session_state.profile
        raw = st.session_state.raw_df
        label = st.session_state.get("data_label") or "your data"
        st.write("")
        st.markdown(chip("✓ Loaded", "green") + f"<b>{esc(label)}</b>"
                    + "".join(chip(f"+ {name}", "violet") for name in st.session_state.secondary_dfs), unsafe_allow_html=True)
        st.write("")
        kpi_row([
            ("Rows", f"{prof.row_count:,}", "#4f46e5", ""),
            ("Columns", f"{prof.column_count}", "#0ea5e9", ""),
            ("Duplicates", f"{prof.duplicate_rows:,}", "#f59e0b" if prof.duplicate_rows else "#10b981", ""),
            ("Missing cells", f"{prof.total_null_cells:,}", "#ec4899" if prof.total_null_cells else "#10b981", ""),
        ])
        issues = issue_summary(prof)
        st.markdown(
            '<div style="margin:.9rem 0 .4rem">' + ("".join(chip(f"{count} · {name}", "amber") for name, count in issues)
                                                   if issues else chip("✓ Looks clean", "green")) + '</div>',
            unsafe_allow_html=True)

        tab_preview, tab_cols, tab_missing = st.tabs(["Preview", "Columns", "Missing"])
        with tab_preview:
            show_df(raw, height=380)
        with tab_cols:
            show_df(pd.DataFrame([{
                "Column": c.name, "Type": c.dtype, "Missing": float(c.null_pct), "Unique": c.unique_count,
                "Issues": " · ".join(ISSUE_WORDS.get(t, t) for t in c.issues) or "clean",
            } for c in prof.columns]), height=340, hide_index=True, column_config={
                "Missing": st.column_config.ProgressColumn("Missing", min_value=0, max_value=100, format="%.0f%%")})
        with tab_missing:
            render_null_distribution_chart(raw)

        if st.session_state.secondary_dfs:
            with st.expander(f"🔗 Tables to join · {len(st.session_state.secondary_dfs)}"):
                for tab, (s_name, s_table) in zip(st.tabs(list(st.session_state.secondary_dfs)),
                                                  st.session_state.secondary_dfs.items()):
                    with tab:
                        st.caption(f"{len(s_table):,} rows · {len(s_table.columns)} columns")
                        show_df(s_table, height=260)

        st.write("")
        _, right = st.columns([4, 1])
        with right:
            if st.button("Continue →", type="primary", use_container_width=True, key="btn_continue_data"):
                st.session_state.stage = 3
                st.rerun()


# ==========================================
# STAGE 3: BUILD
# ==========================================
elif st.session_state.stage == 3:
    if st.session_state.raw_df is None:
        page_title("Build your pipeline")
        callout("Load some data first.", "warn")
        if st.button("← Back to data", key="btn_to_data"):
            st.session_state.stage = 2
            st.rerun()
        st.stop()

    page_title("Build your pipeline")

    # Live preview: always the original data
    original_sample = st.session_state.raw_df.head(min(len(st.session_state.raw_df), 20)).copy()
    st.markdown(f'<div class="ps-h">🔬 Live preview {chip("Original data", "gray")}</div>', unsafe_allow_html=True)
    show_df(original_sample, height=280)

    # Changes: the data after each step of the pipeline, applied cumulatively
    steps_now = st.session_state.pipeline_steps
    st.markdown(f'<div class="ps-h">🧪 Changes {chip(str(len(steps_now)), "indigo") if steps_now else ""}</div>',
                unsafe_allow_html=True)
    if not steps_now:
        st.markdown('<div class="ps-muted">Add a change and its result shows up here.</div>', unsafe_allow_html=True)
    change_data = original_sample
    for change_idx, change_step in enumerate(steps_now):
        before_cols, before_rows = len(change_data.columns), len(change_data)
        try:
            change_data, _ = apply_op(change_data, change_step.op, st.session_state.secondary_dfs)
        except Exception as change_exc:
            callout(f"Step {change_idx + 1} ({change_step.title.replace('[Custom Tool] ', '')}) could not be applied: {change_exc}", "warn")
            break
        with st.expander(f"{change_idx + 1}. {change_step.title.replace('[Custom Tool] ', '')}", expanded=change_idx == len(steps_now) - 1):
            st.markdown(chip(f"{before_rows} → {len(change_data)} rows", "gray")
                        + chip(f"{before_cols} → {len(change_data.columns)} columns", "gray"), unsafe_allow_html=True)
            show_df(change_data, height=240)

    # ---- Custom requests: plain-English prompts, above the suggestions ----
    with st.container(key="card_ask"):
        st.markdown('<div class="ps-card-title">✍️ Ask for a change</div>', unsafe_allow_html=True)
        prompt_key = f"ai_custom_prompt_area_{st.session_state.custom_prompt_counter}"
        custom_prompt_input = st.text_area(
            "Your request", key=prompt_key, height=84, label_visibility="collapsed",
            placeholder="e.g. remove extra spaces from names, or add a column for price × quantity")
        if st.button("Add request", type="primary", key="btn_gen_custom_tool"):
            if not custom_prompt_input.strip():
                st.toast("Type a request first", icon="✍️")
            else:
                with st.spinner("Thinking…"):
                    synthesized_cards, notice = resolve_custom_request(custom_prompt_input)
                st.session_state.custom_requests.append({
                    "id": f"req_{uuid.uuid4().hex[:6]}",
                    "prompt": custom_prompt_input,
                    "cards": synthesized_cards,
                    "notice": notice
                })
                # Advancing the counter gives the text area a new key, which clears it for the next request
                st.session_state.custom_prompt_counter += 1
                st.rerun()

    for req in list(st.session_state.custom_requests):
        is_editing = st.session_state.editing_request_id == req["id"]
        with st.container(key=f"card_req_{req['id']}"):
            if is_editing:
                edited_prompt = st.text_area("Edit request", value=req["prompt"], key=f"edit_area_{req['id']}",
                                             height=84, label_visibility="collapsed")
                col_e1, col_e2, _ = st.columns([1, 1, 3])
                with col_e1:
                    if st.button("Save", key=f"btn_save_{req['id']}", type="primary", use_container_width=True):
                        if not edited_prompt.strip():
                            st.toast("Type a request first", icon="✍️")
                        else:
                            with st.spinner("Thinking…"):
                                new_cards, new_notice = resolve_custom_request(edited_prompt)
                            # Replace the request in place so its position in the list is kept
                            for r in st.session_state.custom_requests:
                                if r["id"] == req["id"]:
                                    r["prompt"] = edited_prompt
                                    r["cards"] = new_cards
                                    r["notice"] = new_notice
                            st.session_state.editing_request_id = None
                            # Any open preview of this request is now stale
                            if st.session_state.active_preview and st.session_state.active_preview.get("id") == f"custom_{req['id']}":
                                st.session_state.active_preview = None
                            st.rerun()
                with col_e2:
                    if st.button("Cancel", key=f"btn_cancel_{req['id']}", use_container_width=True):
                        st.session_state.editing_request_id = None
                        st.rerun()
                continue

            st.markdown(f'{chip("Request", "pink")}<b>{esc(req["prompt"])}</b>', unsafe_allow_html=True)
            notice = req.get("notice")
            if notice:
                if notice["kind"] == "clarification":
                    callout(f"{notice['text']} Tap Edit to add the detail.", "info")
                elif notice["kind"] == "refusal":
                    callout(notice["text"], "stop")
                elif notice["kind"] == "unmatched":
                    callout(notice["text"], "warn")
                elif notice["kind"] == "fallback":
                    callout("The AI couldn't make this a safe change, so these are rule-based guesses. "
                            "Check them, or Edit to rephrase.", "warn")
                elif notice["kind"] == "inspection":
                    show_df(run_inspection(st.session_state.raw_df, notice["query"]), height=240)
            for card_item in req["cards"]:
                st.markdown(rec_html("Custom", "pink", card_item.title, card_item.reason, card_item.measured_impact, compact=True),
                            unsafe_allow_html=True)

            preview_id = f"custom_{req['id']}"
            is_c_active = (st.session_state.active_preview is not None
                           and st.session_state.active_preview.get("id") == preview_id)
            has_cards = bool(req["cards"])
            action_cols = st.columns(4)
            b_add, b_prev, b_edit, b_del = action_cols if has_cards else (None, None, action_cols[0], action_cols[1])
            if has_cards:
                with b_add:
                    if st.button("＋ Add to plan", key=f"btn_accept_{req['id']}", type="primary", use_container_width=True):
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
                        if is_c_active:
                            st.session_state.active_preview = None
                        st.rerun()
                with b_prev:
                    if st.button("Hide preview" if is_c_active else "Preview", key=f"btn_prev_{req['id']}", use_container_width=True):
                        if is_c_active:
                            st.session_state.active_preview = None
                        else:
                            # Preview every step of the request, applied in order
                            st.session_state.active_preview = {
                                "id": preview_id,
                                "title": f"{req['prompt'][:60]}",
                                "reason": f"{len(req['cards'])} step(s): " + "; ".join(c.title for c in req["cards"]),
                                "op": req["cards"][0].op,
                                "ops": [c.op for c in req["cards"]]
                            }
                        st.rerun()
            with b_edit:
                if st.button("Edit", key=f"btn_edit_{req['id']}", use_container_width=True):
                    st.session_state.editing_request_id = req["id"]
                    st.rerun()
            with b_del:
                if st.button("Remove", key=f"btn_remove_{req['id']}", use_container_width=True):
                    st.session_state.custom_requests = [r for r in st.session_state.custom_requests if r["id"] != req["id"]]
                    if is_c_active:
                        st.session_state.active_preview = None
                    st.rerun()

    # ---- Full-width before/after view for a previewed request ----
    if st.session_state.active_preview is not None:
        prev_data = st.session_state.active_preview
        # A preview holds one op, or a list of ops for a multi-step request; run them in order on the same sample
        preview_ops = prev_data.get("ops") or [prev_data["op"]]
        preview_sample = st.session_state.raw_df.head(min(len(st.session_state.raw_df), 100)).copy()
        before_df = preview_sample.copy()
        after_df = preview_sample
        metrics_data = {}
        preview_error = None
        try:
            for preview_op in preview_ops:
                after_df, step_metrics = apply_op(after_df, preview_op, st.session_state.secondary_dfs)
                metrics_data[preview_op.op_type.value] = step_metrics
        except Exception as preview_exc:
            preview_error = str(preview_exc)

        with st.container(key="card_viz"):
            st.markdown(f'<div class="ps-h">👁 Preview · {esc(prev_data["title"])}</div>', unsafe_allow_html=True)
            if preview_error:
                callout(f"This change could not be previewed: {preview_error}", "warn")
            else:
                delta_cols = len(after_df.columns) - len(before_df.columns)
                kpi_row([
                    ("Rows", f"{len(before_df)} → {len(after_df)}", "#4f46e5", ""),
                    ("Columns", f"{len(before_df.columns)} → {len(after_df.columns)}", "#0ea5e9",
                     f"{'+' if delta_cols > 0 else ''}{delta_cols} new" if delta_cols else ""),
                ])
                viz_after, viz_compare, viz_details = st.tabs(["After", "Before & after", "Details"])
                with viz_after:
                    show_df(after_df, height=360)
                with viz_compare:
                    col_b_viz, col_a_viz = st.columns(2)
                    with col_b_viz:
                        st.caption("Before")
                        show_df(before_df, height=340)
                    with col_a_viz:
                        st.caption("After")
                        show_df(after_df, height=340)
                with viz_details:
                    st.json(metrics_data)
            if st.button("Close preview", key="btn_close_viz"):
                st.session_state.active_preview = None
                st.rerun()

    # ---- Suggestions ----
    # Full candidate pool per section; each refresh moves to the next window of it so the set keeps changing
    REC_WINDOW = 4
    data_sig = profile_fingerprint(st.session_state.profile, st.session_state.secondary_profiles)
    if st.session_state.get("rec_data_sig") != data_sig:
        # The data changed since the recommendations were last shown: never carry them over
        st.session_state.rec_data_sig = data_sig
        st.session_state.rec_shown = None
        st.session_state.rec_round = 0
    pool_args = dict(
        profile=st.session_state.profile,
        workflow=st.session_state.workflow,
        applied_steps=st.session_state.pipeline_steps,
        user_instruction="",
        secondary_tables=st.session_state.secondary_profiles,
    )
    st.session_state.llm_pool_key = st.session_state.llm_client.start_model_pool(**pool_args)
    pool = st.session_state.llm_client.get_model_pool(st.session_state.llm_pool_key)

    @st.fragment(run_every=2)
    def show_pool_progress():
        status = st.session_state.llm_client.get_pool_status(st.session_state.llm_pool_key)
        if status["state"] == "running":
            st.markdown(chip("✨ finding more ideas…", "indigo"), unsafe_allow_html=True)
        elif st.session_state.get("llm_pool_reported") != st.session_state.llm_pool_key:
            st.session_state.llm_pool_reported = st.session_state.llm_pool_key
            st.rerun()

    def window_of(cards: List[ProposalCard], round_idx: int) -> List[ProposalCard]:
        # Ideas already in the pipeline are not offered again
        taken = {f"{s.op.op_type.value}|{json.dumps(s.op.params, sort_keys=True, default=str)}"
                 for s in st.session_state.pipeline_steps}
        cards = [c for c in cards if f"{c.op.op_type.value}|{json.dumps(c.op.params, sort_keys=True, default=str)}" not in taken]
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

    col_build, col_plan = st.columns([7, 3], gap="large")

    with col_build:
        head_l, head_r = st.columns([3, 2])
        with head_l:
            st.markdown('<div class="ps-h">💡 Suggestions</div>', unsafe_allow_html=True)
        with head_r:
            show_pool_progress()

        rec_tab_clean, rec_tab_feat, rec_tab_join = st.tabs([
            f"🧹 Clean · {len(clean_cards)}",
            f"✨ Features · {len(feature_cards)}",
            f"🔗 Joins · {len(join_cards)}",
        ])

        def render_proposal_card_deck(section_key: str, source_pool: List[ProposalCard], tag: str, tone: str):
            cards = st.session_state.rec_shown[section_key]
            if st.button("↻ Show other ideas", key=f"refresh_{section_key}"):
                st.session_state.rec_round += 1
                st.session_state.rec_shown[section_key] = window_of(source_pool, st.session_state.rec_round)
                st.rerun()
            if not cards:
                st.markdown('<div class="ps-empty">Nothing to suggest here for this data.</div>', unsafe_allow_html=True)
                return
            for row_start in range(0, len(cards), 2):
                for col, idx in zip(st.columns(2), range(row_start, min(row_start + 2, len(cards)))):
                    card = cards[idx]
                    with col, st.container(key=f"card_rec_{section_key}_{idx}"):
                        st.markdown(rec_html(tag, tone, card.title, card.reason, card.measured_impact), unsafe_allow_html=True)
                        c_add, c_del = st.columns([4, 1])
                        with c_add:
                            if st.button("＋ Add", key=f"accept_{section_key}_{card.id}_{idx}", type="primary", use_container_width=True):
                                st.session_state.pipeline_steps.append(PipelineStep(
                                    id=f"step_{len(st.session_state.pipeline_steps)+1}",
                                    title=card.title,
                                    reason=card.reason,
                                    op=card.op
                                ))
                                st.session_state.rec_shown[section_key] = [c for c in cards if c.id != card.id]
                                st.rerun()
                        with c_del:
                            if st.button("✕", key=f"del_{section_key}_{card.id}_{idx}", help="Dismiss", use_container_width=True):
                                st.session_state.rec_shown[section_key] = [c for c in cards if c.id != card.id]
                                st.rerun()

        with rec_tab_clean:
            render_proposal_card_deck("clean", pool.get("clean", []), "Clean", "sky")
        with rec_tab_feat:
            render_proposal_card_deck("feat", pool.get("features", []), "Feature", "amber")
        with rec_tab_join:
            render_proposal_card_deck("join", pool.get("join", []), "Join", "violet")

    with col_plan:
        steps = st.session_state.pipeline_steps
        st.markdown(f'<div class="ps-h">📋 Your pipeline {chip(str(len(steps)), "indigo") if steps else ""}</div>', unsafe_allow_html=True)
        if not steps:
            st.markdown('<div class="ps-empty">Nothing yet.<br>Add suggestions or requests.</div>', unsafe_allow_html=True)
        for s_idx, step in enumerate(steps):
            with st.container(key=f"card_step_{s_idx}"):
                shown_title = step.title.replace("[Custom Tool] ", "")
                st.markdown(f'<div class="ps-steprow"><span class="ps-num">{s_idx+1}</span>'
                            f'<span class="ps-steptitle">{esc(shown_title)}</span></div>'
                            + (f'<div style="margin-top:6px">{chip("Custom", "pink")}</div>' if step.is_custom else ""),
                            unsafe_allow_html=True)
                p1, p2, p3, p4 = st.columns([1, 1, 1, 1])
                with p1:
                    if st.button("↑", key=f"up_{s_idx}", disabled=s_idx == 0, help="Move up", use_container_width=True):
                        steps[s_idx - 1], steps[s_idx] = steps[s_idx], steps[s_idx - 1]
                        st.rerun()
                with p2:
                    if st.button("↓", key=f"down_{s_idx}", disabled=s_idx == len(steps) - 1, help="Move down", use_container_width=True):
                        steps[s_idx + 1], steps[s_idx] = steps[s_idx], steps[s_idx + 1]
                        st.rerun()
                with p3:
                    if st.button("✕", key=f"del_{s_idx}", help="Remove", use_container_width=True):
                        steps.pop(s_idx)
                        st.rerun()
                with p4:
                    with st.popover("⋯", help="Details", use_container_width=True):
                        if step.reason:
                            st.write(step.reason)
                        if step.custom_prompt:
                            st.caption(f"Your request: “{step.custom_prompt}”")
                        st.code(f"{step.op.op_type.value}\n{json.dumps(step.op.params, indent=2, default=str)}", language="json")

        if st.button("Run pipeline →", type="primary", disabled=len(steps) == 0, use_container_width=True, key="btn_run"):
            st.session_state.stage = 4
            st.rerun()
        if st.button("Auto-pick & run", key="btn_autopick", use_container_width=True,
                     help="Use the top clean, feature and join suggestions"):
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


# ==========================================
# STAGE 4: RUN
# ==========================================
elif st.session_state.stage == 4:
    page_title("Running your pipeline")

    plan = PipelinePlan(
        name="Data Pipeline Plan",
        workflow=st.session_state.workflow,
        steps=st.session_state.pipeline_steps
    )

    progress_bar = st.progress(0)
    status_text = st.empty()
    steps_area = st.empty()

    executor = PipelineExecutor(db_path="data/pipelines.db")
    run_logs = []
    step_rows = {}
    final_df = st.session_state.raw_df
    execution_success = True
    failure_message = ""

    def draw_steps():
        icons = {"success": "✅", "failed": "❌", "skipped": "⏭️", "started": "⏳"}
        steps_area.markdown("".join(
            f'<div class="ps-run">{icons.get(status, "•")}<span>{esc(title)}</span></div>'
            for _, (title, status) in sorted(step_rows.items())), unsafe_allow_html=True)

    for df_step, event in executor.execute_stream(
        st.session_state.raw_df,
        plan,
        context_tables=st.session_state.secondary_dfs
    ):
        progress_bar.progress(int(event.progress_pct))
        status_text.markdown(f'<div class="ps-muted">{esc(event.message)}</div>', unsafe_allow_html=True)
        run_logs.append(f"[{event.status.upper()}] Step {event.step_index+1}/{event.total_steps}: {event.step_title} -> {event.message}")
        if event.step_title:
            step_rows[event.step_index] = (event.step_title.replace("[Custom Tool] ", ""), event.status)
            draw_steps()

        if event.status == "failed":
            execution_success = False
            failure_message = f"Step {event.step_index+1} failed: {event.error_details}"
            break

        final_df = df_step

    status_text.empty()
    st.session_state.current_df = final_df
    st.session_state.run_logs = run_logs
    st.session_state.execution_succeeded = execution_success

    with st.expander("Logs"):
        for log in run_logs:
            st.text(log)

    if execution_success:
        executor.save_to_sqlite(final_df, table_name="clean_data")
        callout(f"Done. {len(st.session_state.raw_df):,} → {len(final_df):,} rows, {len(final_df.columns)} columns.", "ok")
        if st.button("See results →", type="primary", key="btn_results"):
            st.session_state.stage = 5
            st.rerun()
    else:
        callout(failure_message or "The pipeline stopped because of an error.", "stop")
        if st.button("← Back to builder", key="btn_back_builder"):
            st.session_state.stage = 3
            st.rerun()


# ==========================================
# STAGE 5: EXPORT
# ==========================================
elif st.session_state.stage == 5:
    page_title("Your clean data")

    if st.session_state.current_df is not None:
        out_df = st.session_state.current_df
        raw_df = st.session_state.raw_df
        d_rows, d_cols = len(out_df) - len(raw_df), len(out_df.columns) - len(raw_df.columns)
        kpi_row([
            ("Rows", f"{len(out_df):,}", "#4f46e5", f"{d_rows:+,} vs original" if d_rows else "unchanged"),
            ("Columns", f"{len(out_df.columns)}", "#0ea5e9", f"{d_cols:+d} vs original" if d_cols else "unchanged"),
            ("Steps applied", f"{len(st.session_state.pipeline_steps)}", "#10b981", ""),
        ])
        st.write("")

        current_plan = PipelinePlan(
            name="Data Pipeline Plan",
            workflow=st.session_state.workflow,
            steps=st.session_state.pipeline_steps
        )
        zip_bytes = build_codebase_zip(
            plan=current_plan,
            raw_df=st.session_state.raw_df,
            secondary_dfs=st.session_state.secondary_dfs,
            workflow=st.session_state.workflow
        )
        parquet_buffer = io.BytesIO()
        out_df.to_parquet(parquet_buffer, index=False)
        dl1, dl2, dl3, dl4 = st.columns(4)
        with dl1:
            st.download_button("⬇ CSV", data=out_df.to_csv(index=False).encode("utf-8"),
                               file_name="clean_dataset.csv", mime="text/csv", type="primary", use_container_width=True)
        with dl2:
            st.download_button("⬇ Parquet", data=parquet_buffer.getvalue(), file_name="clean_dataset.parquet",
                               mime="application/octet-stream", use_container_width=True)
        with dl3:
            st.download_button("⬇ Code (.zip)", data=zip_bytes, file_name="pipeline_codebase.zip",
                               mime="application/zip", use_container_width=True)
        with dl4:
            st.download_button("⬇ Plan (.json)", data=json.dumps(current_plan.model_dump(), indent=2),
                               file_name="pipeline_plan.json", mime="application/json", use_container_width=True)
        st.write("")

        tab_res_table, tab_res_charts, tab_res_quality, tab_res_code = st.tabs(["Table", "Charts", "Quality", "Code"])

        with tab_res_table:
            show_df(out_df, height=460)

        with tab_res_charts:
            render_interactive_chart_builder(out_df)
            st.markdown("---")
            render_distribution_insights(out_df)
            st.markdown("---")
            render_correlation_heatmap(out_df)

        with tab_res_quality:
            render_null_distribution_chart(out_df)

        with tab_res_code:
            c_tab_py, c_tab_nb, c_tab_sql = st.tabs(["Python", "Notebook", "SQL"])
            with c_tab_py:
                sec_names = {t: f"data/{t}.csv" for t in st.session_state.secondary_dfs.keys()}
                py_script_str = generate_python_script(current_plan, secondary_filenames=sec_names)
                st.download_button("⬇ pipeline.py", data=py_script_str, file_name="pipeline.py", mime="text/x-python")
                st.code(py_script_str, language="python")
            with c_tab_nb:
                nb_script_str = generate_jupyter_notebook(current_plan)
                st.download_button("⬇ pipeline_notebook.ipynb", data=nb_script_str,
                                   file_name="pipeline_notebook.ipynb", mime="application/x-ipynb+json")
                st.code(nb_script_str, language="json")
            with c_tab_sql:
                sql_script_str = generate_sql_script(current_plan)
                st.download_button("⬇ pipeline_sql.sql", data=sql_script_str, file_name="pipeline_sql.sql", mime="text/x-sql")
                st.code(sql_script_str, language="sql")

        with st.expander("Saved database table"):
            st.caption("The result is also saved as clean_data in data/pipelines.db.")
            if st.button("Show first 50 rows", key="btn_show_db"):
                try:
                    show_df(PipelineExecutor(db_path="data/pipelines.db").read_from_sqlite("clean_data", limit=50))
                except Exception as e:
                    callout(f"Could not read the table: {e}", "stop")

        st.write("")
        if st.button("Start a new pipeline", key="btn_new_pipeline"):
            full_reset()
            st.rerun()
