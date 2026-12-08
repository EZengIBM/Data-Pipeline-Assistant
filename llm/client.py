"""Local ETL model client with Gemma 4 E2B GGUF support and deterministic fallback."""

import glob
import hashlib
import json
import os
import re
import threading
from typing import Any, Dict, List, Optional
import pandas as pd

from core.schema import (
    DatasetProfile,
    OpType,
    PipelineStep,
    ProposalCard,
    WorkflowType
)
from llm.candidates import build_candidate_pool
from llm.fallback_engine import FallbackEngine
from llm.server_backend import find_server_binary, get_shared_model
from llm.prompts import (
    ETL_SYSTEM_PROMPT,
    build_pipeline_proposal_user_prompt,
    column_value_samples
)
from llm.validation import (
    extract_json_from_llm_response,
    validate_and_sanitize_proposals
)

try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False

BASE_MODEL_GGUF = "gemma-4-E2B-it-Q4_K_M.gguf"
ETL_LORA_GGUF = "gemma4-e2b-etl-lora.gguf"


POOL_SECTIONS = ("clean", "features", "join")


def classify_section(card: ProposalCard) -> str:
    """Route a card to its UI section by op type, ignoring the model's free-text category."""
    if card.op.op_type == OpType.JOIN_DATASETS:
        return "join"
    if card.op.op_type == OpType.ENGINEER_FEATURE:
        return "features"
    return "clean"


def card_signature(card: ProposalCard) -> str:
    """Identity of what a card does, so repeated model proposals collapse to one card."""
    return f"{card.op.op_type.value}|{json.dumps(card.op.params, sort_keys=True, default=str)}"


def merge_into_pool(pool: Dict[str, List[ProposalCard]], new_cards: List[ProposalCard]) -> int:
    """Add unseen cards to their section in place. Returns how many were added."""
    seen = {card_signature(c) for cards in pool.values() for c in cards}
    added = 0
    for card in new_cards:
        sig = card_signature(card)
        if sig in seen:
            continue
        seen.add(sig)
        pool[classify_section(card)].append(card)
        added += 1
    return added


def profile_fingerprint(profile: DatasetProfile, secondary_tables: Optional[Dict[str, DatasetProfile]] = None) -> str:
    """Identity of the data being profiled: column names, types, issues and counts, plus the secondary tables.

    Row and column counts alone are not enough: two different datasets can share them (e.g. two 520-row samples)."""
    def table_part(p: DatasetProfile):
        return [p.row_count, p.duplicate_rows, p.total_null_cells,
                [[c.name, c.dtype, c.null_count, c.unique_count, sorted(c.issues)] for c in p.columns]]
    payload = [table_part(profile),
               {name: table_part(sec) for name, sec in sorted((secondary_tables or {}).items())}]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class LLMClient:
    """Manages local model inference, LoRA adapters, memory caching, and fallback routing."""

    def __init__(self, models_dir: str = "models", use_lora: bool = True):
        self.models_dir = models_dir
        self.use_lora = use_lora  # False loads the plain base model, e.g. to score it against the fine-tuned one
        os.makedirs(models_dir, exist_ok=True)
        self.model = None
        self.etl_lora_active = False
        self.current_workflow: WorkflowType = WorkflowType.ETL
        self._cache: Dict[str, List[ProposalCard]] = {}
        self._cat_cache: Dict[str, Dict[str, List[ProposalCard]]] = {}
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._pools: Dict[str, Dict[str, List[ProposalCard]]] = {}
        self._pool_status: Dict[str, Dict[str, Any]] = {}
        self.backend_status = "Fallback Engine (Active)"
        self._initialize_local_model()

    @property
    def _proposal_model(self):
        """Model used by the older proposal-array prompts (pool, categorized and single custom proposals).

        The ETL LoRA is trained on typed single actions only, so while it is loaded those prompts stay on the
        rule engine; the model is used through ``generate_action`` instead."""
        return None if self.etl_lora_active else self.model

    def _find_lora_path(self, workflow: WorkflowType = WorkflowType.ETL) -> Optional[str]:
        """Find the ETL Gemma adapter if present."""
        matches = glob.glob(os.path.join(self.models_dir, "gemma4-e2b-etl-lora*"))
        return matches[0] if matches else None

    def _initialize_local_model(self):
        """Attempt to load the base GGUF model with the ETL LoRA adapter applied, if available."""
        base_path = os.path.join(self.models_dir, BASE_MODEL_GGUF)
        if not os.path.isfile(base_path):
            self.backend_status = f"Fallback Heuristic Engine (missing {BASE_MODEL_GGUF} in models/)"
            return

        lora_path = os.path.join(self.models_dir, ETL_LORA_GGUF)
        lora_path = lora_path if (self.use_lora and os.path.isfile(lora_path)) else None
        adapter_note = "+ETL LoRA" if lora_path else ""

        if LLAMA_CPP_AVAILABLE:
            try:
                self.model = Llama(model_path=base_path, lora_path=lora_path, n_ctx=2048, n_threads=4, verbose=False)
                self.etl_lora_active = lora_path is not None
                self.backend_status = f"Local Gemma 4 E2B GGUF {adapter_note} ({BASE_MODEL_GGUF})"
            except Exception as e:
                self.backend_status = f"Fallback Heuristic Engine (Init error: {str(e)[:40]})"
                self.model = None
            return

        # No Python bindings: use llama.cpp's prebuilt llama-server binary (models/llama-server/) instead.
        server_bin = find_server_binary(self.models_dir)
        if not server_bin:
            self.backend_status = "Fallback Heuristic Engine (install llama-cpp-python or place llama-server in models/llama-server/)"
            return
        try:
            self.model = get_shared_model(server_bin, base_path, lora_path, n_ctx=2048, n_threads=4,
                                          log_path=os.path.join(self.models_dir, "llama-server.log"))
            self.etl_lora_active = lora_path is not None
            self.backend_status = f"Local Gemma 4 E2B GGUF {adapter_note} via llama-server ({BASE_MODEL_GGUF})"
        except Exception as e:
            self.backend_status = f"Fallback Heuristic Engine (llama-server error: {str(e)[:60]})"
            self.model = None

    def _compute_cache_key(
        self,
        profile: DatasetProfile,
        workflow: WorkflowType,
        applied_steps: List[PipelineStep],
        user_instruction: Optional[str],
        secondary_tables: Optional[Dict[str, DatasetProfile]] = None,
        limit: int = 4
    ) -> str:
        """Generate cache hash for proposal requests."""
        content = f"{profile_fingerprint(profile, secondary_tables)}_{workflow.value}_{len(applied_steps)}_{user_instruction or ''}_{limit}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def generate_proposals(
        self,
        profile: DatasetProfile,
        workflow: WorkflowType,
        applied_steps: List[PipelineStep],
        user_instruction: Optional[str] = None,
        secondary_tables: Optional[Dict[str, DatasetProfile]] = None
    ) -> List[ProposalCard]:
        """
        Generate 2-4 proposal cards using local LLM + LoRA, cached results, or heuristic fallback.
        """
        cache_key = self._compute_cache_key(profile, workflow, applied_steps, user_instruction, secondary_tables)
        with self._lock:
            if cache_key in self._cache:
                return self._cache[cache_key]

        # Try local ETL inference; the deterministic engine remains the fallback.
        if self._proposal_model is not None:
            try:
                system_prompt = ETL_SYSTEM_PROMPT
                sec_summaries = [
                    {"name": k, "columns": [c.name for c in v.columns], "row_count": v.row_count}
                    for k, v in secondary_tables.items()
                ] if secondary_tables else None

                user_prompt = build_pipeline_proposal_user_prompt(
                    profile_summary=profile.model_dump(),
                    workflow=workflow,
                    existing_steps=applied_steps,
                    user_instruction=user_instruction or "",
                    secondary_tables=sec_summaries
                )

                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]

                with self._infer_lock:
                    response = self._proposal_model.create_chat_completion(
                        messages=messages,
                        temperature=0.2,
                        max_tokens=600,
                        response_format={"type": "json_object"}
                    )

                content = response["choices"][0]["message"]["content"]
                raw_json = extract_json_from_llm_response(content)
                if raw_json:
                    cards = validate_and_sanitize_proposals(raw_json, profile)
                    if len(cards) >= 2:
                        with self._lock:
                            self._cache[cache_key] = cards
                        return cards
            except Exception:
                pass

        # Use fallback engine
        fallback_cards = FallbackEngine.generate_proposals(
            profile=profile,
            workflow=workflow,
            applied_steps=applied_steps,
            user_instruction=user_instruction,
            secondary_tables=secondary_tables
        )

        with self._lock:
            self._cache[cache_key] = fallback_cards

        return fallback_cards

    def generate_categorized_proposals(
        self,
        profile: DatasetProfile,
        workflow: WorkflowType,
        applied_steps: List[PipelineStep],
        user_instruction: Optional[str] = None,
        secondary_tables: Optional[Dict[str, DatasetProfile]] = None,
        limit: int = 4
    ) -> Dict[str, List[ProposalCard]]:
        """
        Generate 3-4 recommendations for each of the 3 sections:
        'clean', 'features', and 'join'. Pass a larger limit to get the full candidate pool.
        """
        cache_key = self._compute_cache_key(profile, workflow, applied_steps, user_instruction, secondary_tables, limit)
        with self._lock:
            if cache_key in self._cat_cache:
                return self._cat_cache[cache_key]

        # Get categorized cards from fallback engine (which is domain & profile aware)
        cat_cards = FallbackEngine.generate_categorized_proposals(
            profile=profile,
            workflow=workflow,
            applied_steps=applied_steps,
            user_instruction=user_instruction,
            secondary_tables=secondary_tables,
            limit=limit
        )

        with self._lock:
            self._cat_cache[cache_key] = cat_cards

        return cat_cards

    POOL_TARGET = 100
    POOL_MAX_ROUNDS = 40
    POOL_FOCUS = {
        "clean": "Focus on cleaning: standardize values, nulls, casing, types, duplicates, and column names.",
        "features": "Focus on feature engineering: calculated ratios, flags, and derived metrics from existing numeric columns.",
        "join": "Focus on joining the secondary tables to the primary dataset on shared key columns.",
    }

    def get_pool_status(self, pool_key: str) -> Dict[str, Any]:
        """Progress of the model-backed pool for pool_key, safe to read from the UI thread."""
        with self._lock:
            return dict(self._pool_status.get(pool_key, {"state": "idle", "rounds": 0, "cards": 0}))

    def start_model_pool(
        self,
        profile: DatasetProfile,
        workflow: WorkflowType,
        applied_steps: List[PipelineStep],
        user_instruction: Optional[str] = None,
        secondary_tables: Optional[Dict[str, DatasetProfile]] = None,
    ) -> str:
        """
        Build a pool of ~POOL_TARGET cards in a background thread. The rule-based cards seed the pool
        so the UI has content immediately; model rounds add to it. Returns the pool key.
        """
        pool_key = self._compute_cache_key(profile, workflow, applied_steps, user_instruction, secondary_tables, 0)
        with self._lock:
            if pool_key in self._pools or pool_key in self._pool_status and self._pool_status[pool_key]["state"] == "running":
                return pool_key
            pool = {section: [] for section in POOL_SECTIONS}
            candidates = build_candidate_pool(profile, secondary_tables)
            rules = FallbackEngine.generate_categorized_proposals(
                profile=profile,
                workflow=workflow,
                applied_steps=applied_steps,
                user_instruction=user_instruction,
                secondary_tables=secondary_tables,
                limit=10_000
            )
            # Feature ideas the rule engine recognised from column meaning (BMI, pulse pressure, order value, ...) lead;
            # the generic per-column candidates follow. Cleaning and joins keep candidates first.
            for source, key in ((candidates, "clean"), (rules, "clean"), (rules, "features"),
                                (candidates, "features"), (candidates, "join"), (rules, "join")):
                merge_into_pool(pool, source.get(key, []))
            self._pools[pool_key] = pool
            self._pool_status[pool_key] = {"state": "running", "rounds": 0, "cards": sum(len(v) for v in pool.values())}

        thread = threading.Thread(
            target=self._run_model_pool,
            args=(pool_key, profile, workflow, applied_steps, user_instruction, secondary_tables),
            daemon=True,
        )
        thread.start()
        return pool_key

    def get_model_pool(self, pool_key: str) -> Dict[str, List[ProposalCard]]:
        """Snapshot of the current pool for pool_key, as {'clean', 'features', 'join'} lists."""
        with self._lock:
            pool = self._pools.get(pool_key, {section: [] for section in POOL_SECTIONS})
            return {section: list(cards) for section, cards in pool.items()}

    def _run_model_pool(
        self,
        pool_key: str,
        profile: DatasetProfile,
        workflow: WorkflowType,
        applied_steps: List[PipelineStep],
        user_instruction: Optional[str],
        secondary_tables: Optional[Dict[str, DatasetProfile]],
    ) -> None:
        """Background worker: ask the model for batches, focusing on each section in turn, until the pool is full."""
        try:
            if self._proposal_model is None:
                return
            for round_idx in range(self.POOL_MAX_ROUNDS):
                with self._lock:
                    pool = self._pools[pool_key]
                    total = sum(len(v) for v in pool.values())
                    if total >= self.POOL_TARGET:
                        break
                    titles = [c.title for cards in pool.values() for c in cards][-20:]

                section = POOL_SECTIONS[round_idx % len(POOL_SECTIONS)]
                directive = " ".join(
                    part for part in (
                        user_instruction or "",
                        self.POOL_FOCUS[section],
                        f"Do not repeat these existing ideas: {titles}." if titles else "",
                    ) if part
                )
                try:
                    model_cards = self._model_round(profile, workflow, applied_steps, directive, secondary_tables)
                except Exception:
                    model_cards = []
                with self._lock:
                    merge_into_pool(self._pools[pool_key], model_cards)
                    status = self._pool_status[pool_key]
                    status["rounds"] = round_idx + 1
                    status["cards"] = sum(len(v) for v in self._pools[pool_key].values())
        except Exception:
            pass
        finally:
            with self._lock:
                self._pool_status[pool_key]["state"] = "done"

    def _model_round(
        self,
        profile: DatasetProfile,
        workflow: WorkflowType,
        applied_steps: List[PipelineStep],
        directive: str,
        secondary_tables: Optional[Dict[str, DatasetProfile]],
    ) -> List[ProposalCard]:
        """One model call. Returns only cards the model produced and that passed validation; never fallback cards."""
        sec_summaries = [
            {"name": k, "columns": [c.name for c in v.columns], "row_count": v.row_count}
            for k, v in secondary_tables.items()
        ] if secondary_tables else None
        user_prompt = build_pipeline_proposal_user_prompt(
            profile_summary=profile.model_dump(),
            workflow=workflow,
            existing_steps=applied_steps,
            user_instruction=directive,
            secondary_tables=sec_summaries
        )
        with self._infer_lock:
            response = self._proposal_model.create_chat_completion(
                messages=[
                    {"role": "system", "content": ETL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2,
                max_tokens=600,
                response_format={"type": "json_object"}
            )
        raw_json = extract_json_from_llm_response(response["choices"][0]["message"]["content"])
        return validate_and_sanitize_proposals(raw_json, profile) if raw_json else []

    def generate_custom_tool_proposal(
        self,
        profile: DatasetProfile,
        user_prompt: str,
        workflow: WorkflowType = WorkflowType.ETL,
        secondary_tables: Optional[Dict[str, DatasetProfile]] = None
    ) -> Optional[ProposalCard]:
        """
        Generate a single targeted custom ProposalCard directly from user natural language prompt.
        Attempts LLM generation first, falling back to rule-based synthesis. Returns None when nothing matches.
        """
        if not user_prompt or not user_prompt.strip():
            user_prompt = "Calculate custom feature"

        # Try LLM if available
        if self._proposal_model is not None:
            try:
                cards = self.generate_proposals(
                    profile=profile,
                    workflow=workflow,
                    applied_steps=[],
                    user_instruction=f"Custom task: {user_prompt}",
                    secondary_tables=secondary_tables
                )
                if cards:
                    return cards[0]
            except Exception:
                pass

        # Synthesize from fallback engine
        return FallbackEngine.synthesize_custom_proposal(
            profile=profile,
            user_prompt=user_prompt,
            secondary_tables=secondary_tables,
            workflow=workflow
        )

    def generate_action(self, df, user_prompt: str):
        """Ask the fine-tuned model for one typed action (patch / derive_column / inspection / clarification /
        refusal) and validate it against ``df``. Returns None when no model is loaded or inference fails, so the
        caller can fall back to the rule-based path; otherwise an ``ActionResult``."""
        if self.model is None or not user_prompt or not user_prompt.strip():
            return None
        from llm.action_adapter import build_action_messages, parse_action
        try:
            with self._infer_lock:
                response = self.model.create_chat_completion(
                    messages=build_action_messages(df, user_prompt.strip()),
                    temperature=0.0, max_tokens=400, response_format={"type": "json_object"})
            return parse_action(response["choices"][0]["message"]["content"], df, user_prompt)
        except Exception:
            return None

    def generate_custom_tool_proposals(
        self,
        profile: DatasetProfile,
        user_prompt: str,
        workflow: WorkflowType = WorkflowType.ETL,
        secondary_tables: Optional[Dict[str, DatasetProfile]] = None
    ) -> List[ProposalCard]:
        """Return ProposalCards for a custom prompt. The rule-based splitter runs first; the LLM is used only when it finds nothing."""
        if not user_prompt or not user_prompt.strip():
            user_prompt = "Calculate custom feature"

        # Requests that name a column are handled by the rule engine directly, which is instant
        prompt_words = set(re.findall(r"[a-z0-9]+", user_prompt.lower()))
        names_a_column = any(
            all(w in prompt_words for w in re.findall(r"[a-z0-9]+", c.name.lower()))
            and re.findall(r"[a-z0-9]+", c.name.lower())
            for c in profile.columns
        )
        if names_a_column or self._proposal_model is None:
            return FallbackEngine.synthesize_custom_proposals(
                profile=profile,
                user_prompt=user_prompt,
                secondary_tables=secondary_tables,
                workflow=workflow
            )

        try:
            sec_summaries = [
                {"name": k, "columns": [c.name for c in v.columns], "row_count": v.row_count}
                for k, v in secondary_tables.items()
            ] if secondary_tables else None
            llm_prompt = build_pipeline_proposal_user_prompt(
                profile_summary=profile.model_dump(),
                workflow=workflow,
                existing_steps=[],
                user_instruction=f"Custom request (apply every part of it, quoted values exactly as written): {user_prompt}",
                secondary_tables=sec_summaries,
                column_values=column_value_samples(profile)
            )
            with self._infer_lock:
                response = self._proposal_model.create_chat_completion(
                    messages=[
                        {"role": "system", "content": ETL_SYSTEM_PROMPT},
                        {"role": "user", "content": llm_prompt}
                    ],
                    temperature=0.2,
                    max_tokens=600,
                    response_format={"type": "json_object"}
                )
            raw_json = extract_json_from_llm_response(response["choices"][0]["message"]["content"])
            if raw_json:
                cards = validate_and_sanitize_proposals(raw_json, profile)
                if cards:
                    return cards
        except Exception:
            pass

        return FallbackEngine.synthesize_custom_proposals(
            profile=profile,
            user_prompt=user_prompt,
            secondary_tables=secondary_tables,
            workflow=workflow
        )
