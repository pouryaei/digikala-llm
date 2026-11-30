"""Explicit routing policy; no model can bypass a hard gate."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from bonus.smart_policy import RequestBudget, Decision

POLICY_VERSION = "shopping-professional-v2-query-understanding"
LOW_THRESHOLD = .25
HIGH_THRESHOLD = .45
# Costs are normalized *routing penalties*, not a dollar estimate. Dollar
# accounting is exclusively the existing Professional RequestBudget.
LLM_COST_PENALTY = .65
STAGE_PERMISSIONS = {
    "requirements": "rule",
    "query_understanding": "optional_query_llm",
    "discovery": "retrieval",
    "constraints": "rule",
    "evidence": "local",
    "ranking": "local",
    "recommendation": "optional_llm",
    "critic": "rule",
    "checkout": "human",
}


@dataclass(frozen=True)
class RouteDecision:
    stage: str
    mode: str
    score: float
    confidence: float
    complexity: float
    value: float
    cost_penalty: float
    band: str
    reason: str
    model: str | None = None
    would_use_llm: bool = False

    def record(self):
        return asdict(self)


def routing_score(confidence, complexity, value, cost_penalty):
    values = tuple(float(v) for v in (confidence, complexity, value, cost_penalty))
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Routing features must be finite and between 0 and 1")
    c, q, v, k = values
    return round(.35 * (1 - c) + .25 * q + .30 * v - .10 * k, 6)


class PolicyEngine:
    """One scored decision per stage, with capability and budget overrides."""
    def __init__(self, budget: RequestBudget, strategy="adaptive"):
        if strategy not in {"local_only", "llm_first", "adaptive"}:
            raise ValueError("Unknown evaluation strategy")
        self.budget = budget
        self.strategy = strategy
        self.decisions: list[dict] = []

    def route(self, stage, *, confidence, complexity, value=0., cost_penalty=0.,
              evidence=True, cached=False, method="bm25"):
        allowed = STAGE_PERMISSIONS[stage]
        score = routing_score(confidence, complexity, value, cost_penalty)
        band = "low" if score < LOW_THRESHOLD else "medium" if score <= HIGH_THRESHOLD else "high"
        model = None
        would = False
        if cached:
            mode, reason = "cache", "validated_snapshot_cache"
        elif allowed == "human":
            mode, reason = "human", "explicit_human_approval_required"
        elif allowed == "rule":
            mode, reason = "rule", "mandatory_deterministic_policy"
        elif allowed == "retrieval":
            mode = "local_validate" if band != "low" else "local"
            model = "BM25 + Character TF-IDF + RRF" if method == "hybrid_char" else "BM25" if method == "bm25" else "catalog_id_lookup"
            reason = "local_retrieval_never_delegates_catalog_facts"
        elif allowed == "local":
            mode = "local_validate" if band != "low" else "local"
            reason = "evidence_or_scores_must_be_computed_from_source"
            model = "EvidenceSelector" if stage == "evidence" else "weighted_local_scoring"
        elif allowed == "optional_query_llm":
            # A model may select only among locally supported alternatives.
            # Unclear product intent without context goes to the human.
            if not evidence:
                mode, reason, model = ("local" if band == "low" else "local_validate"), "local_understanding_or_clarification", "catalogue_lexicon"
            else:
                value_for_llm = (self.strategy == "llm_first" or band == "high") and self.strategy != "local_only"
                base = self.budget.choose("router", value=value_for_llm, evidence=True,
                                          local_reason="query_reformulation_below_threshold")
                would = base.would_benefit
                mode = "llm" if base.mode == "llm" else "local_validate"
                reason = base.reason
                model = base.model if base.mode == "llm" else "catalogue_lexicon"
        else:
            # LLM-first is a controlled evaluation comparator only; it cannot
            # bypass source checks, budget or consent. Local-only never calls.
            value_for_llm = (self.strategy == "llm_first" or band == "high") and self.strategy != "local_only"
            base = self.budget.choose("compare", value=value_for_llm, evidence=evidence,
                                      local_reason="score_below_llm_threshold" if self.strategy != "local_only" else "local_only_baseline")
            would = base.would_benefit
            mode = "llm" if base.mode == "llm" else ("local_validate" if band != "low" else "local")
            reason, model = base.reason, base.model if base.mode == "llm" else "extractive_highlights"
        decision = RouteDecision(stage, mode, score, float(confidence), float(complexity),
                                 float(value), float(cost_penalty), band, reason, model, would)
        self.decisions.append(decision.record())
        return decision

    def fallback(self, stage, reason):
        # A fallback is a separate auditable event, not a second call.
        self.decisions.append({"stage": stage, "mode": "local_validate", "reason": reason,
                               "score": None, "model": "catalogue_lexicon" if stage == "query_understanding" else "extractive_highlights"})
