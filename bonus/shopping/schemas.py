"""Public request/state contracts. All prices are historical catalogue prices."""
from __future__ import annotations

from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator
from src.task2_review_store import identifier

# Reuse the same aspect vocabulary as the existing review selector. Short
# aliases avoid triggering its "value" intent when requesting a specific aspect.
FACETS = {
    "کیفیت و جنس": "کیفیت",
    "اندازه و تناسب": "اندازه",
    "راحتی و وزن": "راحتی",
    "ظاهر و رنگ": "ظاهر",
    "قیمت و ارزش خرید": "قیمت",
    "کارایی و عملکرد": "عملکرد",
    "بسته‌بندی و ارسال": "بسته بندی",
    "اصالت و مطابقت": "اصالت",
    "باتری و شارژ": "باتری",
    "صدا": "صدا",
    "مزه و بو": "مزه",
    "محتوا و چاپ": "چاپ",
}
MAX_CANDIDATES = 6
MAX_EVIDENCE = 8
MIN_WITNESSES = 2
MAX_PRIORITIES = 3
Price = Annotated[float, Field(ge=0, le=1e15, allow_inf_nan=False, strict=True)]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Unit = Literal["recorded", "toman"]
Strategy = Literal["local_only", "llm_first", "adaptive"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class ShoppingRequest(Contract):
    query: str = Field(min_length=1, max_length=1000)
    search_text: str = Field(default="", max_length=200)
    product_ids: list[int] = Field(default_factory=list, max_length=MAX_CANDIDATES)
    category: str = Field(default="", max_length=160)
    brand: str = Field(default="", max_length=160)
    min_price: Price | None = None
    max_price: Price | None = None
    price_unit: Unit = "recorded"
    priorities: dict[str, Annotated[int, Field(ge=1, le=5, strict=True)]] = Field(default_factory=dict, max_length=MAX_PRIORITIES)
    limit: int = Field(default=5, ge=1, le=MAX_CANDIDATES, strict=True)
    allow_llm: StrictBool = False
    use_cache: StrictBool = True

    @field_validator("product_ids", mode="before")
    @classmethod
    def product_identifiers(cls, value):
        if not isinstance(value, (list, tuple)):
            raise ValueError("Product IDs must be a list")
        return list(dict.fromkeys(identifier(v) for v in value))

    @field_validator("priorities")
    @classmethod
    def priority_names(cls, value):
        if not set(value) <= FACETS.keys():
            raise ValueError("Unknown review priority")
        return value

    @model_validator(mode="after")
    def bounds(self):
        if self.min_price is not None and self.max_price is not None and self.min_price > self.max_price:
            raise ValueError("Minimum price cannot exceed maximum price")
        if len(self.product_ids) > self.limit:
            raise ValueError("Selected products exceed candidate limit")
        return self


class Constraints(Contract):
    category: str = ""
    brand: str = ""
    min_price: Price | None = None
    max_price: Price | None = None
    price_unit: Unit = "recorded"
    product_ids: list[int] = Field(default_factory=list, max_length=MAX_CANDIDATES)


class Profile(Contract):
    search_text: str = ""
    search_anchor: str = ""
    priorities: dict[str, int] = Field(default_factory=dict)
    constraints: Constraints
    complexity: Score
    confidence: Score
    clarification: list[str] = Field(default_factory=list)


class Candidate(Contract):
    product_id: int = Field(gt=0)
    title: str = Field(min_length=1)
    brand: str = ""
    category: str = ""
    category2: str = ""
    sub_category: str = ""
    price_recorded: Price | None = None
    price_toman: Price | None = None
    price_conflict: bool = False
    rating_100: Annotated[float, Field(ge=0, le=100)] | None = None
    retrieval_rank: int = Field(ge=1, le=20)
    relevance: Score


class SearchOutput(Contract):
    candidates: list[Candidate] = Field(max_length=MAX_CANDIDATES)
    retrieval_method: str
    notes: list[str] = Field(default_factory=list)


class Rejection(Contract):
    product_id: int
    reasons: list[str]


class ConstraintOutput(Contract):
    accepted: list[Candidate] = Field(max_length=MAX_CANDIDATES)
    rejected: list[Rejection] = Field(default_factory=list)


class Citation(Contract):
    source_id: str
    product_id: int = Field(gt=0)
    comment_id: int = Field(gt=0)
    text: str = Field(min_length=1, max_length=470)
    source: str
    polarity: Literal["positive", "negative", "mixed", "unknown"]
    themes: list[str] = Field(default_factory=list)


class FacetStats(Contract):
    theme: str
    matched_reviews: int = Field(ge=0)
    positive: int = Field(ge=0)
    negative: int = Field(ge=0)
    evidence_ids: list[str] = Field(default_factory=list)


class EvidencePack(Contract):
    product_id: int
    scope: str
    complete_for_product: bool
    total_reviews: int = Field(ge=0)
    text_reviews: int = Field(ge=0)
    valid_labels: int = Field(ge=0)
    recommended: int = Field(ge=0)
    not_recommended: int = Field(ge=0)
    no_idea: int = Field(ge=0)
    relevant_reviews: int = Field(ge=0)
    facets: list[FacetStats] = Field(default_factory=list, max_length=MAX_PRIORITIES)
    citations: list[Citation] = Field(default_factory=list, max_length=MAX_EVIDENCE)
    reason: str | None = None

    @model_validator(mode="after")
    def integrity(self):
        if (self.recommended + self.not_recommended + self.no_idea != self.valid_labels
                or max(self.text_reviews, self.valid_labels) > self.total_reviews
                or self.relevant_reviews > self.text_reviews):
            raise ValueError("Inconsistent observed review counts")
        ids = [c.source_id for c in self.citations]
        witnesses = [c.comment_id for c in self.citations]
        if len(set(ids)) != len(ids) or len(set(witnesses)) != len(witnesses):
            raise ValueError("Duplicate review citation")
        if any(c.product_id != self.product_id or c.source_id != f"R{c.product_id}_{c.comment_id}" for c in self.citations):
            raise ValueError("Wrong-product citation")
        if any(max(f.positive, f.negative) > f.matched_reviews or f.matched_reviews > self.text_reviews
               or not set(f.evidence_ids) <= set(ids) for f in self.facets):
            raise ValueError("Unanchored facet statistics")
        return self


class RankRow(Contract):
    product_id: int
    score: Score
    relevance: Score
    satisfaction: Score
    priority_score: Score
    support: Score
    eligible: bool
    reasons: list[str] = Field(default_factory=list)


class Recommendation(Contract):
    status: Literal["recommended", "insufficient_evidence", "no_match", "clarify", "error"]
    product_id: int | None = None
    alternatives: list[int] = Field(default_factory=list)
    highlight_ids: list[str] = Field(default_factory=list, max_length=6)
    highlight_mode: Literal["local", "llm"] = "local"
    notes: list[str] = Field(default_factory=list)


class Validation(Contract):
    passed: bool
    constraints_ok: bool
    evidence_ok: bool
    ranking_ok: bool
    citations_ok: bool
    recommendation_ok: bool
    reasons: list[str] = Field(default_factory=list)


class SearchInput(Contract):
    profile: Profile
    limit: int = Field(ge=1, le=MAX_CANDIDATES)
    method: Literal["auto", "bm25", "hybrid_char"]


class CheckInput(Contract):
    profile: Profile
    candidates: list[Candidate] = Field(max_length=MAX_CANDIDATES)


class RetrieveInput(Contract):
    candidate: Candidate
    priorities: dict[str, int] = Field(default_factory=dict, max_length=MAX_PRIORITIES)


class StatsInput(Contract):
    profile: Profile
    candidates: list[Candidate] = Field(max_length=MAX_CANDIDATES)
    evidence: list[EvidencePack] = Field(max_length=MAX_CANDIDATES)


class StatsOutput(Contract):
    scores: list[RankRow] = Field(max_length=MAX_CANDIDATES)


class RankInput(StatsInput):
    scores: list[RankRow] = Field(max_length=MAX_CANDIDATES)


class ValidateInput(RankInput):
    decision: Recommendation


class ApprovedDraft(Contract):
    draft_id: str
    run_id: str
    product_id: int = Field(gt=0)
    title: str
    quantity: Literal[1] = 1
    amount: Price = Field(gt=0)
    price_unit: Literal["تومان (ثبت‌شده)", "واحد ثبت‌شده (نه لزوماً تومان)"]
    status: Literal["approved"]
    simulated: Literal[True] = True
    external_transaction: Literal[False] = False


class MockOrder(Contract):
    draft_id: str
    run_id: str
    product_id: int = Field(gt=0)
    title: str
    quantity: Literal[1] = 1
    amount: Price = Field(gt=0)
    price_unit: Literal["تومان (ثبت‌شده)", "واحد ثبت‌شده (نه لزوماً تومان)"]
    status: Literal["mock_created"]
    simulated: Literal[True] = True
    external_transaction: Literal[False] = False
    payment_processed: Literal[False] = False
    mock_order_id: str
    created_at: str


class UnderstandingInput(Contract):
    request: ShoppingRequest
    profile: Profile


class UnderstandingResult(Contract):
    """Only the retrieval phrase and additive, explicit aspect hints may change."""
    original_search: str = Field(max_length=200)
    interpreted_search: str = Field(max_length=200)
    status: Literal["clear", "corrected", "ambiguous", "clarify"]
    source: Literal["local", "llm"] = "local"
    confidence: Score
    priorities: dict[str, Annotated[int, Field(ge=1, le=5, strict=True)]] = Field(max_length=MAX_PRIORITIES)
    suggestions: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(default_factory=list, max_length=3)
    edits: list[str] = Field(default_factory=list, max_length=8)
    question: str | None = Field(default=None, max_length=500)
    llm_eligible: StrictBool = False

    @field_validator("priorities")
    @classmethod
    def known_priorities(cls, value):
        if not set(value) <= FACETS.keys():
            raise ValueError("Unknown inferred priority")
        return value


class QueryChoice(Contract):
    """LLM output is an index into local choices, never free-form facts or tools."""
    choice: Annotated[int, Field(ge=0, le=3, strict=True)]
