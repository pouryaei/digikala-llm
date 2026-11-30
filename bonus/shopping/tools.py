"""Typed, bounded tools over the existing read-only catalogue and review store.

Only whitelisted code calls these tools. Model output is *never* an executable
tool call, nor is a query/review interpreted as an instruction.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from time import perf_counter
from typing import Callable

from pydantic import BaseModel

from bonus import retrieval
from bonus.observability import digest
from src.catalog import open_catalog, resolve_price_unit
from src.config import Config
from src.dashboard_rag import review_source
from src.rag_query import explicit_product_ids, search_request
from src.task2_evidence_selector import EvidenceSelector, NORMAL_THEMES, _themes, norm, parse_question, polarity
from src.task2_review_store import FIELDS, identifier, resolve_review_store

from .schemas import (
    FACETS, MAX_PRIORITIES, MAX_CANDIDATES, MAX_EVIDENCE, MIN_WITNESSES,
    ShoppingRequest, Constraints, Profile, Candidate, SearchOutput,
    Rejection, ConstraintOutput, Citation, FacetStats, EvidencePack,
    RankRow, Recommendation, Validation, SearchInput, CheckInput, RetrieveInput, UnderstandingInput, UnderstandingResult,
    StatsInput, StatsOutput, RankInput, ValidateInput,
)

# Retrieval queries describe a product. Preferences after these markers are
# separately evaluated in reviews, not asserted to be technical specs.
_PREFERENCE_SPLIT = re.compile(r"\s+(?:که\s+|با\s+اولویت\s+|اولویت\s+|از\s+نظر\s+|بر\s+اساس\s+|برای\s+من\s+مهم\s+است)", re.I)
_HARD_UNPARSED = re.compile(r"(?<!\w)(?:فقط|حتما|حتماً|الزاما|الزاماً|باید|نباید|بدون|به\s+جز|ضروری)(?!\w)")
_MONEY_LEFT = re.compile(r"(?<!\w)(?:بودجه|سقف|حداکثر|حداقل|کمتر از|بیشتر از|تومان|تومن|ریال|میلیون|میلیارد)(?!\w)")
_BRAND_MARK = re.compile(r"(?<!\w)برند(?:\s+|\s*[:：])")
_CATEGORY_MARK = re.compile(r"(?<!\w)دسته(?:\s+بندی)?(?:\s+|\s*[:：])")
_CLEAN = re.compile(r"(?<!\w)(?:برای\s+خرید|پیشنهاد\s+بده|معرفی\s+کن|پیدا\s+کن|می\s*خواهم|می\s*خوام|میخوام|میخواهم|بخرم|لطفا|لطفاً|کدام\s+بهتر\s+است|کدوم\s+بهتره)(?!\w)")


def parse_requirements(req: ShoppingRequest) -> Profile:
    query = req.query.replace("\u200c", " ").replace("ي", "ی").replace("ك", "ک")
    ids = list(dict.fromkeys(req.product_ids + explicit_product_ids(query)))
    if not ids:
        try:
            ids = [identifier(query)]
        except ValueError:
            pass
    notes = []
    if len(ids) > req.limit:
        notes.append("تعداد شناسه‌ها از سقف گزینه‌های درخواستی بیشتر است.")
        ids = ids[:MAX_CANDIDATES]
    # Handle the common «بودجه ۲ میلیون» form in addition to the shared
    # money parser's explicit ranges and caps.
    budget_query = re.sub(r"(?<!\w)بودجه\s*(?:من\s*)?(?:[:：]|تا|حداکثر)?\s*(?=[0-9۰-۹٠-٩])",
                          "تا سقف ", query)
    try:
        parsed = search_request(budget_query)
    except (ValueError, OverflowError):
        return Profile(search_text="", priorities=req.priorities,
                       constraints=Constraints(product_ids=ids), confidence=0., complexity=1.,
                       clarification=["بازه یا عدد بودجه معتبر نیست؛ مقدار حداقل و حداکثر را مشخص کنید."])
    text_min, text_max = parsed.min_price, parsed.max_price
    text_unit = "toman" if parsed.explicit_price_currency else "recorded"
    structured = req.min_price is not None or req.max_price is not None
    natural = text_min is not None or text_max is not None
    if structured and natural and req.price_unit != text_unit:
        notes.append("واحد بودجه متن و فیلد بودجه یکی نیست؛ هر دو را به یک واحد وارد کنید.")
    unit = req.price_unit if structured else text_unit
    mins = [x for x in (text_min, req.min_price) if x is not None]
    maxs = [x for x in (text_max, req.max_price) if x is not None]
    low, high = max(mins, default=None), min(maxs, default=None)
    if low is not None and high is not None and low > high:
        notes.append("شرط‌های بودجه با یکدیگر سازگار نیستند.")
    if any(x is not None and (not math.isfinite(x) or x > 1e15) for x in (low, high)):
        notes.append("مبلغ بودجه خارج از بازه معتبر است.")
        low = high = None

    parsed_text = parsed.text
    if _MONEY_LEFT.search(parsed_text) or re.search(r"(?<!\w)(?:تا|زیر|بالای)\s+[0-9۰-۹٠-٩]", parsed_text):
        notes.append("بخشی از شرط پولی متن قابل تشخیص نیست؛ سقف دقیق را در فیلد بودجه وارد کنید.")
    for marker, field, message in (
        (_BRAND_MARK, req.brand, "برند الزامی را در فیلد برند وارد کنید؛ متن و فیلد باید منطبق باشند."),
        (_CATEGORY_MARK, req.category, "دسته الزامی را در فیلد دسته وارد کنید؛ متن و فیلد باید منطبق باشند."),
    ):
        matches = list(marker.finditer(parsed_text))
        expected = retrieval.canonical_tokens(field)
        if matches and (not expected or any(
                retrieval.canonical_tokens(parsed_text[m.end():])[:len(expected)] != expected for m in matches)):
            notes.append(message)
    if _HARD_UNPARSED.search(parsed_text):
        # Unrepresentable compatibility/negation constraints must not be
        # silently relaxed. Explicit product selection is not a bypass.
        notes.append("شرط قطعی متنی قابل تأیید نیست؛ برند، دسته و بودجه را در فیلدهای مشخص وارد کنید. سازگاری یا مشخصات فنی نیاز به بررسی دستی دارد.")

    split = _PREFERENCE_SPLIT.split(parsed_text, maxsplit=1)
    search_text = req.search_text or split[0]
    search_text = _CLEAN.sub(" ", search_text)
    # A selected product ID bypasses discovery, not price/category/evidence.
    if ids:
        search_text = req.search_text or ""
    search_text = " ".join(search_text.strip(" .،؟!:").split())
    search_text = re.sub(r"\s+(?:با|برای|از|و)$", "", search_text)
    if len(search_text) > 200:
        notes.append("عبارت جست‌وجوی کالا طولانی است؛ نام یا نوع کالا را کوتاه‌تر وارد کنید.")
        search_text = search_text[:200]
    priorities = dict(req.priorities)
    # Keep user-supplied weights. Detect additional stated aspects rather than
    # discarding them, asking for clarification if the bounded schema is full.
    detected = set(parse_question(query).themes)
    # Monetary caps are not review priority; explicit affordability/«قیمت مناسب» is.
    if natural and not parsed.prefer_affordability and not re.search(r"ارزش\s+خرید|قیمت\s+(?:مناسب|خوب)|ارزان|اقتصادی", query):
        detected.discard("قیمت و ارزش خرید")
    for theme in FACETS:
        if theme in detected:
            priorities.setdefault(theme, 3)
    if len(priorities) > MAX_PRIORITIES:
        notes.append("حداکثر سه اولویت بررسی می‌شود؛ اولویت‌های مهم‌تر را مشخص کنید.")
        priorities = dict(list(priorities.items())[:MAX_PRIORITIES])
    if not ids and not retrieval.query_terms(search_text):
        notes.append("نوع کالا یا شناسه‌های محصول را مشخص کنید.")
    complexity = min(1., .10 + .22 * len(priorities) + .15 * bool(req.category or req.brand or natural or structured)
                     + .15 * (len(ids) > 1) + .12 * (len(query.split()) > 8))
    confidence = .98 if ids else .90 if req.search_text else .82 if len(retrieval.query_terms(search_text)) <= 3 else .66
    if notes:
        confidence = .15
    return Profile(search_text=search_text, priorities=priorities, confidence=confidence, complexity=complexity,
                   constraints=Constraints(category=req.category, brand=req.brand, min_price=low, max_price=high,
                                           price_unit=unit, product_ids=ids), clarification=notes)


def _money(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        n = float(value)
        return n if math.isfinite(n) and 0 <= n <= 1e15 else None
    except (TypeError, ValueError):
        return None


def _field(value):
    return " ".join(retrieval.canonical_tokens(str(value or "")))


def relevance(search_text, row, *, explicit=False, strict_anchor=""):
    if explicit:
        return 1.
    terms = retrieval.query_terms(search_text)
    title_words = retrieval.canonical_tokens(str(row.get("title_fa") or ""))
    category_words = retrieval.canonical_tokens(" ".join(str(row.get(k) or "") for k in
                                                    ("category1", "category2", "sub_category")))
    brand_words = retrieval.canonical_tokens(str(row.get("brand") or ""))
    if strict_anchor and (not title_words or title_words[0] != strict_anchor):
        # A corrected canonical product class must not fuzzily match the
        # competing one again (for example, کوله versus کلاه).
        return 0.
    words = set(title_words + category_words + brand_words)
    if not terms:
        return 0.
    hits = [retrieval._matches(t, words) for t in terms]
    # The primary anchor, and any model numbers, must match.
    # A mere mention near the end of a long unrelated title (e.g. a book
    # published by «کوله پشتی») does not match the requested product type.
    anchor_words = set(title_words[:4] + category_words)
    anchor = retrieval._matches(terms[0], anchor_words) >= .74
    if not anchor and retrieval._matches(terms[0], set(brand_words)) >= .74:
        # A brand-first query must still name an actual product type; a
        # publisher named «کوله پشتی» must not pass a backpack request.
        anchor = any(t not in brand_words and retrieval._matches(t, anchor_words) >= .74 for t in terms[1:])
    if not anchor or hits[0] < .74 or not {t for t in terms if t.isdecimal()} <= words:
        return 0.
    return round(sum(h >= .74 for h in hits) / len(hits), 6)


class CatalogGateway:
    """Adapter for real local BM25/hybrid retrieval, SQLite facts and reviews."""
    def __init__(self):
        self.catalog = open_catalog()
        self.source = Path(review_source()).resolve()
        self._store = None

    def signature(self):
        paths = [Path(self.catalog.path), self.source, Path(Config.BM25_INDEX_PATH), Path(Config.MAPPING_FILE_PATH),
                 retrieval.ART/"manifest.json", retrieval.ART/"matrix.npz",
                 retrieval.ART/"vectorizer.joblib", retrieval.ART/"ids.npy"]
        return digest({"files": [(str(p), p.stat().st_size, p.stat().st_mtime_ns) if p.is_file() else (str(p), None) for p in paths],
                       "price_unit": resolve_price_unit(), "source": self.catalog.metadata.get("dataset_revision")})

    def search(self, query, filters, limit, method):
        # The original search uses the local catalog irrespective of optional
        # team HTTP backend configuration. Fallback preserves every filter.
        return retrieval.search(query, filters, limit=limit, method=method)

    def facts(self, ids):
        return self.catalog.get_products(ids)

    def get_reviews(self, pid):
        if self._store is None:
            self._store = resolve_review_store(source=self.source)
        return self._store.get(pid)

    def recorded_filters(self, constraints):
        filters = {k: v for k, v in (("category", constraints.category), ("brand", constraints.brand)) if v}
        unit = resolve_price_unit()
        # Keep recorded and converted units distinct. If conversion cannot be
        # proved, defer to mandatory per-product constraints (fail closed).
        if constraints.price_unit == "recorded":
            multiplier = 1
        elif unit:
            multiplier = 10 if unit == "rial" else 1
        else:
            multiplier = None
        if multiplier is not None:
            for k in ("min_price", "max_price"):
                v = getattr(constraints, k)
                if v is not None:
                    filters[k] = v * multiplier
        return filters


def candidate_from_row(row, rank, match):
    return Candidate(product_id=identifier(row["product_id"]), title=str(row["title_fa"]),
                     brand=str(row.get("brand") or ""), category=str(row.get("category1") or ""),
                     category2=str(row.get("category2") or ""), sub_category=str(row.get("sub_category") or ""),
                     price_recorded=_money(row.get("price_recorded")), price_toman=_money(row.get("price_toman")),
                     price_conflict=bool(row.get("price_conflict")), rating_100=row.get("rating_100"),
                     retrieval_rank=rank, relevance=match)


def check_candidate(c: Candidate, constraints: Constraints):
    reasons = []
    if constraints.product_ids and c.product_id not in constraints.product_ids:
        reasons.append("outside_selected_ids")
    if constraints.category and _field(c.category) != _field(constraints.category):
        reasons.append("category_mismatch")
    if constraints.brand and _field(c.brand) != _field(constraints.brand):
        reasons.append("brand_mismatch")
    if c.relevance < .60:
        reasons.append("weak_product_anchor")
    if constraints.min_price is not None or constraints.max_price is not None:
        price = c.price_recorded if constraints.price_unit == "recorded" else c.price_toman
        if c.price_conflict:
            reasons.append("conflicting_price")
        if price is None or price <= 0:
            reasons.append("price_or_unit_unknown")
        else:
            if constraints.min_price is not None and price < constraints.min_price:
                reasons.append("below_budget_range")
            if constraints.max_price is not None and price > constraints.max_price:
                reasons.append("over_budget")
    return reasons


def citation_id(pid, cid):
    return f"R{pid}_{cid}"


def verify_citation(c: Citation, row):
    if not row or row.get("product_id") != c.product_id or row.get("comment_id") != c.comment_id:
        return False
    sources = row.get("source_fields") or {}
    fields = [f for f in FIELDS if f == c.source or sources.get(f) == c.source]
    if not any(isinstance(row.get(f), str) and c.text in row[f] for f in fields):
        return False
    # Facet labels come from the displayed quote, not another field of a review.
    return set(c.themes) == _themes(norm(c.text), NORMAL_THEMES)


def evidence_sufficient(pack: EvidencePack, priorities):
    reasons = []
    if len(pack.citations) < MIN_WITNESSES or pack.relevant_reviews < MIN_WITNESSES:
        reasons.append("too_few_distinct_witnesses")
    available = {f.theme: f for f in pack.facets}
    for theme in priorities:
        f = available.get(theme)
        if not f or f.matched_reviews < MIN_WITNESSES or not f.evidence_ids:
            reasons.append(f"uncovered_priority:{theme}")
    return not reasons, reasons


def rank_rows(profile: Profile, candidates: list[Candidate], evidence: list[EvidencePack]):
    by_id = {p.product_id: p for p in evidence}
    result = []
    wsum = sum(profile.priorities.values())
    for candidate in candidates:
        pack = by_id.get(candidate.product_id)
        if pack is None:
            result.append(RankRow(product_id=candidate.product_id, score=0., relevance=candidate.relevance,
                                  satisfaction=0., priority_score=0., support=0., eligible=False, reasons=["review_source_unavailable"]))
            continue
        eligible, reasons = evidence_sufficient(pack, profile.priorities)
        # Beta(2,2) shrinkage on *recorded* recommendation labels. If there
        # are no labels, use an explicitly neutral prior; never predict labels.
        satisfaction = (pack.recommended + 2) / (pack.valid_labels + 4)
        support = min(1., math.log1p(pack.relevant_reviews) / math.log1p(30))
        facets = {f.theme: f for f in pack.facets}
        signals = {}
        for theme in profile.priorities:
            f = facets.get(theme)
            signals[theme] = ((f.positive + 1) / (f.positive + f.negative + 2)
                              if f and (f.positive + f.negative) else .5)
        priority_score = sum(signals[t]*w for t, w in profile.priorities.items()) / wsum if wsum else satisfaction
        # A missing facet never passes the gate, regardless of the prior score.
        score = .25*candidate.relevance + .30*satisfaction + .30*priority_score + .15*support
        result.append(RankRow(product_id=candidate.product_id, score=round(score, 6),
                              relevance=candidate.relevance, satisfaction=round(satisfaction, 6),
                              priority_score=round(priority_score, 6), support=round(support, 6),
                              eligible=eligible, reasons=reasons))
    return sorted(result, key=lambda r: (not r.eligible, -r.score, -r.relevance, r.product_id))


def local_highlights(ids: list[int], packs: list[EvidencePack], priorities):
    """Choose actual quotes covering the chosen priorities; include dissent."""
    by_id = {p.product_id: p for p in packs}
    selected = []
    for pid in ids[:2]:
        pack = by_id[pid]
        out = []
        def add(c):
            if c and c.source_id not in out and len(out) < (4 if pid == ids[0] else 2):
                out.append(c.source_id)
        for theme in sorted(priorities, key=lambda t: -priorities[t]):
            add(next((c for c in pack.citations if theme in c.themes), None))
        add(next((c for c in pack.citations if c.polarity in {"negative", "mixed"}), None))
        for c in pack.citations:
            add(c)
        selected.extend(out)
    return selected[:6]


def make_recommendation(profile, candidates, evidence, scores):
    if profile.clarification:
        return Recommendation(status="clarify", notes=profile.clarification)
    if not candidates:
        return Recommendation(status="no_match", notes=["هیچ گزینه‌ای با محدودیت‌ها و تطابق لازم در کاتالوگ پیدا نشد."])
    eligible = [r for r in scores if r.eligible]
    if not eligible:
        return Recommendation(status="insufficient_evidence", notes=["برای توصیه معتبر، تعداد یا پوشش نظرهای مرتبط کافی نیست."])
    ids = [r.product_id for r in eligible]
    notes = ["رتبه‌بندی فقط میان گزینه‌های بازیابی‌شده با شواهد کافی و قیمت تاریخی انجام شد.",
             "امتیاز تصمیم احتمال خرید موفق یا تضمین کیفیت، موجودی و قیمت روز نیست."]
    if len(ids) > 1 and eligible[0].score-eligible[1].score < .05:
        notes.append("امتیاز دو گزینه اول نزدیک است؛ تفاوت قطعی فرض نشود.")
    if any(not p.complete_for_product for p in evidence if p.product_id == ids[0]):
        notes.append("دامنه نظرات محدود به داده بارگذاری‌شده است.")
    return Recommendation(status="recommended", product_id=ids[0], alternatives=ids[1:],
                          highlight_ids=local_highlights(ids, evidence, profile.priorities), notes=notes)


def valid_highlights(decision: Recommendation, packs: list[EvidencePack], priorities):
    if decision.status != "recommended":
        return not decision.highlight_ids and decision.product_id is None and not decision.alternatives
    ids = [decision.product_id, *decision.alternatives[:1]]
    sources = {c.source_id: c for p in packs if p.product_id in ids for c in p.citations}
    highlights = decision.highlight_ids
    if (not 2 <= len(highlights) <= 6 or len(set(highlights)) != len(highlights)
            or not set(highlights) <= sources.keys()):
        return False
    rows = [sources[s] for s in highlights]
    top = [r for r in rows if r.product_id == decision.product_id]
    if len(top) < MIN_WITNESSES or not set(priorities) <= {t for r in top for t in r.themes}:
        return False
    if len(ids) > 1 and not any(r.product_id == ids[1] for r in rows):
        return False
    # Do not allow a remote summarizer to suppress available dissent.
    available_dissent = any(c.product_id == ids[0] and c.polarity in {"negative", "mixed"} for c in sources.values())
    return not available_dissent or any(c.polarity in {"negative", "mixed"} for c in top)


class ToolRuntime:
    """Per-run tool context. Raw batches never enter state, cache, or traces."""
    def __init__(self, gateway=None):
        self.gateway = gateway or CatalogGateway()
        self.rows = {}
        self.batches = {}
        self.packs = {}

    def understand(self, payload: UnderstandingInput):
        from .query_understanding import understand_query
        return understand_query(payload, self.gateway)

    def search(self, payload: SearchInput):
        profile, constraint = payload.profile, payload.profile.constraints
        notes = []
        if constraint.product_ids:
            ids, method = constraint.product_ids, "catalog_id_lookup"
        else:
            filters = self.gateway.recorded_filters(constraint)
            try:
                result = self.gateway.search(profile.search_text, filters, min(20, payload.limit*3), payload.method)
            except (OSError, FileNotFoundError, ImportError):
                if payload.method != "hybrid_char":
                    raise
                result = self.gateway.search(profile.search_text, filters, min(20, payload.limit*3), "bm25")
                notes.append("شاخص Hybrid در دسترس نبود؛ BM25 با همان شرط‌ها اجرا شد.")
            ids = list(dict.fromkeys(identifier(x["product_id"]) for x in result.get("items", [])))
            ids = ids[:min(20, payload.limit*3)]
            method = result.get("retrieval_method", payload.method)
            notes.extend(str(n) for n in result.get("search_notes", [])[:8])
        rows = self.gateway.facts(ids)
        self.rows.update(rows)
        candidates = []
        for rank, pid in enumerate(ids, 1):
            row = rows.get(pid)
            if not row:
                notes.append(f"شناسه {pid} در داده کاتالوگ موجود نیست.")
                continue
            candidates.append(candidate_from_row(row, rank, relevance(profile.search_text, row, explicit=bool(constraint.product_ids), strict_anchor=profile.search_anchor)))
        if not constraint.product_ids:
            # Prefer eligible candidates within a bounded overfetch. Retain
            # rejected rows only up to the same limit so the audit is useful.
            candidates.sort(key=lambda c: (bool(check_candidate(c, constraint)), c.retrieval_rank))
            candidates = candidates[:payload.limit]
        return SearchOutput(candidates=candidates, retrieval_method=method, notes=notes)

    def constraints(self, p: CheckInput):
        accepted, rejected = [], []
        for c in p.candidates:
            reasons = check_candidate(c, p.profile.constraints)
            if reasons:
                rejected.append(Rejection(product_id=c.product_id, reasons=reasons))
            else:
                accepted.append(c)
        return ConstraintOutput(accepted=accepted, rejected=rejected)

    def retrieve(self, p: RetrieveInput):
        pid = p.candidate.product_id
        if not set(p.priorities) <= FACETS.keys():
            raise ValueError("Unknown facet")
        batch = self.gateway.get_reviews(pid)
        if batch.product_id != pid:
            raise ValueError("Review batch product mismatch")
        self.batches[pid] = {r["comment_id"]: r for r in batch.reviews if r.get("product_id") == pid}
        question = "نظر خریداران"
        if p.priorities:
            question += " درباره " + " و ".join(FACETS[t] for t in p.priorities)
        selection = EvidenceSelector([*self.batches[pid].values()], top_k=MAX_EVIDENCE).select_batch(question, batch)
        citations = []
        requested = set(p.priorities)

        def make_citation(e):
            cid = identifier(e["comment_id"])
            row = self.batches[pid].get(cid, {})
            text, pol = e["text"], e["polarity"]
            # When several aspects share a short comment, prefer its literal
            # full field over one narrow clause (one witness per comment ID).
            # This avoids artificially losing coverage in multi-aspect queries.
            if requested:
                sources = row.get("source_fields") or {}
                for field in FIELDS:
                    if e["source"] not in {field, sources.get(field)}:
                        continue
                    raw = row.get(field)
                    if (isinstance(raw, str) and text in raw and len(raw.strip()) <= 470 and
                            len(_themes(norm(raw), NORMAL_THEMES) & requested) >
                            len(_themes(norm(text), NORMAL_THEMES) & requested)):
                        text = raw.strip()
                        pol = polarity(field, norm(text), row.get("recommendation_status"))
                        break
            cite = Citation(source_id=citation_id(pid, cid), product_id=identifier(e["product_id"]),
                            comment_id=cid, text=text, source=e["source"], polarity=pol,
                            themes=sorted(_themes(norm(text), NORMAL_THEMES)))
            if not verify_citation(cite, row):
                raise ValueError("Evidence could not be verified against the original review")
            return cite

        citations = [make_citation(e) for e in selection.evidence]
        facets = []
        for theme in p.priorities:
            f = next((x for x in selection.facet_coverage if x["theme"] == theme), {})
            counts = {x["polarity"]: x["count"] for x in selection.theme_counts if x["theme"] == theme}
            # Targeted local rescue only when combined selection lacks a
            # witness or a supported aspect count. No made-up missing count.
            if f.get("matched_review_count", 0) and (not counts or not any(theme in c.themes for c in citations)):
                focused = EvidenceSelector([*self.batches[pid].values()], top_k=MAX_EVIDENCE).select_batch(
                    "نظر خریداران درباره " + FACETS[theme], batch)
                for item in focused.theme_counts:
                    if item["theme"] == theme:
                        counts.setdefault(item["polarity"], item["count"])
                if not any(theme in c.themes for c in citations):
                    for e in focused.evidence:
                        cite = make_citation(e)
                        if theme not in cite.themes:
                            continue
                        matches = [i for i, old in enumerate(citations) if old.comment_id == cite.comment_id]
                        if matches:
                            old = citations[matches[0]]
                            if (set(old.themes) & requested) <= (set(cite.themes) & requested):
                                citations[matches[0]] = cite
                                break
                        elif len(citations) < MAX_EVIDENCE:
                            citations.append(cite)
                            break
                f = next((x for x in focused.facet_coverage if x["theme"] == theme), f)
            facets.append(FacetStats(theme=theme, matched_reviews=f.get("matched_review_count", 0),
                                     positive=counts.get("positive", 0), negative=counts.get("negative", 0)))
        facets = [f.model_copy(update={"evidence_ids": [c.source_id for c in citations if f.theme in c.themes]}) for f in facets]
        pack = EvidencePack(product_id=pid, scope=selection.scope, complete_for_product=selection.complete_for_product,
                            total_reviews=selection.total_reviews, text_reviews=selection.text_review_count,
                            valid_labels=selection.valid_label_count, recommended=selection.recommended_count,
                            not_recommended=selection.not_recommended_count, no_idea=selection.no_idea_count,
                            relevant_reviews=selection.relevant_review_count, facets=facets, citations=citations,
                            reason=selection.reason)
        self.packs[pid] = pack
        return pack

    def stats(self, p: StatsInput):
        return StatsOutput(scores=rank_rows(p.profile, p.candidates, p.evidence))

    def rank(self, p: RankInput):
        return make_recommendation(p.profile, p.candidates, p.evidence, p.scores)

    def validate(self, p: ValidateInput):
        reasons = []
        cids = [c.product_id for c in p.candidates]
        # Independently verify product facts and matches from read-only source.
        rows = self.gateway.facts(cids) if cids else {}
        constraints_ok = len(cids) == len(set(cids))
        for c in p.candidates:
            source = rows.get(c.product_id)
            if not source or check_candidate(c, p.profile.constraints):
                constraints_ok = False
                continue
            expected = candidate_from_row(source, c.retrieval_rank,
                       relevance(p.profile.search_text, source, explicit=bool(p.profile.constraints.product_ids), strict_anchor=p.profile.search_anchor))
            if c != expected:
                constraints_ok = False
        packs_ok = len({e.product_id for e in p.evidence}) == len(p.evidence)
        citations_ok = True
        for e in p.evidence:
            if e.product_id not in cids or self.packs.get(e.product_id) != e:
                packs_ok = False
            rows = self.batches.get(e.product_id, {})
            if e.total_reviews != len(rows):
                packs_ok = False
            if any(not verify_citation(c, rows.get(c.comment_id)) for c in e.citations):
                citations_ok = False
        ranking = rank_rows(p.profile, p.candidates, p.evidence)
        ranking_ok = ranking == p.scores
        expected = make_recommendation(p.profile, p.candidates, p.evidence, ranking)
        decision = p.decision
        recommendation_ok = (expected.status, expected.product_id, expected.alternatives) == (
            decision.status, decision.product_id, decision.alternatives)
        if decision.status == "recommended":
            accepted_ids = [decision.product_id, *decision.alternatives]
            packs = {e.product_id: e for e in p.evidence}
            packs_ok = packs_ok and all(pid in packs and evidence_sufficient(packs[pid], p.profile.priorities)[0] for pid in accepted_ids)
        citations_ok = citations_ok and valid_highlights(decision, p.evidence, p.profile.priorities)
        checks = {"constraints_ok": constraints_ok, "evidence_ok": packs_ok, "ranking_ok": ranking_ok,
                  "citations_ok": citations_ok, "recommendation_ok": recommendation_ok}
        reasons.extend(k for k, v in checks.items() if not v)
        return Validation(passed=all(checks.values()), **checks, reasons=reasons)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    agent: str
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    handler: str
    description: str


TOOL_SPECS = (
    ToolSpec("parse_requirements", "Discovery", ShoppingRequest, Profile, "parse", "Parse requirements and budgets, no invented constraints"),
    ToolSpec("understand_query", "Query Understanding", UnderstandingInput, UnderstandingResult, "understand", "Normalize/reorder catalogue-backed product phrases; clarify ambiguous inputs without changing constraints"),
    ToolSpec("search_products", "Discovery", SearchInput, SearchOutput, "search", "Read existing bounded local index and catalogue"),
    ToolSpec("check_constraints", "Discovery", CheckInput, ConstraintOutput, "constraints", "Exact structured checks; unknown prices fail closed"),
    ToolSpec("retrieve_review_evidence", "Evidence", RetrieveInput, EvidencePack, "retrieve", "Retrieve scoped reviews and verify literal quotations"),
    ToolSpec("compute_priority_stats", "Recommendation", StatsInput, StatsOutput, "stats", "Compute local weighted signals with observed denominators"),
    ToolSpec("rank_candidates", "Recommendation", RankInput, Recommendation, "rank", "Rank only eligible candidates, or abstain"),
    ToolSpec("validate_recommendation", "Critic", ValidateInput, Validation, "validate", "Independent rule-based facts, evidence and rank validation"),
)
TOOL_BY_NAME = {s.name: s for s in TOOL_SPECS}
MAX_TOOL_CALLS = 20


class ToolRunner:
    """Strict allowlist, argument/result validation, call cap, safe tool trace."""
    def __init__(self, runtime, events, bridge=None, trace_context=None):
        self.runtime, self.events = runtime, events
        self.bridge, self.trace_context = bridge, trace_context
        self.calls = 0

    def call(self, agent, name, payload):
        start = perf_counter()
        spec = TOOL_BY_NAME.get(name)
        event = {"kind": "tool", "agent": agent, "tool": name, "status": "denied"}
        try:
            if spec is None or spec.agent != agent or self.calls >= MAX_TOOL_CALLS:
                raise PermissionError("Tool unavailable to this agent or call budget exhausted")
            self.calls += 1
            event["status"] = "invalid"
            validated = spec.input_schema.model_validate(payload)
            handler = parse_requirements if spec.handler == "parse" else getattr(self.runtime, spec.handler)
            event["status"] = "failure"
            if self.bridge:
                with self.bridge.span("shopping_tool_" + name, safe_input={"agent": agent},
                                      trace_context=self.trace_context) as obs:
                    result = spec.output_schema.model_validate(handler(validated))
                    self.bridge.update(obs, {"status": "success"})
            else:
                result = spec.output_schema.model_validate(handler(validated))
            event["status"] = "success"
            return result
        finally:
            event["elapsed_ms"] = round((perf_counter()-start)*1000, 3)
            self.events.append(event)


def tool_inventory():
    return [{"tool": s.name, "agent": s.agent, "input_schema": s.input_schema.__name__,
             "output_schema": s.output_schema.__name__, "side_effect": "read_only", "description": s.description}
            for s in TOOL_SPECS] + [
                {"tool": "create_mock_order", "agent": "Human Checkout", "input_schema": "ApprovedDraft",
                 "output_schema": "MockOrder", "side_effect": "simulated_local_only",
                 "description": "Accessible only through explicit, one-time human approval"}]
