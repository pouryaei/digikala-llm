"""Conservative reference and comparative-scope guards.

These guards are independent of the learned classifier. They establish which
entity is described, not a word-level sentiment for arbitrary clauses.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
from .taxonomy import norm,aspect_hits

@dataclass(frozen=True)
class ScopeChunk:
    text:str
    target:str  # selected, other, uncertain
    reason:str

_PREVIOUS=re.compile(r"(?<!\w)(?:من\s+)?(?:قبلا|قبلاً|پیش از این|قبل از این|پیش تر|پیش‌تر)(?!\w)")
_HISTORY_VERB=re.compile(r"استفاده|می\s*خریدم|می\s*زدم|داشتم|خریدم|می\s*گرفتم")
_SAME=re.compile(r"(?:همین|این)\s*(?:مدل|محصول|کالا|برند|مارک)|همینو|همین رو")
_OTHER=re.compile(r"برند(?:های)?\s*(?:دیگه|دیگر|قبلی|رقیب)|مارک(?:های)?\s*(?:دیگه|دیگر|قبلی)|مدل\s*قبلی|محصول\s*قبلی")
_COMPARATIVE=re.compile(
    r"(?<!\w)از\s+(?!نظر\s|لحاظ\s|جهت\s|بابت\s)(?P<ref>[^،؛.!؟]{2,135}?)\s+(?:هم\s+)?"
    r"(?P<pred>بهتر|بدتر|ارزان\s*تر|ارزون\s*تر|گران\s*تر|گرون\s*تر|مناسب\s*تر|کم\s*تر|بیشتر|پایین\s*تر|بالا\s*تر)(?:ه|ست|است|تر)?(?!\w)"
)
_REFERENCE=re.compile(r"برند|مارک|مدل|کالا|محصول|رقیب|قبلی|دیگه|دیگر|گران|گرون|ارزون|ارزان|معروف")
_PRICE_SUBJECT=re.compile(r"(?<!\w)قیمت(?:ش(?:م|هم)?|م)?(?!\w)")
_PRICE_CHANGE=re.compile(r"(?:پایین\s*تر|کم\s*تر|ارزان\s*تر|ارزون\s*تر|بالا\s*تر|بیشتر|گران\s*تر|گرون\s*تر)(?:ه|ست|است)?(?!\w)")
_PRICE_POS=re.compile(r"پایین|کم\s*تر|ارزان|ارزون")
_COMPARISON_SIGNAL=re.compile(r"(?:بهتر|بدتر|مقایسه|نسبت به|قبلا|مارک\s*های|برند\s*های|گران\s*ترین|گرون\s*ترین)")
_NEAR_CURRENT=re.compile(r"(?<!\w)(?:این\s*(?:یکی|محصول|مدل|کالا|مداد)|همین\s*(?:محصول|مدل)|قیمتش(?:م|هم)?)(?!\w)")

def scope_chunks(raw,product=None):
    """Keep literal original slices; distinguish a previous product only
    where a purchase/use history has a credible change-of-target boundary."""
    brand=norm((product or {}).get("brand") or "")
    brand_term=re.escape(brand) if brand and brand not in {"متفرقه","نامشخص","بدون برند"} else ""
    current=r"این(?:\s+(?:یکی|محصول|مدل|کالا|مداد|را|رو))?"
    if brand_term:current=rf"(?:{current}|{brand_term})"
    switch=re.compile(
        rf"(?<!\w)(?:(?:یبار|یه\s*بار|یک\s*بار|این\s*بار|این\s*دفعه|حالا|الان)"
        rf"(?:\s+(?:گفتم|تصمیم گرفتم))?\s+(?:از\s+)?{current}(?!\w)"
        rf"|(?:اما|ولی|بعدش)\s+(?:حالا\s+)?{current}(?!\w))"
    )
    # One history transition at a time; preserve order and never replace
    # review text with a normalized or LLM-produced quotation.
    cursor=0
    while True:
        previous=_PREVIOUS.search(raw,cursor)
        if previous is None:break
        tail=raw[previous.end():]
        match=switch.search(raw,previous.end())
        end=match.start() if match else len(raw)
        previous_text=raw[previous.start():end]
        h=norm(previous_text)
        if not _HISTORY_VERB.search(h) and not _OTHER.search(h):
            if not match:break
            # Explicit prior brand reference + a clear current switch is
            # still evidence of two targets even without a use verb.
            if not _OTHER.search(h):break
        if _SAME.search(h) or (brand_term and re.search(rf"(?<!\w){brand_term}(?!\w)",h[:80])):
            break
        if raw[cursor:previous.start()].strip():
            yield ScopeChunk(raw[cursor:previous.start()].strip(),"selected","before_history")
        if previous_text.strip():
            yield ScopeChunk(previous_text.strip(),"other" if match or _OTHER.search(h) else "uncertain",
                             "prior_product_reference")
        cursor=end
        if not match:return
    if raw[cursor:].strip():yield ScopeChunk(raw[cursor:].strip(),"selected","current_review")

def reference_spans(text):
    return [m for m in _COMPARATIVE.finditer(text) if _REFERENCE.search(m.group("ref"))]

def comparative_risk(text):
    return bool(_COMPARISON_SIGNAL.search(norm(text)) or reference_spans(norm(text)))

def facet_scope(text,category,aspect_id,chunk_target):
    """Return (target, forced_sign, reason). Only explicit current predicate
    or an identified comparison referent can cause a hard decision."""
    if chunk_target!="selected":return chunk_target,None,"prior_or_unclear_target"
    text=norm(text)
    refs=reference_spans(text)
    # Presence is independent of sentiment. Require an actual
    # freshness/expiry witness rather than a discourse or event-time cue.
    if aspect_id=="freshness" and not any(h.aspect_id=="freshness" for h in aspect_hits(text,category)):
        return "absent",None,"aspect_not_supported"
    if aspect_id=="price":
        for subject in _PRICE_SUBJECT.finditer(text):
            # Current singular possessive, or "قیمت این محصول". Never use
            # "قیمتشون" or a bare comparator noun as the current subject.
            inside=any(m.start("ref")<=subject.start()<m.end("ref") for m in refs)
            tail=text[subject.end():subject.end()+110]
            if inside or re.match(r"\s*(?:برند|مارک|مدل|محصول|کالا)(?:های)?\s*(?:قبلی|دیگر|دیگه|رقیب)",tail):continue
            if not ("ش" in subject.group() or re.match(r"\s*(?:این|محصول)",tail) or subject.group()=="قیمت"):
                continue
            change=_PRICE_CHANGE.search(tail)
            if not change:continue
            between=tail[:change.start()]
            # Do not leap over a second predicate or a separate contrast.
            if len(between.split())>12 or re.search(r"(?<!\w)(?:ولی|اما|قیمتشون|قیمت برند)(?!\w)",between):continue
            if re.search(r"مطمئن نیستم|شاید|ممکنه|احتمال",between):continue
            return "selected","positive" if _PRICE_POS.search(change.group()) else "negative","explicit_current_price_comparison"
        for ref in refs:
            pred=ref.group("pred")
            if re.search(r"ارزان|ارزون|گران|گرون",pred):
                if re.search(r"(?<!\w)که(?!\w)",ref.group("ref")) and re.search(r"بهتر|بدتر",text[ref.end():]):
                    return "uncertain",None,"embedded_reference_predicate"
                return "selected","positive" if _PRICE_POS.search(pred) else "negative","current_relative_price"
    for ref in refs:
        hits=[h for h in aspect_hits(text,category) if h.aspect_id==aspect_id]
        if hits and all(ref.start("ref")<=h.start and h.start<ref.end("ref") for h in hits):
            # The comparator's attributes do not establish the selected
            # product's value or polarity. Omit rather than infer.
            return "other",None,"attribute_of_comparison_reference"
    # A named previous/other-product subject can occur outside an "از"
    # comparative frame. Don't leak its praise or complaint to this item.
    if _OTHER.search(text) and not refs:
        explicit_current=bool(_NEAR_CURRENT.search(text))
        if not explicit_current:
            return "other",None,"explicit_other_product_subject"
        if not re.search(r"(?<!\w)(?:ولی|اما)(?!\w)",text):
            return "uncertain",None,"unresolved_multi_entity_scope"
    # Explicit evaluated comparison about *this* facet.
    for ref in refs:
        pred=ref.group("pred")
        if pred in ("بهتر","بدتر"):
            h=[h for h in aspect_hits(text[:ref.start()],category) if h.aspect_id==aspect_id]
            if h and re.search(r"از (?:نظر|لحاظ)|بابت",text[:ref.start()]):
                return "selected","positive" if pred=="بهتر" else "negative","explicit_facet_comparison"
    return "selected",None,"current_review"

def overall_comparison(text,category):
    t=norm(text);refs=reference_spans(t)
    if not refs:return None
    for ref in refs:
        if ref.group("pred") not in ("بهتر","بدتر"):continue
        outside=[h for h in aspect_hits(t,category) if not (ref.start("ref")<=h.start<ref.end("ref"))]
        if not outside:
            return "positive" if ref.group("pred")=="بهتر" else "negative"
    return None
