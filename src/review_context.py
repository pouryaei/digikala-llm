"""Local, clause-level interpretation of the text supplied to prediction.

This is not a new recommendation classifier. It reports what the current
review explicitly says (overall evaluation, attributed aspect polarity, and
expressed recommendation), leaving the selected model and probabilities
untouched. No catalogue lookup, generated numbers, or API call is involved.
"""
from __future__ import annotations

from collections import defaultdict
import re

from .absa.extractor import clauses
from .absa.sentiment import _SPECULATION, generic_cues, resolve_polarities
from .absa.target_scope import comparative_risk, facet_scope, overall_comparison, scope_chunks
from .absa.taxonomy import BY_ID, aspect_hits, category_for, norm

VERSION = "review-context-v1"
_MAX_CHARS = 5000
_SIGNS = {"positive", "negative"}
_SENTENCE = re.compile(r"[.!؟?؛;…\r\n]+")
_COMMA = re.compile(r"[،,]+")
_AND = re.compile(r"\s+و\s+")
_LINK = re.compile(
    r"(?<!\w)(?:ول[یي](?:کن)?|اما|با[\s\u200c]+ا[یي]ن[\s\u200c]+حال|"
    r"با[\s\u200c]+وجود[\s\u200c]+ا[یي]ن|به[\s\u200c]+هر[\s\u200c]+حال|"
    r"با[\s\u200c]+ا[یي]ن[\s\u200c]+وجود|در[\s\u200c]+عوض|هرچند)(?!\w)"
)
_CONDITIONAL = re.compile(r"(?<!\w)(?:اگر|اگه|کاش|به شرط(?:ی)?|در صورتی که|ای کاش)(?!\w)")
_UNCONFIRMED = re.compile(
    r"(?<!\w)(?:مطم(?:ی|ئ)ن نیستم|نمی\s*دونم|هنوز نمی\s*تونم نظر بدم|"
    r"شنیدم|میگن|گفتن که|گفته شده)(?!\w)"
)
_OTHER_SUBJECT = re.compile(
    r"(?<!\w)(?:(?:مداد|مدل|محصول|کالا|برند|مارک)\s+(?:قبلی|رقیب|دیگه|دیگر)|"
    r"(?:اون|آن)\s+(?:مدل|برند|مداد|کالا|محصول)|قبلا\s+از)(?!\w)"
)

# Explicit predicate about the offered assortment, not any mention of a
# color, an opaque negative verb, or a claim about pigment quality.
_COLOR_NOUN = r"(?:رنگ(?:ش|اش|ا(?:ش)?|\s*ها(?:ی(?:ش)?|ش)?)?|رنگ\s*بندی(?:ش|اش)?)"
_VARIETY = r"(?:تنوع(?:ی)?|تنوع\s+رنگی|تنوع\s+رنگ(?:ش)?)"
_INTENSIFIER = r"(?:(?:خیلی|زیاد|چندان|اصلا|اصلن|واقعا|خاصی)\s+){0,3}"
_NO_HAVE = r"(?:ندار(?:ه|د|ند)|نداشت(?:ه)?|نیست(?:ند)?|نیس|نبود(?:ند)?|نمی\s*شه)"
_LOW = r"(?:کم(?:ه|ی)?|محدود(?:ه|ی)?)(?:\s+(?:است|هست|بود|داره|دارد|داشت))?"
_NEG_DIVERSITY = re.compile(
    rf"(?<!\w)(?:{_COLOR_NOUN}\s+{_INTENSIFIER}(?:{_VARIETY}\s+{_INTENSIFIER}{_NO_HAVE}|"
    rf"متنوع\s+{_NO_HAVE})|تنوع\s+(?:{_COLOR_NOUN}|رنگی)\s+{_INTENSIFIER}"
    rf"(?:{_LOW}|(?:زیاد(?:ی)?|خوب(?:ی|ه)?|کافی)?\s*{_NO_HAVE})|"
    rf"(?:تنوع(?:\s+رنگی)?|رنگ\s*بندی)\s+{_INTENSIFIER}(?:{_LOW}|"
    rf"(?:زیادی|زیاد|خوب(?:ی|ه)?|کافی)\s+{_NO_HAVE}|{_NO_HAVE}))(?!\w)"
)
_POS_DIVERSITY = re.compile(
    rf"(?<!\w)(?:تنوع\s+(?:{_COLOR_NOUN}|رنگی)\s+{_INTENSIFIER}"
    rf"(?:خوب(?:ه|ی)?|مناسب(?:ه)?|زیاد(?:ه|ی)?|بالا(?:ست|ی)?)(?:\s+(?:داره|دارد|داشت|است|بود))?|"
    rf"{_COLOR_NOUN}\s+{_INTENSIFIER}(?:متنوع(?:ه|ند|ن)?|تنوع\s+(?:خوبی|زیادی)\s+(?:داره|دارد|داشت)))(?!\w)"
)
_DIVERSITY_TARGET = re.compile(rf"(?<!\w)(?:{_COLOR_NOUN}|تنوع\s+رنگی)(?!\w)")
_WORTH = re.compile(r"(?<!\w)(?:می\s*ارز(?:ه|د|ید)|می\s*رز(?:ه|د)|میرزه)(?!\w)")
_VALUE_HAS = re.compile(r"(?<!\w)ارزش خرید\s+(?:داره|دارد|داشت)(?!\w)")
_NO_WORTH = re.compile(r"(?<!\w)(?:نمی\s*ارز(?:ه|د|ید)|نمی\s*رز(?:ه|د)|نمیرزه|ارزش\s+خرید\s+(?:نداره|ندارد|نداشت))(?!\w)")

# A whole-product predicate is separate from any facet predicate.
# Unknown general adjectives are not projected from e.g. «رنگ خوبی داره».
_PRODUCT = (
    r"(?:مداد(?:\s+(?:ابرو|چشم|لب))?|محصول|کالا|وسیله|کفش|کتانی|کیف|کرم|"
    r"گوشی|موبایل|هدفون|هندزفری|شارژر|لباس|پیراهن|کتاب|تبلت|لپ\s*تاپ|"
    r"جاروبرقی|شامپو|عطر|این\s+یکی|همین\s+یکی)"
)
_EVAL = r"(?:خوب(?:ی(?:ه)?|ه|ست)?|عالی(?:ه|ی|ست)?|بد(?:ی|ه)?|افتضاح(?:ه)?|قابل\s+قبول|مناسب(?:ه)?|معمولی(?:ه)?|متوسط(?:ه)?|ناامید\s*کننده)"
_MOD = r"(?:(?:واقعا|خیلی|بسیار|نسبتا|کاملا|چندان|اصلا|خیلی\s+هم)\s+){0,3}"
_START = r"(?:(?:من|برای\s+من|به\s+نظر(?:م|\s+من)?|بنظرم|به\s+نظرم|راستش|در\s+کل|در\s+مجموع|کلا(?:ً)?|به\s+طور\s+کلی)\s+){0,3}"
_PRODUCT_JUDGMENT = re.compile(
    rf"^{_START}(?:(?:این|همین|خود(?:ش)?)\s+)?{_PRODUCT}\s+(?P<predicate>{_MOD}{_EVAL})(?!\w)"
)
_SHORT_JUDGMENT = re.compile(
    rf"^{_START}{_MOD}{_EVAL}(?:\s+(?:بود(?:ه|ند)?|است|هست|نیست(?:م)?|نبود(?:ه)?))?(?!\w)"
    r"(?:\s+(?:و|که|برای)\s+.*)?$"
)
_GLOBAL_FRAME = re.compile(
    r"^(?:در\s+کل|در\s+مجموع|به\s+طور\s+کلی|کلا(?:ً)?|جمع\s*بندی)(?!\w)"
)
_PURCHASE_FEELING = re.compile(
    rf"(?<!\w)(?:از\s+(?:خرید(?:م|ش|ن(?:ش)?)?|این\s+{_PRODUCT}|این\s+یکی|محصول|کالا)|ازش)"
    r"\s+(?:خیلی\s+|واقعا\s+)?(?:راضی\w*|ناراضی\w*|رضایت|خوشم)(?!\w)"
    r"|^(?:من\s+)?(?:خیلی\s+|واقعا\s+)?(?:راضیم|ناراضیم|راضی\s+(?:ام|بودم|هستم|نیستم|نبودم)|دوستش\s+داشتم)(?!\w)"
)
_REC_POS = re.compile(
    r"(?<!\w)(?:(?:پیشنهاد|توصیه)\s+(?:می\s*کنم|می\s*کنیم|می\s*شه|می\s*شود)|"
    r"(?:خرید(?:ش)?|خریدن(?:ش)?)\s+(?:رو|را)\s+(?:پیشنهاد|توصیه)\s+می\s*کنم|"
    r"(?:حتما|حتمن)\s+(?:این(?:\s+یکی)?\s+(?:را|رو)\s+)?بخرید)(?!\w)"
)
_REC_NEG = re.compile(
    r"(?<!\w)(?:(?:پیشنهاد|توصیه)\s+(?:نمی\s*کنم|نمی\s*کنیم|نمی\s*شه|نمی\s*شود)|نخرید)(?!\w)"
)
_ADVICE_OTHER_ACTION = re.compile(
    r"(?<!\w)(?:به (?:تولیدکننده|فروشنده|سازنده)|(?:زیاد|کم|عوض|اضافه|اصلاح)\s+کن(?:ن|ند|ه|ید))(?!\w)"
)


_NEUTRAL_GENERAL = re.compile(r"(?<!\w)(?:معمولی(?:ه)?|متوسط(?:ه)?)(?!\w)")


def _has_predicate(text, category):
    text = norm(text)
    return bool(_NEG_DIVERSITY.search(text) or _POS_DIVERSITY.search(text)
                or _WORTH.search(text) or _NO_WORTH.search(text) or _VALUE_HAS.search(text)
                or _REC_POS.search(text) or _REC_NEG.search(text)
                or any(c.polarity in _SIGNS for c in generic_cues(text))
                or any(h.polarity in _SIGNS for h in aspect_hits(text, category)))


def _split_assertions(piece, category):
    # A conjunction separates evaluations only when both sides contain a
    # predicate. Do not split «کیفیت و رنگ عالی» or «نه خوب و نه بد».
    if re.search(r"(?<!\w)نه\s+.+\s+نه\s+", norm(piece)):
        yield piece
        return
    start = 0
    for m in _AND.finditer(piece):
        if _has_predicate(piece[start:m.start()], category) and _has_predicate(piece[m.end():], category):
            yield piece[start:m.start()]
            start = m.end()
    yield piece[start:]


def _literal_clauses(raw, field, category):
    """Split discourse while retaining verbatim spans and question boundaries."""
    start = 0
    for sep in (*_SENTENCE.finditer(raw), None):
        end = sep.start() if sep else len(raw)
        sentence = raw[start:end]
        start = sep.end() if sep else end
        if not sentence.strip() or (sep and any(ch in sep.group() for ch in "?؟")):
            continue
        for part in _LINK.split(sentence):
            # Keep conditional antecedent and consequent together until the
            # contrast boundary, so an unrealized claim doesn't become a fact.
            if _CONDITIONAL.search(norm(part)):
                continue
            for piece in _COMMA.split(part):
                for assertion in _split_assertions(piece, category):
                    yield from clauses(assertion, field, category)


def _collapse(signs):
    known = signs & _SIGNS
    if len(known) == 2:
        return "mixed"
    if known:
        return next(iter(known))
    return "neutral" if "neutral" in signs else "not_stated"


def _predicate_signs(text):
    cues = generic_cues(text)
    signs = {c.polarity for c in cues if c.polarity in _SIGNS}
    if not signs and (any(c.polarity == "unknown" for c in cues) or _NEUTRAL_GENERAL.search(text)):
        return {"neutral"}
    return signs


def _add(bucket, field, quote, polarity):
    record = {"field": field, "quote": quote, "polarity": polarity}
    if record not in bucket:
        bucket.append(record)


def _overall_signs(text, hits, category):
    # Exclude an adjective belonging to an explicitly named facet. A
    # product predicate at the beginning still stands if a feature follows.
    product = _PRODUCT_JUDGMENT.match(text)
    if product:
        following = [h.start for h in hits if h.start > product.end()]
        predicate = text[product.start("predicate"):min(following, default=len(text))]
        return _predicate_signs(predicate)
    if comparative_risk(text) and (sign := overall_comparison(text, category)):
        return {sign}
    if hits:
        return set()
    if (_GLOBAL_FRAME.match(text) or _PURCHASE_FEELING.search(text)
            or _SHORT_JUDGMENT.fullmatch(text)
            or any(c.polarity == "unknown" for c in generic_cues(text))):
        return _predicate_signs(text)
    return set()


def _facet_signs(text, hits, field, category):
    signals = {
        aid: {sign for sign, _ in values if sign in _SIGNS}
        for aid, values in resolve_polarities(text, hits, field).items()
    }
    # Limited variety is not negative color *quality*. It has a separate
    # name only in this interactive view, without changing RAG taxonomy.
    diversity = None
    if _NEG_DIVERSITY.search(text) and _DIVERSITY_TARGET.search(text):
        diversity = "negative"
    elif (match := _POS_DIVERSITY.search(text)) and not re.match(rf"\s+{_NO_HAVE}(?!\w)", text[match.end():]):
        diversity = "positive"
    if diversity:
        signals.pop("color", None)
        signals["color_diversity"] = {diversity}
    if _NO_WORTH.search(text):
        signals.setdefault("price", set()).add("negative")
    elif _WORTH.search(text) or _VALUE_HAS.search(text):
        signals.setdefault("price", set()).add("positive")
    # Price comparisons can have a scoped explicit direction even if
    # existing local sentiment cues don't cover the comparative predicate.
    target, forced, _ = facet_scope(text, category, "price", "selected")
    if target == "selected" and forced:
        signals["price"] = {forced}
    for aid, signs in signals.items():
        underlying = "color" if aid == "color_diversity" else aid
        target, forced, _ = facet_scope(text, category, underlying, "selected")
        if target != "selected" or (_OTHER_SUBJECT.search(text) and not forced):
            continue
        if forced:
            signs = {forced}
        for sign in sorted(signs):
            yield aid, sign


def _evidence_list(records):
    # Keep both signs even if one has many more mentions.
    return [r for s in ("positive", "negative", "neutral")
            for r in [x for x in records if x["polarity"] == s][:2]]


def _summary(overall, aspects):
    pos = [r["label"] for r in aspects if r["sentiment"] == "positive"]
    neg = [r["label"] for r in aspects if r["sentiment"] == "negative"]
    mixed = [r["label"] for r in aspects if r["sentiment"] == "mixed"]
    color_limit = next((r for r in aspects if r["aspect_id"] == "color_diversity"
                        and r["sentiment"] == "negative"), None)
    worth = next((r for r in aspects if r["aspect_id"] == "price"
                  and r["sentiment"] == "positive"
                  and any(e["polarity"] == "positive" and _WORTH.search(norm(e["quote"]))
                          and not _NO_WORTH.search(norm(e["quote"])) for e in r["evidence"])), None)
    if overall == "positive":
        opening = "ارزیابی کلی از محصول مثبت است"
        if color_limit:
            opening += "، اما تنوع رنگ را محدود یا ناکافی می‌داند"
            neg.remove(color_limit["label"])
        elif neg:
            opening += "، اما " + "، ".join(neg[:3]) + " را منفی ارزیابی کرده است"
            neg = neg[3:]
    elif overall == "negative":
        opening = "ارزیابی کلی از محصول منفی است"
        if pos and not worth:
            opening += "، هرچند " + "، ".join(pos[:3]) + " را مثبت ارزیابی کرده است"
            pos = pos[3:]
    elif overall == "mixed":
        opening = "دربارهٔ خود محصول هم ارزیابی مثبت و هم ارزیابی منفی بیان شده است"
    elif overall == "neutral":
        opening = "ارزیابی کلی از محصول خنثی یا معمولی است"
    else:
        opening = "ارزیابی کلیِ صریح دربارهٔ محصول در متن بیان نشده است"
    sentences = [opening]
    if worth:
        sentences.append(("با این حال، " if color_limit or neg or overall == "negative" else "")
                         + "محصول را به نسبت قیمتش ارزشمند می‌داند")
        pos.remove(worth["label"])
    for labels, direction in ((pos, "مثبت"), (neg, "منفی"), (mixed, "دوگانه")):
        if labels:
            sentences.append("، ".join(labels[:4]) + f": ارزیابی {direction}")
    return ". ".join(sentences) + "."


def interpret_review(text, title=None):
    """Return bounded, source-backed evaluations for a single valid review."""
    remaining = _MAX_CHARS
    fields = []
    seen = set()
    for field, raw in (("title_raw", title), ("body_raw", text)):
        if not isinstance(raw, str) or not remaining:
            continue
        raw = raw.strip()[:remaining]
        normalized = norm(raw)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        fields.append((field, raw))
        remaining -= len(raw)
    category = category_for(title=" ".join(raw for _, raw in fields))
    overall, advice = [], []
    aspects = defaultdict(list)
    for field, raw in fields:
        for chunk in scope_chunks(raw):
            if chunk.target != "selected":
                continue
            for quote in _literal_clauses(chunk.text, field, category):
                text = norm(quote)
                if _SPECULATION.search(text) or _UNCONFIRMED.search(text):
                    continue
                hits = aspect_hits(text, category)
                for aid, sign in _facet_signs(text, hits, field, category):
                    _add(aspects[aid], field, quote, sign)
                if _OTHER_SUBJECT.search(text) and not overall_comparison(text, category):
                    continue
                for sign in sorted(_overall_signs(text, hits, category)):
                    _add(overall, field, quote, sign)
                if _REC_POS.search(text) and not (_OTHER_SUBJECT.search(text) or _ADVICE_OTHER_ACTION.search(text)):
                    _add(advice, field, quote, "positive")
                if _REC_NEG.search(text) and not _OTHER_SUBJECT.search(text):
                    _add(advice, field, quote, "negative")
    overall_sentiment = _collapse({e["polarity"] for e in overall})
    expressed = _collapse({e["polarity"] for e in advice})
    items = [
        {"aspect_id": aid, "label": "تنوع رنگ" if aid == "color_diversity" else BY_ID[aid].label,
         "sentiment": _collapse({e["polarity"] for e in records}), "evidence": _evidence_list(records)}
        for aid, records in aspects.items()
    ]
    negative_aspect = any(r["sentiment"] in ("negative", "mixed") for r in items)
    positive_aspect = any(r["sentiment"] in ("positive", "mixed") for r in items)
    if overall_sentiment == "positive":
        profile = "positive_with_caveat" if negative_aspect else "positive"
    elif overall_sentiment == "negative":
        profile = "negative_with_benefit" if positive_aspect else "negative"
    elif overall_sentiment in ("mixed", "neutral"):
        profile = overall_sentiment
    else:
        profile = "aspect_specific" if items else "not_stated"
    return {
        "version": VERSION, "has_evidence": bool(overall or advice or items),
        "overall_sentiment": overall_sentiment, "profile": profile,
        "recommendation_intent": expressed if expressed != "not_stated" else "not_expressed",
        "overall_evidence": _evidence_list(overall), "recommendation_evidence": _evidence_list(advice),
        "aspects": items, "summary": _summary(overall_sentiment, items),
    }
