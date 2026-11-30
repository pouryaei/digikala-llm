"""Conservative clause-level polarity with negation and proximity.

Cues are assigned to their nearest aspect, not broadcast to every aspect
or inherited from the user's product recommendation/rating.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
from .taxonomy import matches
from .schemas import Hit

# Match the *complete* negative construction before collecting standalone
# sentiment words. Persian adjectives can also act as nouns: «بدی»، «خوبی»،
# «ضعفی». A negated fault is mild positive evidence; a negated praise is
# negative. This is lexical context, not an assertion of excellent quality.
# Use bounded inflections instead of an arbitrary gap across clauses.
_EVAL_SUFFIX = r"(?:\s?(?:ی|ای|هایی)|ه|م|ست|ترین|تر)?"
_NEG_MODIFIER = r"(?:(?:هم|اصلا(?:ً)?|اصلن|واقعا(?:ً)?|خیلی|زیاد|چندان|چندانی|خاص|خاصی|آنچنانی|انچنانی|چیزی)\s+){0,2}"
_NEG_VERB = (
    r"(?:نیست\w*|نیس|نبود\w*|نباش\w*|نشد\w*|ندار\w*|نداشت\w*|"
    r"نمی\s*باش\w*|نمی\s*باشد|نمی\s*داره|نمیداره)"
)
_PRAISE_STEMS = (
    r"خوب|عالی|راحت|مناسب|محکم|نرم|زیبا|سبک|ارزان|ارزون|راضی|رضایت|"
    r"باکیفیت|با کیفیت|انعطاف پذیر|به صرفه|مفید|تمیز|دقیق|استاندارد|روان|"
    r"خنک|جالب|قوی|مرغوب|قابل قبول"
)
_FAULT_STEMS = (
    r"بد|بی کیفیت|بیکیفیت|ضعیف|ضعف|زشت|سنگین|گران|گرون|سفت|خشک|"
    r"کثیف|خراب|خرابی|شکننده|بدبو|نامناسب|مشکل|ایراد|نقص|عیب|تاخیر|"
    r"ناراحت|ناراضی|نامرغوب|بی دوام|کم دوام|کاستی|فیک|تقلبی|خارش|سوزش|قرمزی|التهاب"
)
def _negated_eval(stems):
    return (r"(?<!\w)(?:(?:هیچ|اصلا(?:ً)?|اصلن|خیلی|چندان|واقعا(?:ً)?)\s+){0,2}"
            rf"(?:{stems}){_EVAL_SUFFIX}\s+{_NEG_MODIFIER}{_NEG_VERB}(?!\w)")

_NEGATED_PRAISE = re.compile(_negated_eval(_PRAISE_STEMS))
_NEGATED_FAULT = re.compile(
    _negated_eval(_FAULT_STEMS)
    + r"|(?<!\w)بدون\s+(?:هیچ\s*گونه\s+|هیچ\s+)?(?:اذیت(?: کردن)?(?: پا)?|درد|خستگی|نویز|خرابی|مشکل|ایراد|چسب کاری|خشکی|لگ)(?!\w)"
    + r"|(?<!\w)(?:پام(?:و| رو)?|پا(?: را| رو)?|محصول|زیره|چسب|جنس)?\s*(?:اذیت|درد|خراب|پاره|جدا|کنده|شکسته|لیز|سر)\s*(?:نمی\s*کن\w*|نکرد\w*|نگرفت\w*|نمی\s*خور\w*|نخورد\w*|نمی\s*ش\w*|نشد\w*)(?!\w)"
)
# An explicit balanced idiom with neither side asserted describes a neutral
# assessment. Suppress the nested individual evaluative words; don't guess.
_NEUTRAL_POS = r"(?:خیلی\s+)?(?:خوب|عالی|مناسب)(?:ه|است|ست)?(?:\s+(?:است|هست|بود))?"
_NEUTRAL_NEG = r"(?:خیلی\s+)?(?:بد|ضعیف|نامناسب)(?:ه|است|ست)?(?:\s+(?:است|هست|بود))?"
_NEUTRAL_BALANCE = re.compile(
    rf"(?<!\w)(?:نه\s+{_NEUTRAL_POS}\s*(?:و\s+)?نه\s+{_NEUTRAL_NEG}"
    rf"|نه\s+{_NEUTRAL_NEG}\s*(?:و\s+)?نه\s+{_NEUTRAL_POS})(?!\w)"
)
_SPECULATION = re.compile(r"به احتمال|احتمال زیاد|احتمال(?:ا|اً| داره| دارد)|ممکنه|ممکن است|فکر (?:می\s*کنم|کنم).{0,55}(?:بشه|بشود|شود|خواهد|بشه|بره|بپره)|خواهد شد|خواهد رفت|خواهد گرفت|فکر نکنم|مطمئن نیستم|امیدوارم|می\s*ترسم|هنوز (?:استفاده|امتحان) نکرد|نمی\s*دانم|نمیدونم|نمی دونم|شاید")
POSITIVE = tuple("خوب|عالی|جالب|سالم|مناسب|راضی|رضایت دارم|درجه یک|مرغوب|با کیفیت|باکیفیت|بی نقص|بد نیست|بی نظیر|استاندارد|دقیق|درست|خوبی|رضایت بخش|کار راه انداز|محکم|پسندیدم|دوست داشتم|خوشم امد|خوشم اومد|خوش ساخت|قابل قبول|مطلوب|با دوام|معقول|مناسبه|عالیه|بی مشکل|بی ایراد|کم نقص".split("|"))
NEGATIVE = tuple("بد|ضعیف|بی کیفیت|بیکیفیت|نامرغوب|نامناسب|افتضاح|نابود|مورد پسندم نبود|مورد پسند نبود|خوشم نیامد|اشغال|مزخرف|پایین|ناقص|ناامید|مایوس|ناراضی|بدترین|خراب|خرابی|مشکل دار|مشکل داشت|ایراد داشت|نقص داشت|بی دوام|کم دوام|بدردنخور|به درد نمی خورد|به درد نمیخوره|خوشم نیومد|راضی نبودم|ناخوشایند|جدا شد|جدا میشه|جدا می شود|کنده شد|کنده میشه|کنده می شود|پاره شد|در رفت|زود وا رفت|زود وامیره|ضعیفه|بد بود|خشک|سفت|زشت|نازک|شکننده|بدقواره".split("|"))

@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    polarity: str
    strength: int = 1
    aspect_id: str | None = None


def _overlap(a,b):
    return a.start < b.end and b.start < a.end


def _gap(a,b):
    return max(0, max(a.start,b.start)-min(a.end,b.end))


def generic_cues(text):
    strong = [Cue(m.start(),m.end(),p,4) for p,regex in
              (("unknown",_NEUTRAL_BALANCE),("negative",_NEGATED_PRAISE),
               ("positive",_NEGATED_FAULT)) for m in regex.finditer(text)]
    # Negated phrase «بد نیست» must win over «بد», and «خوب نیست»
    # over «خوب». A generic evaluative word inside a negated phrase is not a separate cue.
    raw = [Cue(m.start(),m.end(),p,2) for p,terms in (("positive",POSITIVE),("negative",NEGATIVE)) for m in matches(text,terms)]
    result = []
    for c in sorted(strong,key=lambda c:(-(c.end-c.start),c.start)):
        if not any(_overlap(c,d) for d in result):
            result.append(c)
    for c in sorted(raw,key=lambda c:(-(c.end-c.start),c.start)):
        if not any(_overlap(c,d) for d in result):
            result.append(c)
    return result


def _near_negation(text,h):
    after = text[h.end:h.end+27].lstrip()
    before = text[max(0,h.start-23):h.start].rstrip()
    # Explicit negation on an aspect-specific evaluative synonym.
    if re.match(rf"^{_NEG_MODIFIER}{_NEG_VERB}(?!\w)",after):
        return True
    if re.search(r"(?:^|\s)نه\s*$",before):
        return True
    return False


def resolve_polarities(text, hits: list[Hit], field):
    """{aspect_id: (polarity, method)}; unknowns remain explicit.

    Contradictory explicit cues in a single clause are kept as two mentions.
    A field hint is lower priority than any actual local cue.
    """
    if not hits:
        return {}
    aspects = sorted({h.aspect_id for h in hits})
    if _SPECULATION.search(text):
        # A clause containing a future prediction is not counted as observed
        # unless an independent explicit statement was split beforehand.
        return {a:[("unknown","speculative_or_uncertain")] for a in aspects}
    cues=generic_cues(text)
    if re.search(r"(?:کیفیت|باکیفیت|با کیفیت)\s+(?:معمولی|متوسط)",text):
        cues=[c for c in cues if not (c.polarity=="positive" and re.search(r"کیفیت",text[c.start:c.end]))]
    by_id={a:[] for a in aspects}
    # Evaluate specific aliases separately, e.g. «زود کثیف» or «سبک».
    explicit=[]
    for h in hits:
        if h.polarity=="unknown":
            continue
        surface=text[h.start:h.end]
        # Nominal aspect words aren't praise in body/title by themselves.
        if surface in {"راحتی","سبکی","نرمی","انعطاف پذیری","وزن","سنگینی"}:
            context=text[max(0,h.start-18):h.end+12]
            if not re.search(r"(?:خیلی|بسیار|کفش)\s+راحتی|راحتی\s+(?:است|هست)",context):
                continue
        # Neither ordinary/medium quality nor just a neutral quantity is praise.
        if h.aspect_id=="quality" and re.search(r"(?:کیفیت|باکیفیت|با کیفیت)\s+(?:معمولی|متوسط)",text):
            continue
        if any(c.strength==4 and _overlap(c,h) for c in cues):
            continue
        pol=h.polarity
        if _near_negation(text,h):
            pol="negative" if pol=="positive" else "positive"
        explicit.append(Cue(h.start,h.end,pol,3,h.aspect_id))
    for c in explicit:
        by_id[c.aspect_id].append(c)
    for c in cues:
        if re.search(r"(?:دوباره|قبلیه|از قبلی|باز هم)\s*(?:راضی|خرید)", text) and "راضی" in text[c.start:c.end]:
            continue
        # A phrase defined for a specific aspect outranks a generic cue
        # within that phrase (e.g. «زیره ضعیف»).
        owned = {e.aspect_id for e in explicit if e.start<=c.start and c.end<=e.end}
        if owned:
            continue
        # Local nearest target, not all targets in the same long clause.
        close=[h for h in hits if _gap(c,h)<=42 and
               len(text[min(c.end,h.end):max(c.start,h.start)].split())<=6]
        if not close:
            continue
        ranked=sorted(close,key=lambda h:(_gap(c,h), h.start>c.start,
                    -(h.end-h.start), h.aspect_id))
        best=ranked[0]
        by_id[best.aspect_id].append(c)
        # Shared adjective on a real coordinated noun phrase, e.g.
        # «جنس و دوخت عالی»; never project onto a separate evaluated clause.
        if best.start<c.start:
            # Walk the whole coordinated noun list, not only the immediately
            # previous noun. Stop at the first non-coordination boundary.
            cursor=best.start
            seen={best.aspect_id}
            for h in sorted(close,key=lambda x:(-x.end,-x.start)):
                if h.aspect_id in seen or h.end>cursor:
                    continue
                between=text[h.end:cursor].strip()
                if re.fullmatch(r"(?:و|یا)",between):
                    if not by_id[h.aspect_id]:by_id[h.aspect_id].append(c)
                    seen.add(h.aspect_id);cursor=h.start
                else:
                    break
    out={}
    for aid, signals in by_id.items():
        if signals:
            # Strong explicit negation around a target overrides overlapping
            # weaker signals. Separate cues with opposite signs are retained.
            strongest=[c for c in signals if not any(d.strength>c.strength and _overlap(c,d) for d in signals)]
            # An explicit adjective overrides a bare implicit target signal
            # if they are adjacent and contradictory (e.g. «راحتی خوبی نیست»).
            if any(c.strength==4 for c in strongest):
                stronger=[c for c in strongest if c.strength==4]
                strongest=[c for c in strongest if c.strength==4 or not any(_gap(c,d)<=12 for d in stronger)]
            labels=[(p,"clause_context") for p in ("positive","negative")
                    if any(c.polarity==p for c in strongest)]
            out[aid]=labels or [("unknown","no_clear_aspect_polarity")]
        elif field in {"advantages_raw","disadvantages_raw"} and not (cues or explicit):
            # Bare explicit list items can be useful, but the field is noisy.
            # Never override actual wording or infer a polarity for a different
            # aspect from the sign of a whole review.
            out[aid]=[("positive" if field=="advantages_raw" else "negative","structured_field_hint")]
        else:
            out[aid]=[("unknown","no_clear_aspect_polarity")]
    return out
