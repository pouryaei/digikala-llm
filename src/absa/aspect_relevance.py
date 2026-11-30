"""Conservative aspect-presence checks for polysemous Persian cues.

These checks run BEFORE sentiment cues are assigned. They answer whether a
particular lexical span is evidence about the requested attribute, NOT what
sentiment it carries. The input is normalized by taxonomy.norm.
"""
from __future__ import annotations
import re

# Include colloquial deixis, personal pronouns, onset and event expressions.
# A sentence-initial adverb or connective is not a property of the product.
_FRESH_ADVERB = re.compile(
    r"^(?:که(?:\s|$)|من(?:\s|$)|ما(?:\s|$)|اون(?:\s|$)|منم(?:\s|$)|"
    r"ازش(?:\s|$)|از\s+(?:این|اون|آن|محصول|کالا|مداد|کرم)(?:\s|$)|"
    r"دار(?:م|یم|ه|ند|ن)(?:\s|$)|داشتم(?:\s|$)|"
    r"(?:استفاده|شروع|خرید|خریدم|خریدیم|خریده|گرفتم|گرفتیم|گرفته|گرفتن|"
    r"باز|بازش|رسید|رسیده|اومد|آمد|تحویل|سفارش|امتحان|تست|فهمیدم|متوجه|"
    r"دیدم|شنیدم|زدم|خوردم|گفتم|داریم|میخوام|می\s+خوام|"
    r"قیمت\w*|کیفیت\w*|رنگ\w*|پوست\w*|مو\w*|از\s+نظر|"
    r"یک|یه|دو|سه|چند|امروز|دیروز|هفته|ماه|روز|ساعت|الان|حالا)(?:\s|$)|"
    r"[0-9۰-۹]+(?:\s|$))"
)
_FRESH_PREDICATE = re.compile(
    r"^(?:بود(?:ند|م)?|هست(?:ند)?|است|ست|نیست|نبود|باشه|باشد|تر(?:ین)?|"
    r"به\s+نظر\s+می(?:اد|\s+اد|رسه|\s+رسه)|بودن|تولید\s+(?:شده|شده\s+بود)|"
    r"و\s+(?:سالم|خوش\s*مزه|خوش\s+طعم|خوشبو|با\s+کیفیت|مرغوب|نرم|"
    r"خوب|عالی|ترد|تمیز|مرطوب|خوش\s+عطر|آبدار))(?:\s|$)"
)
_DATE_EVENT = re.compile(
    r"^(?:خرید\w*|سفارش\w*|تحویل\w*|دریافت\w*|ارسال\w*|ثبت\w*|"
    r"باز\s+کردن|استفاده\w*|پرداخت\w*|تولد\w*|روز\s+خرید)(?:\s|$)"
)
_DATE_PREDICATE = re.compile(
    r"^(?:(?:مصرف\w*|انقضا\w*|تولید\w*|دار|گذشته|نگذشته|داشت|نداشت|داره|نداره|دارد|ندارد|"
    r"مناسب(?:ه)?|خوب(?:ه|ی)?|عالی(?:ه)?|طولانی|کوتاه|نزدیک|دور|معتبر|"
    r"گذشته\s+بود|تمام\s+شده|تموم\s+شده|روی\s+(?:بسته|جعبه|کالا|محصول)|"
    r"و\s+(?:کیفیت|قیمت|بسته\s+بندی|جنس)|تا\s+[0-9۰-۹]+)(?:\s|$))"
)
_DURATION_CONTEXT = re.compile(
    r"(?:\b(?:تا|روی|رو|بر|به\s+مدت)\s+(?:\w+\s+){0,4}|"
    r"\b(?:روز|ساعت|دقیقه|هفته|ماه|سال)\s*)$"
)
_DATE_EXPLICIT = re.compile(
    r"(?<!\w)(?:تاریخ\w*\s+(?:مصرف|تولید|انقضا|دار|گذشته|نگذشته)\w*|انقضا\w*|"
    r"منقضی\w*|تازگی\w*|کهنه\w*)(?!\w)"
)


def freshness_hit_relevant(text: str, start: int, end: int) -> bool:
    """Whether this matched span refers to product freshness or expiry.

    A valid independent cue elsewhere in the same clause must not give an
    unrelated occurrence of «تازه» positive polarity. Check each span.
    """
    surface=text[start:end]
    tail=text[end:].lstrip(" ،؛.!؟?:-")
    left=text[:start].rstrip(" ،؛.!؟?:-")
    if surface.startswith("تازگی"):
        # «به تازگی خریدم» = recently bought, not freshness.
        if re.search(r"(?<!\w)به$",left) or _FRESH_ADVERB.match(tail):
            return False
        return True
    if surface.startswith("تازه"):
        if _FRESH_ADVERB.match(tail):
            return False
        # A new model/color/version is not necessarily a fresh product.
        if re.search(r"(?<!\w)(?:مدل|رنگ|طرح|برند|سری|نسخه|تجربه)$",left):
            return False
        if re.match(r"^بود\s+که(?:\s|$)",tail):
            return False
        # Standalone adjective or copular/comparative variation.
        if surface in ("تازه","تازهه","تازهست","تازهتر","تازهترین","تازهتره"):
            # A bare discourse fragment «تازه، ...» is ambiguous after
            # clause segmentation. Require a modifier, subject or predicate.
            return bool((not tail and left) or _FRESH_PREDICATE.match(tail))
        return False
    if surface.startswith("تاریخ"):
        if _DATE_EXPLICIT.search(surface):
            return True
        if _DATE_EVENT.match(tail):
            return False
        # A bare date is ambiguous, except a review-style explicit evaluation,
        # coordination or a relevant field subject. Preserve shared predicates.
        return bool(_DATE_PREDICATE.match(tail))
    if surface.startswith("مانده"):
        if _DURATION_CONTEXT.search(left+" "):
            return False
        # «مانده» as predicate can mean stale; an explicit expiry expression
        # does not make remaining-time language a negative cue.
        return bool((not tail and left) or re.match(r"^(?:بود|است|هست|نیست|نبود|و\s+(?:کهنه|خراب))(?:\s|$)",tail))
    return bool(_DATE_EXPLICIT.search(surface))
