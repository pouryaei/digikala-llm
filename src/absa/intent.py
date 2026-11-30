"""Explicit review-intent routing before aggregation. Numeric catalogue
questions and unsupported free text retain the previous QA contract."""
from __future__ import annotations
import re
from .schemas import QueryIntent
from .taxonomy import aspect_hits, norm, active_aspects, BY_ID

POS = re.compile(r"(?<!نا)راضی|(?<!نا)رضایت|مزایا|نقاط قوت|نکات مثبت|نکته مثبت|ویژگی\s*(?:های|هایی)?\s*(?:خوب|مثبت)|خصوصیات\s*(?:خوب|مثبت)|خوبی\s*(?:ها)?|چی خوب|چه چیز.*خوب|دوست داشت|خوششان|خوششون|تعریف کرد|ویژگی\s*های\s*محبوب")
NEG = re.compile(r"ناراضی|نارضایتی|عدم رضایت|شکایت|ایراد|معایب|نقاط ضعف|نکات منفی|نکته منفی|ویژگی\s*(?:های|هایی)?\s*(?:بد|منفی)|خصوصیات\s*(?:بد|منفی)|بدی\s*ها|مشکل|نقص|چی بد|چه چیز.*بد")
BOTH = re.compile(r"خوب\s*و\s*بد|بد\s*و\s*خوب|مثبت\s*و\s*منفی|منفی\s*و\s*مثبت|قوت\s*و\s*ضعف|ضعف\s*و\s*قوت")
GENERAL = re.compile(r"خلاصه|جمع\s*بندی|در مجموع|کلیات|بازخورد|تجربه\s*(?:کاربران|خریداران|مردم)|(?:نظرات|نظر\s*ها|نظرهای|دیدگاه)\s*(?:کاربران|خریداران|مردم|این|محصول|رو|را|چیه|چطور|چیست)?|چه\s*گفته|چی\s*گفتن|چی\s*میگن|نظر مردم|نظر کاربران|نظر خریداران")
NUMERIC = re.compile(r"چند\s*(?:نفر|درصد|تا|نظر|مورد)|چه\s*درصد|تعداد|فراوانی|نرخ|درصد")
# Actual numeric recommendation/rating counts are not sentiments.
LEGACY_COUNT = re.compile(r"پیشنهاد\s*(?:خرید|کرد|نکرد|این)|نرخ\s*پیشنهاد|توصیه|امتیاز|میانگین|تعداد\s*(?:کل\s*)?نظر|چند\s*نظر\s*(?:ثبت|دارد|داره)")
VALUE = re.compile(r"ارزش\s*خرید|می\s*ارزه|میرزه|بخرم|خریدنش.*می\s*صرفه|پیشنهاد\s*خرید|توصیه\s*می")
SYNTH = re.compile(r"خلاصه|جمع\s*بندی|در مجموع|چرا|تحلیل|به\s*نظرت|نتیجه|اولویت|نسبت به|تصمیم|پرتکرار|بیشتر|مهم\s*ترین|مهمترین|تکرار")

def parse_intent(question, *, title=None, category="generic"):
    text = norm(question)
    if title and norm(title) in text:
        text = text.replace(norm(title)," ")
    pos, neg = bool(POS.search(text.replace("عدم رضایت",""))), bool(NEG.search(text))
    both = bool(BOTH.search(text)) or (pos and neg)
    numeric = bool(NUMERIC.search(text))
    synth = bool(SYNTH.search(text))
    if (numeric and LEGACY_COUNT.search(text)) or (VALUE.search(text) and not both and not (pos or neg)):
        return QueryIntent("legacy")
    hits = aspect_hits(text,category,query=True,all_categories=True)
    active = {a.id for a in active_aspects(category)}
    # When a phrase has a valid category variant (e.g. اثر/اثرگذاری),
    # ignore overlapping foreign category variants; a clearly unsupported
    # facet such as a shoe's battery remains requested and uncovered.
    ids = []
    for hit in hits:
        if hit.aspect_id not in active and any(h.aspect_id in active and h.start < hit.end and hit.start < h.end for h in hits):
            continue
        if hit.aspect_id not in ids:
            ids.append(hit.aspect_id)
    if "quality" in ids and any(BY_ID[x].group=="quality" and x!="quality" for x in ids):
        # Do not expand "کیفیت دوخت" to every construction aspect. Explicit
        # multi-aspect "کیفیت و دوخت" is still handled by the child.
        if re.search(r"کیفیت\s+(?:دوخت|زیره|چسب|جنس|لژ|چاپ|صحافی)",text):
            ids.remove("quality")
    if ids:
        return QueryIntent("aspect",tuple(ids),None if both or not(pos or neg) else "positive" if pos else "negative",numeric,synth or both)
    if both:
        return QueryIntent("both",(),None,numeric,True)
    if pos or neg:
        return QueryIntent("positive" if pos else "negative",(),"positive" if pos else "negative",numeric,synth)
    if re.search(r"(?:درباره|در\s*مورد|راجع\s*به)\s+(?!این (?:محصول|کالا)|محصول|کالا)[^؟?]+",text):
        return QueryIntent("legacy")
    if GENERAL.search(text) or re.fullmatch(r"نظراتش|نظرهاش|چطوره|خلاصه کن",text.strip(" ؟?")):
        return QueryIntent("general",(),None,numeric,True)
    return QueryIntent("legacy")
