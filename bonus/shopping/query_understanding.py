"""Local-first noisy Persian query understanding, with conservative abstention.

This agent operates on the search phrase *after* hard requirements have been
parsed. Product IDs, structured filters, monetary units and bounds are not
rewritten. Local catalogue vocabulary provides anchors; only a bounded
ambiguous choice between catalogue-backed alternatives is model-eligible.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import re
from typing import Mapping

from bonus import retrieval
from src.catalog import open_catalog
from .schemas import FACETS, MAX_PRIORITIES, UnderstandingInput, UnderstandingResult

# A token like «چیز» can occur in a book title without identifying a product.
VAGUE = frozenset("چیز چیزی چیزا وسایل وسیله جنس محصول محصولات کالا کالایی کالای چیزی یه یک هرچی هرچیزی هدیه کادو سوغات همون اون این خوب خوبی عالی بهتر بهترین مناسب خاص معمولی ارزان ارزون گران گرون پیشنهاد معرفی بگو میخوام میخام میخواهم میخواهیم میخواست خواستم خرید بخرم بخر خریدن لازم نیاز دارم میشه میشد میتونی میتونید لطفا سلام درود خوبی مرسی ممنون چی چیه چه چطور چگونه واسه برا برای بهم برام میخوامش لطفن کن میخایم باشه باشن داشته باشه داره دارم میخواهم بگیرم بگیر قیمت بودجه استفاده کاربردی وسیله‌ای چیزی‌ای رو را و یا که از با لطفاً دستگاه تجهیزات جنسش چیزهای چیزهایی".split())
# Preference words are not product types, even if isolated titles use them.
# Physical product names such as باتری and رنگ are deliberately not excluded.
ASPECT_PREFIX = {
    "کیفیت": "کیفیت و جنس", "جنس": "کیفیت و جنس", "دوام": "کیفیت و جنس",
    "راحتی": "راحتی و وزن", "راحت": "راحتی و وزن", "وزن": "راحتی و وزن",
    "سبکی": "راحتی و وزن", "سبک": "راحتی و وزن",
    "اندازه": "اندازه و تناسب", "سایز": "اندازه و تناسب",
    "تناسب": "اندازه و تناسب", "ظاهر": "ظاهر و رنگ", "زیبایی": "ظاهر و رنگ",
    "قیمت": "قیمت و ارزش خرید", "ارزش": "قیمت و ارزش خرید",
    "عملکرد": "کارایی و عملکرد", "کارایی": "کارایی و عملکرد",
    "اصالت": "اصالت و مطابقت", "صدا": "صدا", "صدای": "صدا",
    "شارژ": "باتری و شارژ", "ارسال": "بسته‌بندی و ارسال",
}
NOT_TYPE = VAGUE | frozenset(ASPECT_PREFIX) | frozenset(
    "پیاده روی ورزش ورزشی خانگی روزمره سفر کار مدرسه اداری مردانه زنانه کودک دخترانه پسرانه سبک سنگین سفید مشکی سیاه آبی قرمز بزرگ کوچک جدید قدیمی مدل عدد کد بدون اصل اصلی تقلبی مناسب مهم مشکل اولویت نظر کیفیتش راحتیش".split()
)
# Rare but meaningful actual types are accepted when seen in catalogue.
COMMON_TYPES = frozenset("هدفون گوشی موبایل تبلت لپتاپ لپ کامپیوتر کوله کفش باتری شارژر هندزفری خودرو کتاب مداد کرم شامپو ماوس موس کیبورد صفحهکلید مانیتور تلویزیون ساعت کیف یخچال جارو پنکه دوچرخه کفش چادر اجاق پتو بالش تشک قاب محافظ کاغذ قهوه چای لباس شلوار کت رنگ عطر ادکلن کابل".split())
MONEY_MARKERS = ("بودجه", "تومان", "تومن", "ریال", "میلیون", "میلیارد", "هزار", "حداکثر", "حداقل", "سقف")
HARD_MARKERS = ("فقط", "حتما", "بدون", "الزاما", "باید", "نباید", "ضروری")
PREFERENCE_CLAUSE = re.compile(r"(?:^|\s)(?:که|اولویت|از نظر|مهم(?:ه| است)?|بر اساس)\s+", re.I)
PERSIAN_WORD = re.compile(r"^[\u0600-\u06ff]+$")
TYPE_QUESTION = "دقیقاً دنبال چه نوع کالایی هستید؟ نام کالا یا شناسهٔ محصول را وارد کنید."
AMBIGUOUS_QUESTION = "منظورتان کدام نوع کالا است؟ یکی از عبارت‌های پیشنهادی را در فرم وارد کنید."
BUDGET_QUESTION = "بخشی از بودجه یا واحد مبلغ مبهم است؛ مبلغ دقیق و واحد آن را در فرم مشخص کنید."
HARD_QUESTION = "یک شرط قطعی در متن مبهم است؛ محدودیت را دقیق و با فیلدهای مشخص بیان کنید."


@dataclass(frozen=True)
class Lexicon:
    heads: Mapping[str, int]
    words: frozenset[str]
    brands: frozenset[str]
    contexts: Mapping[str, Mapping[str, int]] = field(default_factory=dict)

    def is_type(self, token):
        return token not in NOT_TYPE and (token in self.heads or
                    (token in COMMON_TYPES and token in self.words))


def lexicon_from_rows(rows):
    heads, words, brands = Counter(), set(), set()
    contexts = defaultdict(Counter)
    for row in rows:
        title, brand, cat1, cat2, sub = row
        tokens = retrieval.canonical_tokens(str(title or ""))
        if tokens:
            heads[tokens[0]] += 1
            contexts[tokens[0]].update(set(tokens[1:]))
        words.update(tokens)
        brand_tokens = retrieval.canonical_tokens(str(brand or ""))
        brands.update(brand_tokens)
        words.update(brand_tokens)
        words.update(retrieval.canonical_tokens(" ".join(str(x or "") for x in (cat1, cat2, sub))))
    return Lexicon(dict(heads), frozenset(words), frozenset(brands), {k:dict(v) for k,v in contexts.items()})


@lru_cache(maxsize=3)
def _catalog_lexicon(path, size, mtime_ns):
    # The cache key is the read-only catalogue snapshot, not user text.
    cat = open_catalog(path)
    with cat.connection() as con:
        return lexicon_from_rows(con.execute("SELECT title_fa,brand,category1,category2,sub_category FROM products"))


def gateway_lexicon(gateway):
    # Explicit test/custom gateway adapters may provide their own vocabulary.
    if hasattr(gateway, "query_lexicon"):
        return gateway.query_lexicon()
    if hasattr(gateway, "catalog"):
        path = Path(gateway.catalog.path).resolve()
        stat = path.stat()
        return _catalog_lexicon(str(path), stat.st_size, stat.st_mtime_ns)
    products = getattr(gateway, "products", {})
    if isinstance(products, dict):
        return lexicon_from_rows((r.get("title_fa"), r.get("brand"), r.get("category1"), r.get("category2"),
                                  r.get("sub_category")) for r in products.values())
    # No source vocabulary: abstain rather than invent catalogue anchors.
    return Lexicon({}, frozenset(), frozenset())


def one_edit(a, b):
    """One insertion, deletion, substitution or adjacent transposition; no fuzzy numeric edits."""
    if a == b or any(c.isdecimal() for c in a+b) or abs(len(a)-len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0]+1 and
                a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    if len(a) < len(b):
        a, b = b, a
    i = next((i for i, (x, y) in enumerate(zip(a,b)) if x != y), len(b))
    return a[i+1:] == b[i:]


def _suggest_type(token, lexicon):
    if len(token) < 3 or not PERSIAN_WORD.fullmatch(token) or token in lexicon.words:
        return []
    options = [(k, n) for k, n in lexicon.heads.items()
               if lexicon.is_type(k) and n >= 4 and len(k) >= 3 and PERSIAN_WORD.fullmatch(k)
               and one_edit(token, k)]
    options.sort(key=lambda p: (-p[1], p[0]))
    return options[:4]


def _specific_search(terms, anchor_index, anchor, profile, *, replace=False):
    """Reorder around an identified product; preserve modifiers, brands and codes.

    Only known generic conversational filler and *already captured* review
    preferences are removed from a prefix. No arbitrary LLM rewrite is used.
    """
    tokens = list(terms)
    tokens[anchor_index] = anchor
    if anchor_index == 0 and not replace:
        return None
    prefix = [v for v in tokens[:anchor_index]
              if v not in VAGUE and ASPECT_PREFIX.get(v) not in profile.priorities]
    parts = [anchor, *prefix, *tokens[anchor_index+1:]]
    return " ".join(dict.fromkeys(t for t in parts if t)).strip()


def _recover_aspects(req, profile, lexicon):
    priorities = dict(profile.priorities)
    edits = []
    # Recover a one-edit typo only in an explicit preference clause; never
    # interpret a product noun (e.g. battery) as a priority from spelling alone.
    query = req.query.replace("\u200c", " ").replace("ي", "ی").replace("ك", "ک")
    split = PREFERENCE_CLAUSE.split(query, maxsplit=1)
    if len(split) != 2:
        return priorities, edits, False
    if re.search(r"مهم\s+نیست|اهمیتی\s+ندارد|اهمیت\s+نداره", query):
        return priorities, edits, "کدام موضوع‌ها برایتان مهم هستند؟ اولویت‌های منفی یا نامشخص را روشن کنید."
    aliases = {t: theme for theme, alias in FACETS.items()
               for t in retrieval.canonical_tokens(alias) if len(t) >= 4}
    for token in retrieval.canonical_tokens(split[-1]):
        if (token in aliases or lexicon.is_type(token) or token in lexicon.brands or token in VAGUE or not PERSIAN_WORD.fullmatch(token)
                or len(token) < 3):
            continue
        matches = {theme for alias, theme in aliases.items() if one_edit(token, alias)}
        if len(matches) == 1:
            theme = next(iter(matches))
            if theme not in priorities:
                if len(priorities) >= MAX_PRIORITIES:
                    return priorities, edits, "حداکثر سه اولویت بررسی می‌شود؛ اولویت‌های مهم‌تر را مشخص کنید."
                priorities[theme] = 3
                edits.append(f"اولویت «{token}» ← «{theme}»")
    return priorities, edits, False


def understand_query(payload: UnderstandingInput, gateway):
    req, profile = payload.request, payload.profile
    original = profile.search_text
    def result(status, confidence, *, search=None, priorities=None, edits=(), question=None, suggestions=(), eligible=False):
        return UnderstandingResult(original_search=original, interpreted_search=original if search is None else search,
            status=status, confidence=confidence, priorities=profile.priorities if priorities is None else priorities,
            edits=list(edits)[:8], question=question, suggestions=list(suggestions)[:3], llm_eligible=eligible)

    # Never use a language model to "fix" conflicting/unknown hard conditions.
    if profile.clarification:
        return result("clarify", .10, question=profile.clarification[0])
    raw_terms = retrieval.canonical_tokens(original)
    input_terms = retrieval.canonical_tokens(req.query)
    terms = retrieval.query_terms(original)
    has_digits = any(any(c.isdecimal() for c in t) for t in input_terms + raw_terms)
    suspicious_money = any(len(t) >= 4 and t not in MONEY_MARKERS
                           and any(one_edit(t,m) for m in MONEY_MARKERS)
                           for t in input_terms + raw_terms if PERSIAN_WORD.fullmatch(t))
    # Exact money markers remaining in the retrieval phrase have not been
    # parsed. Misspelled markers in the original cannot be hidden by IDs.
    if has_digits and (suspicious_money or any(t in MONEY_MARKERS for t in raw_terms)):
        return result("clarify", .12, question=BUDGET_QUESTION)
    if (any(t in HARD_MARKERS for t in raw_terms)
            or (req.search_text and any(t in {"برند","دسته","بودجه"} for t in raw_terms))
            or re.search(r"(?<!\w)(?:نه|نمی\s*خوام|نمی\s*خواهم|نمیخوام|نمیخواهم)(?!\w)",
                         req.query.replace("\u200c"," ")+" "+original)):
        return result("clarify", .12, question=HARD_QUESTION)
    suspect = [t for t in input_terms + raw_terms if t not in HARD_MARKERS and len(t)>=3
               and any(one_edit(t,m) for m in HARD_MARKERS) and PERSIAN_WORD.fullmatch(t)]
    if profile.constraints.product_ids and not suspect:
        # ID-based selection skips lexical interpretation, not hard gates.
        return result("clear", .98)

    meaningful = [t for t in terms if t not in VAGUE and t not in ASPECT_PREFIX]
    if not meaningful and not profile.constraints.product_ids:
        return result("clarify", .10, question=TYPE_QUESTION)
    lexicon = gateway_lexicon(gateway)
    if any(t not in lexicon.words for t in suspect):
        return result("clarify", .18, question=HARD_QUESTION)
    if profile.constraints.product_ids:
        return result("clear", .98)
    priorities, aspect_edits, aspect_conflict = _recover_aspects(req, profile, lexicon)
    if aspect_conflict:
        return result("clarify", .20, priorities=priorities, edits=aspect_edits,
                      question=aspect_conflict)

    # Examine only the beginning of the meaningful product phrase until the
    # first strong product anchor; ordinary model names and codes stay intact.
    known = next((i for i,t in enumerate(terms) if lexicon.is_type(t)), None)
    corrected = None
    for i,t in enumerate(terms[:6]):
        if known is not None and i >= known:
            break
        if t in VAGUE or t in ASPECT_PREFIX or t in NOT_TYPE:
            continue
        options = _suggest_type(t, lexicon)
        if not options:
            continue
        # Use independent title co-occurrence, not catalogue popularity
        # alone, to resolve near-spelling ambiguity such as کلوه پشتی.
        context = [v for j,v in enumerate(terms) if j != i and v not in VAGUE
                   and v not in ASPECT_PREFIX and v in lexicon.words and len(v)>1]
        def support(option):
            k, n = option
            counts = lexicon.contexts.get(k, {})
            hits = sum(counts.get(v, 0)>0 for v in context)
            strength = sum(counts.get(v,0)/max(n,1) for v in context)
            return (hits,strength)
        options.sort(key=lambda x:(*support(x),x[1],x[0]),reverse=True)
        if len(options)==1:
            corrected = (i, t, options[0][0])
            break
        best, second = support(options[0]), support(options[1])
        if context and (best[0] > second[0] or
                        (best[0] > 0 and best[1] >= max(.04, 3*second[1]))):
            corrected = (i, t, options[0][0])
            break
        alternatives = [_specific_search(terms, i, k, profile, replace=True) for k,n in options[:3]]
        alternatives = list(dict.fromkeys(a for a in alternatives if a and len(a)<=200))
        if len(alternatives) > 1:
            return result("ambiguous", .40 if context else .22, priorities=priorities, edits=aspect_edits,
                          question=AMBIGUOUS_QUESTION, suggestions=alternatives, eligible=bool(context))

    if corrected is not None:
        i, old, new = corrected
        search = _specific_search(terms, i, new, profile, replace=True)
        if not search or len(search) > 200:
            return result("clarify", .20, question=TYPE_QUESTION)
        return result("corrected", .89, search=search, priorities=priorities,
                      edits=[*aspect_edits, f"اصلاح املایی «{old}» ← «{new}»"])
    if known is not None:
        # Avoid removing real descriptors when a normal product anchor is
        # already first. A leading stated preference can be moved after
        # parsing, so it cannot be mistaken for the product class.
        search = _specific_search(terms, known, terms[known], profile)
        if search and search != original and len(search)<=200:
            return result("corrected", .88, search=search, priorities=priorities,
                          edits=[*aspect_edits, "نام کالا به ابتدای عبارت جست‌وجو منتقل شد."])
        return result("corrected" if aspect_edits else "clear", .94 if aspect_edits else profile.confidence,
                      priorities=priorities, edits=aspect_edits)

    # There is no credible product anchor. A brand alone, random symbols, or
    # general wishes must not yield unrelated recommendations.
    return result("clarify", .18, priorities=priorities, edits=aspect_edits, question=TYPE_QUESTION)
