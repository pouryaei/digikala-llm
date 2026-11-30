"""Evidence-grounded interpretation of locally aggregated Persian ABSA facts.

A review with both signs is one review, not two independent opinions.  A
dominance claim is descriptive of the *identified, polarized* reviews for
an aspect, never of all customers or all reviews for the product.
No additional model calls or model-generated frequencies are needed.
"""
from __future__ import annotations

from dataclasses import dataclass

from .taxonomy import BY_ID


# Descriptive presentation thresholds, not statistical confidence tests.
# A small or divided sample must not get a sweeping recommendation.
_MIN_DIRECTIONAL = 5
_MIN_STRONG = 10
_DOMINANT_SHARE = 0.65
_STRONG_SHARE = 0.80


@dataclass(frozen=True)
class FacetBalance:
    positive_only: int
    negative_only: int
    mixed: int
    unknown: int

    @property
    def positive_count(self):
        return self.positive_only + self.mixed

    @property
    def negative_count(self):
        return self.negative_only + self.mixed

    @property
    def polarized_count(self):
        # Denominator is unique review IDs with at least one sign.
        return self.positive_only + self.negative_only + self.mixed

    @property
    def mentioned_count(self):
        return self.polarized_count + self.unknown

    @property
    def direction(self):
        n = self.polarized_count
        if n == 0:
            return "unknown"
        if n < _MIN_DIRECTIONAL:
            return "limited"
        if self.mixed * 2 >= n:
            return "mixed"
        # Use exclusive directions for dominance. A mixed review cannot
        # count as an independent vote for either side.
        for sign, main, other in (
            ("positive", self.positive_only, self.negative_only),
            ("negative", self.negative_only, self.positive_only),
        ):
            if main - other >= 2 and main / n >= _DOMINANT_SHARE:
                if n >= _MIN_STRONG and main / n >= _STRONG_SHARE:
                    return "strong_" + sign
                return sign
        return "divided"


def sentiment_balance(row):
    """Reusable descriptive synthesis from the aggregator's unique counts."""
    return FacetBalance(
        positive_only=row["positive_only"],
        negative_only=row["negative_only"],
        mixed=row["mixed_count"],
        unknown=row["unknown_count"],
    )


def _list(rows, sign):
    return "، ".join(f"{r['label']} ({r[sign+'_count']:,} نظر)" for r in rows)


def candidates(positive_rows,negative_rows):
    records=[]
    for sign,rows in (("positive",positive_rows),("negative",negative_rows)):
        for r in rows[:5]:
            records.append({"id":f"{r['aspect_id']}:{sign}","aspect_id":r["aspect_id"],"label":r["label"],
                            "focus":sign,"count":r[sign+"_count"],"denominator":r["denominator"],
                            "opposite_count":r["negative_count" if sign=="positive" else "positive_count"],
                            "mixed_count":r["mixed_count"],
                            "evidence_ids":[e["comment_id"] for e in r["evidence"][sign]]})
    return records


def _describe_balance(row, *, detailed=True):
    """Describe the contrast and its scope, not merely two ranked counts."""
    b = sentiment_balance(row)
    p, n, k = b.positive_count, b.negative_count, b.polarized_count
    label = row["label"]
    direction = b.direction
    if not k:
        return (f"{label}: {b.unknown:,} نظر مرتبط شناسایی شد، "
                "اما جهت احساس آن‌ها مشخص نیست.")

    positive = direction.endswith("positive")
    negative = direction.endswith("negative")
    if positive or negative:
        sense = "رضایت" if positive else "نارضایتی"
        main_count, other_count = (p, n) if positive else (n, p)
        main_word, other_word = ("مثبت", "منفی") if positive else ("منفی", "مثبت")
        counts = f"{main_count:,} نظر {main_word} در برابر {other_count:,} نظر {other_word}"
        if b.mixed:
            counts = f"{main_count:,} نظر با نشانهٔ {main_word} و {other_count:,} نظر با نشانهٔ {other_word}"
        if not other_count:
            conclusion = (f"همهٔ {k:,} نظر با احساس مشخص {main_word}‌اند؛ "
                          f"نشانهٔ {other_word} شناسایی نشده")
        elif k < _MIN_STRONG:
            conclusion = f"گرایش {'مثبت' if positive else 'منفی'} دیده می‌شود، اما شواهد محدود است"
        else:
            force = "به‌وضوح غالب" if direction.startswith("strong_") else "غالب"
            conclusion = f"{sense} {force} است"
        details = []
        # Show a share only if the two signs are disjoint. Never divide by
        # p+n when mixed reviews are present and never include unknowns.
        if detailed and not b.mixed and other_count and k >= _MIN_STRONG:
            main = b.positive_only if positive else b.negative_only
            details.append(f"حدود {100*main/k:.0f}٪ از {k:,} نظر با احساس مشخص {main_word} است")
        elif detailed and other_count and k >= _MIN_STRONG:
            details.append(f"{k:,} نظر با احساس مشخص")
    else:
        counts = f"{p:,} نظر مثبت و {n:,} نظر منفی"
        if b.mixed:
            counts = f"{p:,} نظر با نشانهٔ مثبت و {n:,} نظر با نشانهٔ منفی"
        if direction == "mixed":
            conclusion = "تجربه‌های دوگانه پررنگ‌اند"
        elif direction == "limited":
            conclusion = "شواهد جهت‌دار برای قضاوت کلی محدود است"
        else:
            conclusion = "جهت غالب روشنی دیده نمی‌شود"
        details = []
        if detailed:
            details.append(f"{k:,} نظر با احساس مشخص")

    # A mixed count is always explained, even when the blue summary card
    # uses the shorter form. Unknowns appear in the leading/detailed
    # assessment or when they outnumber all sign-bearing reviews.
    if b.mixed:
        details.append(f"{b.mixed:,} نظر دوگانه در هر دو شمارش")
    if b.unknown and (detailed or b.unknown >= k):
        details.append(f"{b.unknown:,} نظر نامشخص")
    extras = " (" + "؛ ".join(details) + ")" if details else ""
    return f"{label}: {counts}؛ {conclusion}{extras}."


def _one_sided(rows, sign):
    """Compress uncontested features while keeping sparse evidence qualified."""
    if not rows:
        return []
    word = "مثبت" if sign == "positive" else "منفی"
    opposite = "منفی" if sign == "positive" else "مثبت"
    multiple = [r for r in rows if sentiment_balance(r).polarized_count >= _MIN_DIRECTIONAL]
    limited = [r for r in rows if sentiment_balance(r).polarized_count < _MIN_DIRECTIONAL]
    lines = []
    if multiple:
        scope = "این ویژگی" if len(multiple) == 1 else "این ویژگی‌ها"
        lines.append(
            f"بازخوردهای {word}: {_list(multiple, sign)}؛ "
            f"در {scope} نشانهٔ {opposite} شناسایی نشده است."
        )
    if limited:
        lines.append(
            f"شواهد {word} محدود: {_list(limited, sign)}؛ "
            "برای قضاوت کلی کافی نیست."
        )
    return lines


def _broad_synthesis(shown):
    """One assessment per overlapping facet, with short grouped single-sign entries."""
    lines = []
    pending = []
    pending_sign = None

    def flush():
        nonlocal pending, pending_sign
        if pending:
            lines.extend(_one_sided(pending, pending_sign))
        pending = []
        pending_sign = None

    led = False
    for r in shown:
        b = sentiment_balance(r)
        if b.positive_count and b.negative_count:
            flush()
            lines.append(_describe_balance(r, detailed=not led))
            led = True
        elif b.positive_count or b.negative_count:
            sign = "positive" if b.positive_count else "negative"
            if pending_sign is not None and sign != pending_sign:
                flush()
            pending_sign = sign
            pending.append(r)
    flush()
    return lines



def _opposite_context(rows, sign):
    """Minority reports must not be presented as a dominant defect/strength."""
    opposite = "negative" if sign == "positive" else "positive"
    opposite_word = "منفی" if opposite == "negative" else "مثبت"
    sense = "نارضایتی" if opposite == "negative" else "رضایت"
    relevant = [
        r for r in rows
        if sentiment_balance(r).direction.endswith(opposite)
        and sentiment_balance(r).polarized_count >= _MIN_STRONG
    ]
    relevant.sort(key=lambda r: (-r[opposite + "_count"], r["aspect_id"]))
    if not relevant:
        return None
    labels = "، ".join(f"{r['label']} ({r[opposite + '_count']:,} {opposite_word})"
                       for r in relevant[:2])
    return f"با وجود این گزارش‌ها، {sense} در {labels} غالب است."


def render(analysis, selected=None):
    rows = analysis["aspects"]
    by_id = {r["aspect_id"]: r for r in rows}
    positives = [by_id[r["aspect_id"]] for r in analysis["positive_aspects"]]
    negatives = [by_id[r["aspect_id"]] for r in analysis["negative_aspects"]]
    if selected is not None:
        lookup = {c["id"]: c for c in candidates(positives, negatives)}
        chosen = [lookup[x] for x in selected]
        positives = [by_id[x["aspect_id"]] for x in chosen if x["focus"] == "positive"]
        negatives = [by_id[x["aspect_id"]] for x in chosen if x["focus"] == "negative"]

    limit = 4 if not (positives and negatives) else 3
    n = analysis["text_review_count"]
    intro = f"در {n:,} نظر متنیِ موجود، "
    if not analysis["complete_for_product"]:
        intro = f"در نمونهٔ در دسترس ({n:,} نظر متنی، نه همهٔ نظرات محصول)، "

    sign = analysis["polarity_filter"]
    # Preserve the ranked feature selection, but merge repeated aspects so
    # their positive and negative evidence is interpreted together.
    shown_by_id = {}
    for r in positives[:limit] + negatives[:limit]:
        shown_by_id.setdefault(r["aspect_id"], r)
    shown = list(shown_by_id.values())
    lines = []

    # For single-feature questions, give a direct, scoped answer. Do not
    # project restricted-sign requests onto the opposite sign if the
    # requested sign has no evidence.
    if analysis["intent"] == "aspect" and len(rows) == 1 and (shown or sign is None):
        lines = [_describe_balance(rows[0])]
    elif not sign:
        lines = _broad_synthesis(shown)
    else:
        # Keep a question explicitly about positives or negatives focused on
        # that sign. Add contextual interpretation of its leading facet
        # when both signs exist, instead of introducing unrelated features.
        ranked = positives if sign == "positive" else negatives
        if ranked:
            label = (
                ("نکته‌های مثبت مرتبط با سؤال" if selected is not None else "بیشترین رضایت شناسایی‌شده")
                if sign == "positive" else
                ("ایرادهای مرتبط با سؤال" if selected is not None else "بیشترین نارضایتی شناسایی‌شده")
            )
            if ranked[0][sign + "_count"] < _MIN_DIRECTIONAL:
                label = "شواهد مثبت محدود" if sign == "positive" else "ایرادهای گزارش‌شدهٔ محدود"
            lead = sentiment_balance(ranked[0])
            if not analysis.get("numeric") and lead.positive_count and lead.negative_count:
                rest = ranked[1:limit]
                minority_note = _opposite_context(rest, sign)
                lines.append(_describe_balance(ranked[0], detailed=not bool(minority_note)))
                if rest:
                    label = "سایر بازخوردهای مثبت" if sign == "positive" else "سایر گزارش‌های منفی"
                    lines.append(label + ": " + _list(rest, sign) + ".")
            else:
                lines.append(label + ": " + _list(ranked[:limit], sign) + ".")
                minority_note = None if analysis.get("numeric") else _opposite_context(ranked[:limit], sign)
            if minority_note:
                lines.append(minority_note)

    if not lines:
        if sign:
            lines.append(
                "برای ویژگی‌های خواسته‌شده، اشارهٔ "
                + ("مثبت" if sign == "positive" else "منفی")
                + " با احساس روشن پیدا نشد؛ نبودِ شاهد به معنی نبودِ آن تجربه نیست."
            )
        elif rows:
            labels = "، ".join(r["label"] for r in rows[:3])
            lines.append(f"به {labels} اشاره شده، ولی جهت احساس از این اشاره‌ها با اطمینان قابل تعیین نیست.")

    if lines:
        if shown:
            lines[0] = intro + "جمع‌بندی ویژگی‌ها بر پایهٔ نظرهای با احساس مشخص:\n" + lines[0]
        else:
            lines[0] = intro + lines[0]

    if "quality" in {a["aspect_id"] for a in analysis["requested_aspects"]} and negatives and selected is None:
        detailed = [r for r in negatives if r["group"] == "quality" and r["aspect_id"] not in
                    {"quality", "material", "cleaning", "color_stability"} and r["aspect_id"] not in shown_by_id]
        if detailed:
            lines.append("در جزئیات ساخت، " + _list(detailed[:2], "negative") + " نیز از مواردی هستند که باید بررسی شوند.")
    if analysis["uncovered_aspects"]:
        labels = "، ".join(BY_ID[x].label for x in analysis["uncovered_aspects"])
        lines.append(f"برای {labels} شاهد مرتبط کافی پیدا نشد.")
    return "\n".join(lines) if lines else None
