"""Regression of Persian negation in local ABSA, without an API."""
from __future__ import annotations
import pytest

from src.absa.extractor import extract_mentions
from src.absa.sentiment import generic_cues
from src.absa.taxonomy import norm, category_for
from src.absa.aggregator import aggregate
from src.absa.service import analyze_batch
from src.config import Config
from src.task2_review_store import SQLiteReviewStore,FIELDS
from src.task2_evidence_selector import useful
from src.catalog import open_catalog

@pytest.mark.parametrize("text,aspect,expected,category",[
    ("در کل خوبه و کیفیت بدی نداره و خوبه","quality","positive","beauty"),
    ("کیفیت بدی نداره","quality","positive","generic"),
    ("کیفیت بدی اصلاً نداره","quality","positive","generic"),
    ("کیفیت خيلي بدي ندارد","quality","positive","generic"),
    ("کیفیت بد‌ی نداره","quality","positive","generic"),
    ("کیفیتش بد نیس","quality","positive","generic"),
    ("کیفیتش بد هم نیست","quality","positive","generic"),
    ("کیفیت ضعیفی نداشت","quality","positive","generic"),
    ("کیفیت هیچ ایراد خاصی نداره","quality","positive","generic"),
    ("کیفیتش مشکل چندانی نداره","quality","positive","generic"),
    ("کیفیتش بی‌کیفیت نیست","quality","positive","generic"),
    ("کیفیت خوبی نداره","quality","negative","generic"),
    ("کیفیتش اصلاً خوب نیست","quality","negative","generic"),
    ("کیفیتش خوب نیس","quality","negative","generic"),
    ("کیفیتش خوب هم نبود","quality","negative","generic"),
    ("کیفیت مناسبی ندارد","quality","negative","generic"),
    ("کیفیت بدی داره","quality","negative","generic"),
    ("کیفیتش واقعا بده","quality","negative","generic"),
    ("کیفیت نه خوبه نه بده","quality","unknown","generic"),
    ("کیفیت نه بده و نه خوبه","quality","unknown","generic"),
    ("کیفیت معمولی است","quality","unknown","generic"),
    ("فکر نکنم کیفیتش بد باشه","quality","unknown","generic"),
    ("قیمت گرونی نداره","price","positive","generic"),
    ("قیمت مناسبی نداره","price","negative","generic"),
    ("جنس بدی نداره","material","positive","generic"),
    ("دوخت بدی نداره","stitching","positive","shoes"),
    ("دوخت خوبی نداره","stitching","negative","shoes"),
    ("دوخت نداره","stitching","negative","shoes"),
    ("قرمزی نداره","irritation","positive","beauty"),
    ("سوزشی نداره","irritation","positive","beauty"),
    ("فیک نیست","authenticity","positive","beauty"),
    ("باتری خوب شارژ نگه نمیداره","battery","negative","electronics"),
])
def test_persian_negation_context(text,aspect,expected,category):
    # Do not promote a comment by its recommendation status.
    row={"comment_id":1,"product_id":1,"body_raw":text,"recommendation_status":"not_recommended"}
    mentions=list(extract_mentions(row,category))
    assert {m.polarity for m in mentions if m.aspect_id==aspect}=={expected}
    assert all(m.quote in text for m in mentions)

@pytest.mark.parametrize("field",FIELDS)
def test_negated_fault_outranks_structured_field_hint(field):
    row={"comment_id":1,"product_id":1,field:"کیفیت بدی نداره"}
    assert {m.polarity for m in extract_mentions(row,"generic") if m.aspect_id=="quality"}=={"positive"}

def test_two_distinct_aspects_remain_independent():
    row={"comment_id":1,"product_id":1,"body_raw":"کیفیت بدی نداره ولی قیمت خوبی نداره"}
    assert {(m.aspect_id,m.polarity) for m in extract_mentions(row,"generic")}=={
        ("quality","positive"),("price","negative")}

def test_genuinely_contradictory_explicit_mentions_remain_mixed():
    row={"comment_id":1,"product_id":1,"body_raw":"کیفیت بدی نداره ولی کیفیت خوبی هم نداره"}
    assert {(m.aspect_id,m.polarity) for m in extract_mentions(row,"generic")}=={
        ("quality","positive"),("quality","negative")}

def test_complete_negated_fault_supersedes_nested_negative_word():
    t=norm("در کل خوبه و کیفیت بدی نداره و خوبه")
    cues=generic_cues(t)
    assert not any(c.polarity=="negative" for c in cues)
    assert any(t[c.start:c.end]=="بدی نداره" and c.polarity=="positive" and c.strength==4 for c in cues)

def test_user_reported_real_comment_not_in_negative_count_or_evidence():
    pid,cid=763293,6885596
    batch=SQLiteReviewStore(Config.CATALOG_PATH).get(pid)
    product=open_catalog().get_products([pid])[pid]
    category=category_for(product)
    rows={row["comment_id"]:row for row in batch.reviews}
    source=rows[cid]
    assert source["body_raw"]=="در کل خوبه و کیفیت بدی نداره و خوبه"
    mentions=list(extract_mentions(source,category))
    assert {m.polarity for m in mentions if m.aspect_id=="quality" and m.field=="body_raw"}=={"positive"}
    # Check all comments, not just the first retrieved witnesses.
    denominator=sum(any(useful(r.get(f)) for f in FIELDS) for r in rows.values())
    index=aggregate(rows,(m for row in rows.values() for m in extract_mentions(row,category)),
                    pid,denominator,category)
    quality=index["quality"]
    assert cid in quality["positive_ids"]
    assert cid not in quality["negative_ids"]
    result=analyze_batch(batch,"نکات منفی و ایرادات کیفیت این محصول چیست؟",product=product,use_cache=False)
    for row in result["absa"]["aspects"]:
        if row["aspect_id"]=="quality":
            assert all(e["comment_id"]!=cid for e in row["evidence"]["negative"])
