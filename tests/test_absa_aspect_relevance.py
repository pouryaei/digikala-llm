"""Regression cases for aspect presence vs sentiment.

The two reported screenshots are kept as held-out checks, not training labels.
All examples are tested without a live LLM.
"""
import pytest
from unittest.mock import patch

from src.absa.taxonomy import norm,aspect_hits
from src.absa.extractor import extract_mentions
from src.absa.sentiment import resolve_polarities
from src.absa.contextual import try_contextual,prepare_work,_remote_candidates
from src.absa.validator import validate_contextual_plan
from src.absa.aggregator import aggregate
from src.absa.intent import parse_intent
from src.config import Config
from src.task2_review_store import MemoryReviewStore

QUERY="ویژگی‌های خوب و بد پرتکرار این محصول چیست؟"


def signs(text,cat="beauty"):
    t=norm(text)
    return {p for p,_ in resolve_polarities(t,aspect_hits(t,cat),"body_raw").get("freshness",[])}


@pytest.mark.parametrize("text",[
    "تازه من پوستم خیلی چربه",
    "تازه ازش استفاده میکنم",
    "تازه دارم ازش استفاده می کنم",
    "تازه من پوستم چربه",
    "تازه یک هفته استفاده کردم خوبه",
    "تازه خریدمش",
    "تازه خریدم و خوب بود",
    "تازه به دستم رسید",
    "تازه متوجه شدم خوبه",
    "تازه فهمیدم موسیقی یعنی چی",
    "به‌تازگی خریدم",
    "تازه که باهاش کار کردم",
    "تازه بود که خریدم",
    "تازه قیمتش هم مناسبه",
    "مدل تازه",
    "رنگ تازه",
    "تازه",
    "تاریخ خریدش یادم نیست",
    "تاریخ تحویلش مناسب بود",
    "تاریخ ارسال خوب بود",
    "صبح میزنم تا شب رو ابروهام می مونه",
    "تا شب روی پوست مانده",
])
def test_unrelated_span_does_not_create_freshness(text):
    assert signs(text)==set()


@pytest.mark.parametrize("text,expected",[
    ("محصول واقعا تازه بود",{"positive"}),
    ("شیر تازه و خوشمزه بود",{"positive"}),
    ("این محصول تازه‌ست",{"positive"}),
    ("کالا کاملا تازه بود",{"positive"}),
    ("محصول تازه تر بود",{"positive"}),
    ("تاریخ مصرفش مناسب بود",{"positive"}),
    ("تاریخ و کیفیت محصول مناسب بود",{"positive"}),
    ("تاریخ مصرفش گذشته",{"negative"}),
    ("تاریخش گذشته",{"negative"}),
    ("تاریخ انقضاش تموم شده",{"negative"}),
    ("تاریخ مصرفش نگذشته",{"positive"}),
    ("منقضی نشده",{"positive"}),
    ("محصول کهنه بود",{"negative"}),
    ("محصول مانده بود",{"negative"}),
    ("تاریخ انقضا تا سه ماه مانده",{"unknown"}),
    ("تازه ازش استفاده میکنم تاریخ مصرفش گذشته",{"negative"}),
    ("تاریخ مصرف تا سه ماه دیگه",{"unknown"}),
    ("خوشرنگه تاریخ انقضاشم بالاست خوشبختانه روان کشیده میشه",{"unknown"}),
    ("تاریخ دار",{"unknown"}),
])
def test_relevant_and_contrastive_witnesses_preserved(text,expected):
    assert signs(text)==expected


def test_clause_segmentation_does_not_turn_standalone_connective_into_praise():
    row={"product_id":111,"comment_id":1,"body_raw":"تازه، من پوستم خیلی چربه"}
    assert not [m for m in extract_mentions(row,"beauty") if m.aspect_id=="freshness"]


def test_supported_query_still_routes():
    assert "freshness" in parse_intent("تاریخ مصرف این محصول چطوره؟",category="beauty").aspects


@pytest.mark.parametrize("use_transformer",[True,False])
def test_actual_product_reports_and_prior_fixes_remain(use_transformer):
    def run():
        return try_contextual(763293,QUERY,source=Config.CATALOG_PATH,use_cache=False)
    if use_transformer:
        a,w=run();assert a["absa"]["contextual"]["transformer_available"]
    else:
        with patch("src.absa.contextual.load_model",return_value=None):a,w=run()
    assert len(w.rows)==172
    index=aggregate(w.rows,w.mentions,763293,w.denominator,w.category)
    future=[m for m in w.mentions if m.aspect_id=="freshness"]
    assert {m.comment_id for m in future}=={10887909}
    assert not any(m.polarity in ("positive","negative") for m in future)
    assert 2133055 not in index["price"]["mentioned_ids"]
    assert 13166033 in index["price"]["positive_ids"]
    assert 13166033 not in index["authenticity"]["negative_ids"]
    assert 6885596 in index["quality"]["positive_ids"]


@pytest.mark.parametrize("focus,quote",[
    ("تازه من پوستم خیلی چربه","تازه من پوستم خیلی چربه"),
    ("تازه ازش استفاده میکنم","تازه ازش استفاده میکنم"),
    ("تازه دارم ازش استفاده میکنم تاریخ مصرفش گذشته","تازه دارم ازش استفاده میکنم"),
])
def test_remote_validator_rejects_unrelated_or_partial_evidence(focus,quote):
    rows={1:{"comment_id":1,"product_id":111,"body_raw":focus}}
    units=[{"id":"C1","product_id":111,"comment_id":1,"field":"body_raw","focus":focus,"allowed_aspects":["freshness"]}]
    plan={"decisions":[{"id":"C1","aspect_id":"freshness","target":"selected","polarity":"positive","quote":quote}]}
    with pytest.raises(ValueError):
        validate_contextual_plan(plan,units,rows,111,"beauty")


def test_remote_validator_accepts_actual_date_witness():
    focus="این کالا تاریخ مصرفش نگذشته"
    rows={1:{"comment_id":1,"product_id":111,"body_raw":focus}}
    units=[{"id":"C1","product_id":111,"comment_id":1,"field":"body_raw","focus":focus,"allowed_aspects":["freshness"]}]
    plan={"decisions":[{"id":"C1","aspect_id":"freshness","target":"selected","polarity":"positive","quote":"تاریخ مصرفش نگذشته"}]}
    assert validate_contextual_plan(plan,units,rows,111,"beauty")


def test_implicit_llm_allowlist_cannot_reintroduce_wrong_freshness():
    pid=111
    product={"product_id":pid,"title_fa":"مداد ابرو","category1":"آرایشی و بهداشتی"}
    review={"product_id":pid,"comment_id":1,"body_raw":"تازه من پوستم خیلی چربه و به طور معمول از مداد استفاده می کنم"}
    batch=MemoryReviewStore([review]).get(pid)
    _,work=prepare_work(batch,QUERY,product=product,use_cache=False)
    candidates=_remote_candidates(work)
    assert candidates
    assert all("freshness" not in c["allowed_aspects"] for c in candidates)
