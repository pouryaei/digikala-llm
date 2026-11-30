"""Regression checks for evidence-based aspect balance, without paid API calls."""
from __future__ import annotations

from copy import deepcopy
from unittest.mock import patch

import pytest

from src.absa.summarizer import render, sentiment_balance
from src.absa.contextual import try_contextual
from src.config import Config
from src.absa.aggregator import aggregate

PID = 763293
QUESTION = "ویژگی‌های خوب و بد پرتکرار این محصول چیست؟"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    for k, v in {
        "QBC13_API_KEY": "", "OPENAI_API_KEY": "", "QBC13_BACKEND_URL": "",
        "FOROUHAR_LANGFUSE_ENABLED": "0", "QBC13_REVIEW_SOURCE": str(Config.CATALOG_PATH),
        "QBC13_PRO_MAX_ATTEMPTS": "2", "QBC13_LLM_CACHE_PATH": str(tmp_path / "model.sqlite"),
        "QBC13_REVIEW_GENERATION_MODE": "extractive",
    }.items():
        monkeypatch.setenv(k, v)
    with patch("requests.request", side_effect=AssertionError("network not allowed")):
        yield


def row(aid="color", label="رنگ و تنوع", *, p=42, n=2, m=0, u=15):
    """p/n are exclusive, m is a unique review with both signs."""
    return {
        "aspect_id": aid, "label": label, "group": "appearance", "denominator": 1000,
        "positive_only": p, "negative_only": n, "mixed_count": m, "unknown_count": u,
        "positive_count": p + m, "negative_count": n + m, "mentioned_count": p + n + m + u,
        "evidence": {sign: [{"comment_id": 1}] if count else []
                     for sign, count in (("positive", p + m), ("negative", n + m), ("unknown", u))},
    }


def analysis(rows, *, intent="both", sign=None, complete=True, numeric=False):
    pos = sorted((r for r in rows if r["positive_count"]), key=lambda r: -r["positive_count"])
    neg = sorted((r for r in rows if r["negative_count"]), key=lambda r: -r["negative_count"])
    return {
        "aspects": rows, "positive_aspects": pos if sign != "negative" else [],
        "negative_aspects": neg if sign != "positive" else [],
        "text_review_count": 1000, "intent": intent, "polarity_filter": sign,
        "numeric": numeric, "complete_for_product": complete,
        "requested_aspects": [], "uncovered_aspects": [],
    }


@pytest.mark.parametrize("p,n,m,u,expected", [
    (42, 2, 0, 15, "strong_positive"),
    (2, 42, 0, 15, "strong_negative"),
    (4, 12, 1, 10, "negative"),
    (12, 4, 1, 10, "positive"),
    (10, 8, 0, 2, "divided"),
    (4, 4, 0, 2, "divided"),
    (20, 1, 25, 3, "mixed"),
    (0, 0, 8, 3, "mixed"),
    (4, 1, 0, 10, "positive"),
    (1, 0, 0, 100, "limited"),
    (0, 1, 0, 100, "limited"),
    (10, 0, 0, 100, "strong_positive"),
    (0, 0, 0, 15, "unknown"),
])
def test_balance_uses_exclusive_counts(p, n, m, u, expected):
    b = sentiment_balance(row(p=p, n=n, m=m, u=u))
    assert b.direction == expected
    assert b.polarized_count == p + n + m
    assert b.mentioned_count == p + n + m + u
    assert b.positive_count == p + m and b.negative_count == n + m


def test_overlap_is_interpreted_once_and_scoped():
    a = analysis([row(), row("price", "قیمت و ارزش خرید", p=4, n=12, m=1, u=10)])
    before = deepcopy(a)
    answer = render(a)
    assert a == before  # summary never alters the facts
    assert answer.count("رنگ و تنوع") == 1
    assert "42 نظر مثبت در برابر 2 نظر منفی" in answer
    assert "رضایت به‌وضوح غالب است" in answer
    assert "95٪ از 44 نظر با احساس مشخص" in answer
    assert "15 نظر نامشخص" in answer
    assert "13 نظر با نشانهٔ منفی و 5 نظر با نشانهٔ مثبت" in answer
    assert "نارضایتی غالب است" in answer
    assert "1 نظر دوگانه در هر دو شمارش" in answer
    assert "تجربه‌ها دربارهٔ" not in answer
    assert "همهٔ خریداران" not in answer


def test_negative_dominance_symmetry():
    t = render(analysis([row(p=2, n=42, u=15)], intent="aspect"))
    assert "42 نظر منفی در برابر 2 نظر مثبت" in t
    assert "نارضایتی به‌وضوح غالب است" in t
    assert "95٪ از 44 نظر با احساس مشخص منفی" in t


def test_mixed_review_is_not_two_reviews_or_a_fake_percent():
    t = render(analysis([row("price", "قیمت", p=4, n=12, m=1, u=10)], intent="aspect"))
    assert "17 نظر با احساس مشخص" in t
    assert "13 نظر با نشانهٔ منفی" in t and "5 نظر با نشانهٔ مثبت" in t
    assert "1 نظر دوگانه در هر دو شمارش" in t
    assert "18 نظر با احساس مشخص" not in t and "٪" not in t
    assert "نارضایتی غالب است" in t


def test_genuinely_divided_opinions_have_no_forced_majority():
    t = render(analysis([row(p=10, n=8, u=4)], intent="aspect"))
    assert "جهت غالب روشنی دیده نمی‌شود" in t
    assert "به‌وضوح غالب" not in t


def test_mostly_dual_opinions_are_reported_as_dual():
    t = render(analysis([row(p=20, n=1, m=25, u=3)], intent="aspect"))
    assert "تجربه‌های دوگانه پررنگ‌اند" in t and "25 نظر دوگانه" in t
    assert "رضایت غالب است" not in t and "٪" not in t


def test_sparse_evidence_does_not_create_strong_claim():
    t = render(analysis([row(p=1, n=0, m=0, u=100)], intent="aspect"))
    assert "شواهد جهت‌دار برای قضاوت کلی محدود است" in t
    assert "100 نظر نامشخص" in t
    assert "به‌وضوح غالب" not in t and "٪" not in t


def test_unopposed_observed_sign_does_not_prove_all_buyers_satisfied():
    t = render(analysis([row(p=10, n=0, u=100)], intent="aspect"))
    assert "همهٔ 10 نظر با احساس مشخص مثبت‌اند" in t
    assert "نشانهٔ منفی شناسایی نشده" in t and "100 نظر نامشخص" in t
    assert "همهٔ خریداران" not in t


def test_unknown_and_missing_requested_sign_stay_unknown():
    t = render(analysis([row(p=0, n=0, u=7)], intent="aspect"))
    assert "جهت احساس" in t and "مشخص نیست" in t
    t = render(analysis([row(p=10, n=0, u=7)], intent="aspect", sign="negative"))
    assert "اشارهٔ منفی" in t and "پیدا نشد" in t


def test_limited_scope_and_selected_highlights_remain_valid():
    rows = [row(), row("price", "قیمت", p=4, n=12, m=1, u=10),
            row("durability", "دوام", p=9, n=1, u=5)]
    a = analysis(rows, complete=False)
    t = render(a, selected=["color:positive", "price:negative"])
    assert "نه همهٔ نظرات محصول" in t
    assert "دوام" not in t and "42 نظر مثبت" in t and "13 نظر با نشانهٔ منفی" in t


def test_negative_only_question_does_not_equate_minority_with_defect():
    a = analysis([row(), row("price", "قیمت", p=4, n=12, m=1, u=10),
                  row("durability", "دوام", p=9, n=1, u=5)], intent="negative", sign="negative")
    t = render(a)
    assert "نارضایتی غالب است" in t
    assert "رضایت در رنگ و تنوع (42 مثبت)، دوام (9 مثبت) غالب است" in t


def test_actual_user_product_counts_and_inference_are_top_k_independent():
    a, work = try_contextual(PID, QUESTION, source=Config.CATALOG_PATH, use_cache=False, top_k=8)
    b, _ = try_contextual(PID, QUESTION, source=Config.CATALOG_PATH, use_cache=False, top_k=1)
    assert a["answer_mode"] == "extractive" and len(work.rows) == 172
    assert a["answer"] == a["absa"]["summary"] == b["answer"]
    assert a["absa"]["aspects"] == b["absa"]["aspects"]
    assert a["meta"]["api_attempts"] == b["meta"]["api_attempts"] == 0
    assert len(b["evidence"]) == 1
    by_id = {r["aspect_id"]: r for r in a["absa"]["aspects"]}
    c = by_id["color"]
    assert (c["positive_count"], c["negative_count"], c["mixed_count"], c["unknown_count"], c["mentioned_count"]) == (42, 2, 0, 15, 59)
    assert "95٪ از 44 نظر با احساس مشخص" in a["answer"]
    assert "15 نظر نامشخص" in a["answer"]
    assert "رضایت به‌وضوح غالب" in a["answer"]
    assert "نارضایتی غالب است" in a["answer"]
    # Previous target, negation, and polysemy fixes are unchanged.
    idx = aggregate(work.rows, work.mentions, PID, work.denominator, work.category)
    assert 2133055 not in idx["price"]["mentioned_ids"]
    assert 6885596 in idx["quality"]["positive_ids"]
    assert idx["freshness"]["mentioned_ids"] == {10887909}
    assert not idx["freshness"]["positive_ids"]


def test_actual_streamlit_displays_interpretation_not_just_counts():
    from streamlit.testing.v1 import AppTest
    from src.config import ROOT
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.session_state["main_tabs"] = "دستیار تحلیلی کالا (RAG)"
    app.session_state["review_product_catalog"] = {PID: "مداد ابرو تایرا"}
    app.session_state["review_product_choice"] = PID
    app.run()
    assert not app.exception
    app.button(key="review_example_خلاصهٔ نقاط قوت و ضعف").click().run()
    assert not app.exception and len(app.tabs) == 6
    result = app.session_state["review_chats"][PID][-1]["entry"]["data"]
    assert result["meta"]["api_attempts"] == 0
    assert "رضایت به‌وضوح غالب است" in result["answer"]
    assert "42 نظر مثبت در برابر 2 نظر منفی" in result["answer"]
    assert "95٪ از 44 نظر با احساس مشخص" in result["answer"]
    assert any("95٪ از 44 نظر" in item.proto.body for item in app.get("html"))
