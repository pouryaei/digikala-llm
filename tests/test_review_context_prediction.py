"""Regression cases for single-review interpretation, separate from raw scores."""
from __future__ import annotations

import types
from unittest.mock import patch

import pytest

import ml_service
from src.config import ROOT
from src.review_context import interpret_review
from ui_services import predict_recommendation

PENCIL = "مداد خوبی بود ولی رنگش خیلی تنوع نداره"
WITH_PRICE = PENCIL + " به هر حال ولی به قیمتش می ارزه"


def facets(data):
    return {row["aspect_id"]: row["sentiment"] for row in data["aspects"]}


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    for k, v in {
        "QBC13_API_KEY": "", "OPENAI_API_KEY": "", "QBC13_BACKEND_URL": "",
        "QBC13_PREDICT_FUNCTION": "", "FOROUHAR_LANGFUSE_ENABLED": "0",
        "QBC13_REVIEW_SOURCE": str(ROOT / "storage/catalog.sqlite3"),
        "QBC13_REVIEW_GENERATION_MODE": "extractive",
        "QBC13_LLM_CACHE_PATH": str(tmp_path / "model.sqlite"),
    }.items():
        monkeypatch.setenv(k, v)
    with patch("requests.request", side_effect=AssertionError("network not allowed")):
        yield


@pytest.mark.parametrize("text,overall,expected", [
    (PENCIL, "positive", {"color_diversity": "negative"}),
    (WITH_PRICE, "positive", {"color_diversity": "negative", "price": "positive"}),
    ("این مداد خوبیه، اما تنوع رنگی کم داره. با این حال به قیمتش می‌ارزه.", "positive",
     {"color_diversity": "negative", "price": "positive"}),
    ("در کل از خریدم راضی‌ام ولی رنگاش متنوع نیست", "positive", {"color_diversity": "negative"}),
    ("مداد خوبی نبود اما رنگش خوبه و قیمت مناسبه", "negative", {"color": "positive", "price": "positive"}),
    ("مداد بدی نبود ولی به قیمت نمی‌ارزه", "positive", {"price": "negative"}),
    ("مداد خوبیه ولی ارزش خرید نداره", "positive", {"price": "negative"}),
    ("محصول معمولیه", "neutral", {}),
    ("نه خوب و نه بد", "neutral", {}),
    ("قیمت مناسبه ولی از خریدش راضی نیستم", "negative", {"price": "positive"}),
    ("تنوع رنگی خوبی نداره", "not_stated", {"color_diversity": "negative"}),
    ("تنوع رنگی خوبی داره", "not_stated", {"color_diversity": "positive"}),
    ("تنوع رنگ خوب نیست", "not_stated", {"color_diversity": "negative"}),
    ("رنگش خیلی خوبه و تنوع رنگش کمه", "not_stated", {"color": "positive", "color_diversity": "negative"}),
    ("رنگش خوبه", "not_stated", {"color": "positive"}),
    ("قیمتش رو نمی‌دونم ولی در کل مداد خوبیه", "positive", {}),
    ("مداد خوبیه ولی قیمت خیلی گرونه، به هر حال به قیمتش می ارزه", "positive", {"price": "mixed"}),
    ("قبلا مداد قبلی رو داشتم و خیلی خوب بود ولی این قیمتش گرونه", "not_stated", {"price": "negative"}),
    ("تنوع رنگ مداد قبلی خوب نبود", "not_stated", {}),
    ("از برندهای گرون هم بهتر بود", "positive", {}),
    ("مطمئن نیستم به قیمتش می ارزه", "not_stated", {}),
    ("شاید به قیمتش بیارزه", "not_stated", {}),
    ("اگر به قیمتش می ارزه، بخرم؟", "not_stated", {}),
    ("مداد خوبی بود؟", "not_stated", {}),
])
def test_review_signs_and_exact_source_evidence(text, overall, expected):
    out = interpret_review(text)
    assert out["overall_sentiment"] == overall
    assert facets(out) == expected
    assert out["recommendation_intent"] == "not_expressed"
    for ev in out["overall_evidence"] + [e for row in out["aspects"] for e in row["evidence"]]:
        assert ev["quote"] in text and ev["field"] == "body_raw"


@pytest.mark.parametrize("text,expected", [
    ("مداد خوبیه ولی رنگش تنوع نداره، خریدش رو پیشنهاد می‌کنم.", "positive"),
    ("مداد خوبیه ولی به قیمتش نمی ارزه و خریدش رو پیشنهاد نمی کنم", "negative"),
    ("مداد خوبیه ولی هیچ وقت نخرید.", "negative"),
    ("مداد خوبیه. پیشنهاد می‌کنم رنگ‌هاش رو زیاد کنن.", "not_expressed"),
    ("اگر به قیمتش می‌ارزه پیشنهاد می‌کنم", "not_expressed"),
    ("مداد خوبیه. پیشنهاد می‌کنم ولی برای کسایی که حساسن پیشنهاد نمی‌کنم.", "mixed"),
])
def test_explicit_recommendation_is_separate_from_product_praise(text, expected):
    result = interpret_review(text)
    assert result["recommendation_intent"] == expected
    assert all(r["quote"] in text for r in result["recommendation_evidence"])


def test_separate_title_body_and_qualified_positive_summary():
    title = "مداد خوبیه"
    body = "تنوع رنگش محدوده، با این حال به قیمتش می ارزه"
    out = interpret_review(body, title)
    assert out["profile"] == "positive_with_caveat"
    assert out["overall_evidence"][0] == {"field": "title_raw", "quote": title, "polarity": "positive"}
    assert facets(out) == {"color_diversity": "negative", "price": "positive"}
    assert "تنوع رنگ را محدود" in out["summary"] and "به نسبت قیمتش" in out["summary"]
    assert out["recommendation_intent"] == "not_expressed"


@pytest.mark.parametrize("text,probability", [(PENCIL, .5271), (WITH_PRICE, .5481)])
def test_exact_reported_scores_remain_unchanged(text, probability):
    with patch.object(ml_service, "MODEL_PATH", ml_service.ADAPTED_MODEL_PATH), patch.object(ml_service, "_model", None):
        raw = ml_service.predict_recommendation(text)
        result = predict_recommendation(text)["data"]
    assert result["recommendation_status"] == raw["label"] == "no_idea"
    assert result["confidence"] == raw["confidence"] == probability
    assert result["probabilities"] == raw["probabilities"]
    assert result["model_version"] == raw["model_version"]
    assert result["review_context"]["profile"] == "positive_with_caveat"
    assert ("price" in facets(result["review_context"])) == (text == WITH_PRICE)


def test_external_function_contract_and_context_fallback(monkeypatch):
    module = types.ModuleType("context_test_predict")
    module.run = lambda text: {"label": "recommended", "confidence": .75, "valid": True}
    monkeypatch.setitem(__import__("sys").modules, module.__name__, module)
    monkeypatch.setenv("QBC13_PREDICT_FUNCTION", "context_test_predict:run")
    valid = predict_recommendation(WITH_PRICE)["data"]
    assert valid["recommendation_status"] == "recommended" and valid["confidence"] == .75
    assert facets(valid["review_context"])["price"] == "positive"
    with patch("src.review_context.interpret_review", side_effect=RuntimeError("test")):
        fallback = predict_recommendation(WITH_PRICE)["data"]
    assert fallback["recommendation_status"] == "recommended" and "review_context" not in fallback


@pytest.mark.parametrize("text", ["۱۲۳۴۵", "😍😍", "", "خوب خوب خوب خوب خوب"])
def test_invalid_input_never_gets_context_analysis(text):
    with patch("src.review_context.interpret_review", side_effect=AssertionError("invalid input")) as fn:
        result = predict_recommendation(text)["data"]
    assert not fn.called
    assert result["valid"] is False
    assert result["recommendation_status"] is None
    assert "review_context" not in result


def test_actual_streamlit_shows_context_before_raw_model_and_keeps_tabs():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    with patch.object(ml_service, "MODEL_PATH", ml_service.ADAPTED_MODEL_PATH), patch.object(ml_service, "_model", None):
        app.session_state["main_tabs"] = "داشبورد و پیش‌بینی رضایت"
        app.run()
        assert not app.exception
        app.text_area(key="prediction_text").set_value(WITH_PRICE)
        app.button(key="FormSubmitter:prediction-پیش‌بینی").click().run()
    assert not app.exception and not app.error
    result = app.session_state["prediction_result"]["data"]
    assert result["recommendation_status"] == "no_idea" and result["confidence"] == .5481
    assert result["review_context"]["profile"] == "positive_with_caveat"
    assert facets(result["review_context"]) == {"color_diversity": "negative", "price": "positive"}
    assert "no_idea" in [x.value for x in app.code]
    assert any("محصول را به نسبت قیمتش ارزشمند می‌داند" in x.proto.body for x in app.get("html"))
    assert any("شواهد برداشت زمینه‌محور" == x.label for x in app.expander)
    assert any(m.label == "Macro F1" and m.value == "0.6923" for m in app.metric)
