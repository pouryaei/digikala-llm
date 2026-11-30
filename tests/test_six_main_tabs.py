"""Regression of the flattened navigation in the real Streamlit application."""
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
MAIN = (
    "همراه خرید هوشمند",
    "جست‌وجو و کشف محصول",
    "مقایسهٔ محصولات",
    "دستیار تحلیلی کالا (RAG)",
    "داشبورد و پیش‌بینی رضایت",
    "آزمایشگاه شواهد و امتیازی",
)
SHOP, DISCOVERY, COMPARE, QA, DASHBOARD, BONUS = MAIN
ENV = {
    "QBC13_API_KEY": "",
    "OPENAI_API_KEY": "",
    "FOROUHAR_LANGFUSE_ENABLED": "0",
    "QBC13_BACKEND_URL": "",
    "QBC13_REVIEW_GENERATION_MODE": "extractive",
    "QBC13_REVIEW_SOURCE": str(ROOT/"storage/catalog.sqlite3"),
    "QBC13_SOURCE_PRICE_UNIT": "",
    "QBC13_ANALYTICS_DIR": str(ROOT/"data/analytics_100000"),
    "QBC13_UI_SEARCH_MODE": "bm25",
}


@pytest.fixture(autouse=True)
def safe_env(monkeypatch, tmp_path):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    from bonus.observability import TraceStore
    # Other tests cover local trace persistence; don't let this test depend
    # on previous UI runs in a shared installation.
    with patch("requests.request", side_effect=AssertionError("Local-only UI test")):
        yield


def app():
    return AppTest.from_file(str(ROOT/"app.py"), default_timeout=60)


def check_main(a):
    labels = [tab.label for tab in a.tabs]
    assert [name for name in labels if name in MAIN] == list(MAIN)
    assert not a.exception
    assert not a.error
    assert not any(b.key == "open_shopping" or b.label == SHOP for b in a.button)


def select(a, label):
    a.session_state["main_tabs"] = label
    a.run()
    check_main(a)
    assert a.session_state["main_tabs"] == label


def test_six_independent_primary_tabs():
    a = app().run()
    assert a.session_state["main_tabs"] == DISCOVERY
    assert [t.label for t in a.tabs] == list(MAIN)
    for name in MAIN:
        select(a, name)
        labels = [t.label for t in a.tabs]
        if name == SHOP:
            assert "درخواست، پیشنهاد و خرید" in labels
            assert a.text_area(key="shop_query")
        elif name == DISCOVERY:
            assert labels == list(MAIN)
            assert a.text_input(key="search_query")
        elif name == COMPARE:
            assert labels == list(MAIN)
            assert any(b.label == "مقایسهٔ محصولات" for b in a.button)
        elif name == QA:
            assert a.chat_input
        elif name == DASHBOARD:
            assert "Analytics & Dashboard" in labels
        elif name == BONUS:
            assert labels.count(SHOP) == 1
            assert not any(t.label == SHOP for t in next(t for t in a.tabs if t.label == BONUS).tabs)
            assert "مسیریاب و مانیتورینگ" in labels
    select(a, SHOP)
    a.button(key="open_professional").click().run()
    check_main(a)
    assert a.session_state["main_tabs"] == BONUS
    assert a.session_state["bonus_lab_tabs"] == "مسیریاب و مانیتورینگ"


def test_comparison_selection_survives_flat_navigation():
    a = app().run()
    ids = [1696173, 2896502]
    for pid in ids:
        a.text_input(key="search_query").set_value(str(pid))
        a.button(key="FormSubmitter:search-جست‌وجو").click().run()
        check_main(a)
        a.button(key="compare_add_search_0").click().run()
    assert set(a.session_state["comparison_selection"]) == set(ids)
    next(b for b in a.button if b.label.startswith("رفتن به مقایسه")).click().run()
    check_main(a)
    assert a.session_state["main_tabs"] == COMPARE
    assert set(a.session_state["comparison_selection"]) == set(ids)
    a.button(key="FormSubmitter:compare-مقایسهٔ محصولات").click().run()
    check_main(a)
    assert {int(x["product_id"]) for x in a.session_state["comparison_result"]["data"]["items"]} == set(ids)
    select(a, DISCOVERY)
    assert set(a.session_state["comparison_selection"]) == set(ids)
    select(a, COMPARE)
    assert "comparison_result" in a.session_state


def test_open_review_from_shopping_keeps_last_result():
    a = app()
    a.session_state["main_tabs"] = SHOP
    a.run()
    a.button(key="shop_example_complex").click().run()
    a.button(key="FormSubmitter:shopping_request_form-اجرای همراه خرید").click().run()
    check_main(a)
    result = a.session_state["shopping_result"]
    pid = result["state"]["decision"]["product_id"]
    assert pid and result["state"]["validation"]["passed"]
    a.button(key="shop_open_review").click().run()
    check_main(a)
    assert a.session_state["main_tabs"] == QA
    assert a.selectbox(key="review_product_choice").value == pid
    select(a, SHOP)
    assert a.session_state["shopping_result"]["state"]["decision"]["product_id"] == pid


@pytest.mark.parametrize("old_main,old_key,old_value,expected", [
    ("جست‌وجوی محصول", "catalog_tabs", COMPARE, COMPARE),
    ("جست‌وجوی محصول", "catalog_tabs", DISCOVERY, DISCOVERY),
    (BONUS, "bonus_lab_tabs", SHOP, SHOP),
])
def test_migrate_old_nested_tab_state(old_main, old_key, old_value, expected):
    a = app()
    a.session_state["main_tabs"] = old_main
    a.session_state[old_key] = old_value
    a.run()
    check_main(a)
    assert a.session_state["main_tabs"] == expected
