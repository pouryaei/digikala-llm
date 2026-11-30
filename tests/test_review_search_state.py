"""Regression of the real app.py search-state functions in Streamlit.

A tiny offline harness extracts the production function definitions, using
fixture API responses instead of loading the 100K catalogue or sending requests.
"""
import ast
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

def _definitions(path, names):
    source = path.read_text(encoding="utf8")
    tree = ast.parse(source)
    return "\n\n".join(ast.get_source_segment(source, node) for node in tree.body
                         if isinstance(node, ast.FunctionDef) and node.name in names)

HARNESS = '''
import re
from numbers import Integral
import streamlit as st
DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
MAX_ID = 2**63-1
PAGES = ("search","review","compare","manager","predict")
DISCOVERY_TAB, REVIEW_TAB, COMPARISON_TAB, DASHBOARD_TAB = "search","review","compare","dashboard"
SEARCH_EXAMPLES = ()
class APIError(Exception): pass
def api_call(method, path, payload):
    catalog = {10:"کوله لپ تاپ",11:"کیف لپ تاپ",20:"مداد لب",21:"رژ لب",42:"کفش"}
    def item(pid): return {"product_id":pid,"title_fa":catalog[pid]}
    if path.startswith("/api/products/"):
        pid=int(path.rsplit("/",1)[-1])
        data={"product":item(pid)} if pid in catalog else {"items":[]}
    else:
        query=payload["query"]
        if query=="خطا": raise APIError("fixture error")
        data={"items":[item(pid) for pid in {"لپ تاپ":[10,11],"لب":[20,21],"کفش":[42]}.get(query,[])]}
    return {"data":data,"mode":"real","elapsed":0.01}
def search_hero(): pass
def example_buttons(*args): pass
def filter_inputs(*args,**kwargs): return ()
def build_filters(*args): return {}
def comparison_selection(): return st.session_state.setdefault("comparison_selection",{})
def show_filters(*args,**kwargs): pass
def product_card(item,origin): st.button(item["title_fa"],key=f"open_{origin}",on_click=open_review,args=(item["product_id"],item["title_fa"]))
'''
HARNESS += _definitions(ROOT/"ui_services.py", {"product_id_value"})
HARNESS += "\n\n"+_definitions(ROOT/"app.py", {
    "run_request","result","records","number","require_text","switch_page",
    "set_review_products","open_review","select_review_product","discovery"
})
HARNESS += '''
\nst.session_state.setdefault("main_tabs", REVIEW_TAB)
st.session_state.setdefault("review_chats", {10:[{"role":"user","text":"نظر قبلی"}]})
st.button("نمایش از پیشنهاد",key="direct_open",on_click=open_review,args=(42,"کفش"))
st.button("صفحه جستجو",key="discovery",on_click=switch_page,args=(PAGES[0],))
st.button("صفحه نظرات",key="review",on_click=switch_page,args=(PAGES[1],))
if st.session_state["main_tabs"] == REVIEW_TAB:
    select_review_product()
else:
    discovery()
'''

def _lookup(app, query):
    app.text_input(key="review_id").set_value(query)
    app.button(key="FormSubmitter:review_product_lookup-یافتن محصول").click().run()
    assert not app.exception
    return app

def _options(app):
    return list(app.selectbox(key="review_product_choice").options)

def _state(app):
    return dict(app.session_state["review_product_catalog"])

def test_latest_lookup_replaces_and_preserves_chat_history():
    a=AppTest.from_string(HARNESS).run()
    _lookup(a,"لپ تاپ")
    assert set(_state(a))=={10,11}
    a.selectbox(key="review_product_choice").select(10).run()
    assert a.selectbox(key="review_product_choice").value==10
    _lookup(a,"لب")
    assert set(_state(a))=={20,21}
    assert all("لپ تاپ" not in x for x in _options(a))
    assert a.selectbox(key="review_product_choice").value is None
    a.run()
    assert set(_state(a))=={20,21}
    assert a.session_state["review_chats"][10][0]["text"]=="نظر قبلی"

def test_empty_invalid_and_failed_queries_clear_stale_results():
    for query in ("ناشناخته","   ","خطا"):
        a=AppTest.from_string(HARNESS).run()
        _lookup(a,"لپ تاپ")
        _lookup(a,query)
        assert _state(a)=={} and _options(a)==[]
        assert a.selectbox(key="review_product_choice").value is None
        a.run()
        assert _state(a)=={}

def test_single_match_numeric_and_direct_open():
    a=AppTest.from_string(HARNESS).run()
    _lookup(a,"لب")
    _lookup(a,"۴۲")
    assert _state(a)=={42:"کفش"}
    assert a.selectbox(key="review_product_choice").value==42
    _lookup(a,"لپ تاپ")
    a.button(key="direct_open").click().run()
    assert not a.exception and _state(a)=={42:"کفش"}
    assert a.selectbox(key="review_product_choice").value==42
    a.run()
    assert _state(a)=={42:"کفش"}

def test_discovery_does_not_restore_previous_search_on_tab_return():
    a=AppTest.from_string(HARNESS).run()
    a.button(key="discovery").click().run()
    a.text_input(key="search_query").set_value("لپ تاپ")
    a.button(key="FormSubmitter:search-جست‌وجو").click().run()
    assert not a.exception and set(_state(a))=={10,11}
    a.button(key="review").click().run()
    _lookup(a,"لب")
    a.button(key="discovery").click().run()
    assert set(_state(a))=={20,21}
    a.button(key="review").click().run()
    assert set(_state(a))=={20,21} and not a.exception
