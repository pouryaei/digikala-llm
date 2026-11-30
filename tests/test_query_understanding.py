"""Noisy-query agent, real data, policy, fallback, session and UI regression."""
from pathlib import Path
import json
from unittest.mock import patch

import pytest

from bonus.observability import ROOT, TraceStore, ResultCache
from bonus.shopping.harness import ShoppingCompanion
from bonus.shopping.query_understanding import Lexicon, one_edit, understand_query
from bonus.shopping.schemas import ShoppingRequest, UnderstandingInput
from bonus.shopping.tools import parse_requirements, ToolRuntime, ToolRunner
from bonus.shopping.evaluate_query_understanding import REPORT_PATH
from bonus.shopping.evaluation import ControlledTransport
from test_shopping_companion import FixtureGateway, row


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for k,v in {"QBC13_API_KEY":"","OPENAI_API_KEY":"","FOROUHAR_LANGFUSE_ENABLED":"0",
                "QBC13_PRO_MAX_ATTEMPTS":"2","QBC13_SOURCE_PRICE_UNIT":"",
                "QBC13_REVIEW_SOURCE":str(ROOT/"storage/catalog.sqlite3"),
                "QBC13_BACKEND_URL":"","QBC13_UI_SEARCH_MODE":"bm25"}.items():
        monkeypatch.setenv(k,v)


class AmbiguousGateway(FixtureGateway):
    def __init__(self):
        super().__init__()
        self.products={1:row(1,"کلاه آلفا مدل یک",100.),
                       2:row(2,"کوله آلفا مدل دو",150.)}
    def query_lexicon(self):
        return Lexicon({"کلاه":8,"کوله":8},frozenset({"کلاه","کوله","آلفا","مدل","یک","دو"}),
                       frozenset({"آلفا"}),{"کلاه":{"آلفا":4},"کوله":{"آلفا":4}})


class QueryFactory:
    def __init__(self,mode="choose"):
        self.mode,self.calls=mode,[]
    def __call__(self,stage,model,limit):
        owner=self
        class Transport:
            def generate(self,system,user):
                owner.calls.append(stage)
                if stage!="router":
                    return ControlledTransport(stage,model,limit).generate(system,user)
                if owner.mode=="failure":
                    raise RuntimeError("fixture failure")
                data=json.loads(user)
                choose=next(x["choice"] for x in data["options"] if x["phrase"].startswith("کوله"))
                payload={"choice":choose}
                if owner.mode=="clarify":payload={"choice":0}
                if owner.mode=="out_of_range":payload={"choice":3}
                if owner.mode=="extra":payload={"choice":choose,"budget":999999}
                if owner.mode=="string":payload={"choice":str(choose)}
                if owner.mode=="bool":payload={"choice":True}
                return {"text":json.dumps(payload),"api_attempts":1,"prompt_tokens":60,"completion_tokens":5,"usage_known":True}
        return Transport()


def flow(gateway,tmp_path,factory=None,engine="langgraph"):
    return ShoppingCompanion(gateway_factory=lambda:gateway,client_factory=factory,engine=engine,export=False,
                             cache=ResultCache(),store=TraceStore(tmp_path/"q.sqlite"))


def ambiguous(allow=True):
    return {"query":"کلوه آلفا","allow_llm":allow,"limit":2,"max_price":200.,"price_unit":"recorded"}


def test_damerau_one_edit_not_numeric():
    assert one_edit("هدفنن","هدفون")
    assert one_edit("هدوفن","هدفون")
    assert one_edit("کولهه","کوله")
    assert not one_edit("هدفون","هدفون")
    assert not one_edit("1234","1235")
    assert not one_edit("تبلت","هدفون")


def test_ambiguous_without_authorization_stops_before_discovery(tmp_path):
    g=AmbiguousGateway();f=QueryFactory();w=flow(g,tmp_path,f)
    out=w.run(ambiguous(False))
    s,t=out["state"],out["trace"]
    assert s["decision"]["status"]=="clarify" and g.searches==0
    assert set(s["query_understanding"]["suggestions"])=={"کوله آلفا","کلاه آلفا"}
    assert not f.calls and t["api_attempts"]==0
    assert s["checkout"]["status"]=="blocked" and s["validation"]["passed"]


def test_bounded_LLM_choice_preserves_original_constraints(tmp_path):
    g=AmbiguousGateway();f=QueryFactory();w=flow(g,tmp_path,f)
    out=w.run(ambiguous())
    s,t=out["state"],out["trace"]
    assert s["query_understanding"]["source"]=="llm"
    assert s["query_understanding"]["interpreted_search"]=="کوله آلفا"
    assert s["constraints"]["max_price"]==200. and s["decision"]["product_id"]==2
    assert t["api_attempts"]<=2 and f.calls.count("router")==1
    assert s["validation"]["passed"]
    nodes=[e.get("node") for e in t["events"] if e.get("kind")=="agent"]
    assert nodes.index("query_understanding") < nodes.index("discovery")
    second=w.run(ambiguous())
    assert second["trace"]["cached"] and second["trace"]["api_attempts"]==0
    assert second["state"]["query_understanding"]==s["query_understanding"]
    assert "کلوه آلفا" not in json.dumps(w.store.recent(),ensure_ascii=False)


@pytest.mark.parametrize("mode",["failure","out_of_range","extra","string","bool","clarify"])
def test_remote_failure_or_ambiguity_asks_human_never_guesses(tmp_path,mode):
    g=AmbiguousGateway();f=QueryFactory(mode);w=flow(g,tmp_path,f)
    s,t= (lambda o:(o["state"],o["trace"]))(w.run(ambiguous()))
    assert s["decision"]["status"]=="clarify"
    assert g.searches==0 and f.calls==["router"] and t["api_attempts"]==1
    assert s["checkout"]["status"]=="blocked"


def test_hard_constraints_override_model_even_with_ID(tmp_path):
    g=AmbiguousGateway(); f=QueryFactory();w=flow(g,tmp_path,f)
    for req in [
      {"query":"کلوه آلفا بین ۳ میلیون و ۲ میلیون","allow_llm":True},
      {"query":"کلوه آلفا بودجهه ۲ میلییون","product_ids":[1],"allow_llm":True},
      {"query":"کلوه آلفا", "search_text":"کوله بدون بند", "allow_llm":True},
      {"query":"کلوه آلفا", "search_text":"کوله برند آلفا", "allow_llm":True},
      {"query":"کوله نمیخوام کلاه", "allow_llm":True},
    ]:
        out=w.run(req)
        assert out["state"]["decision"]["status"]=="clarify"
    assert not f.calls and g.searches==0


def test_budget_and_no_remote_when_unclear(tmp_path,monkeypatch):
    g=AmbiguousGateway(); f=QueryFactory(); w=flow(g,tmp_path,f)
    monkeypatch.setenv("QBC13_PRO_MAX_ATTEMPTS","0")
    assert w.run(ambiguous())["state"]["decision"]["status"]=="clarify"
    monkeypatch.setenv("QBC13_PRO_MAX_ATTEMPTS","2")
    assert w.run({"query":"کلوه","allow_llm":True})["state"]["decision"]["status"]=="clarify"
    assert not f.calls


def test_agent_tool_allowlist():
    g=AmbiguousGateway();r=ToolRuntime(g);events=[];runner=ToolRunner(r,events)
    req=ShoppingRequest.model_validate(ambiguous(False));data={"request":req,"profile":parse_requirements(req)}
    with pytest.raises(PermissionError):
        runner.call("Recommendation","understand_query",data)
    out=runner.call("Query Understanding","understand_query",data)
    assert out.status=="ambiguous" and out.llm_eligible


def test_critic_rejects_changed_explicit_priority(tmp_path):
    g=FixtureGateway();w=flow(g,tmp_path)
    original=ToolRuntime.understand
    def tampered(self,payload):
        r=original(self,payload)
        return r.model_copy(update={"priorities":{"صدا":1}})
    with patch.object(ToolRuntime,"understand",tampered):
        out=w.run({"query":"هدفون","priorities":{"صدا":5},"limit":2})
    assert not out["state"]["validation"]["passed"]
    assert out["state"]["decision"]["status"]=="error" and out["state"]["checkout"]["status"]=="blocked"


def test_python_langgraph_matching_results(tmp_path):
    g=AmbiguousGateway()
    a=flow(g,tmp_path,engine="python").run(ambiguous(False),record=False)
    b=flow(g,tmp_path,engine="langgraph").run(ambiguous(False),record=False)
    for k in ("query_understanding","decision","constraints"):
        assert a["state"][k]==b["state"][k]


def test_actual_catalogue_regression_report():
    r=json.loads(REPORT_PATH.read_text(encoding="utf8"))
    assert r["all_passed"] and r["passed"]==r["total"]==20
    assert r["real_gateway_attempts"]==0


def test_streamlit_clarification_followup_preserves_budget():
    from streamlit.testing.v1 import AppTest
    with patch("requests.request",side_effect=AssertionError("Offline UI test")):
        a=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60)
        a.session_state["main_tabs"]="همراه خرید هوشمند"
        a.run()
        a.text_area(key="shop_query").set_value("میخوام یه چیز خوب بخرم بودجه ۲ میلیون")
        a.button(key="FormSubmitter:shopping_request_form-اجرای همراه خرید").click().run()
        assert not a.exception and not a.error
        o=a.session_state["shopping_result"];s=o["state"]
        assert s["decision"]["status"]=="clarify" and s["constraints"]["max_price"]==2000000.
        sid=o["trace"]["trace_id"]
        a.text_input(key=f"shop_clarification_answer_{sid}").set_value("کوله پشتی").run()
        a.button(key=f"shop_clarify_continue_{sid}").click().run()
        assert not a.exception and not a.error
        s=a.session_state["shopping_result"]["state"]
        assert s["decision"]["status"]=="recommended"
        assert s["constraints"]["max_price"]==2000000. and s["query_understanding"]["interpreted_search"]=="کوله پشتی"
        a.session_state["shopping_tabs"]="عامل‌ها، سیاست و ردیابی";a.run()
        assert not a.exception and not a.error
        a.session_state["shopping_tabs"]="ارزیابی";a.run()
        assert not a.exception and not a.error
        assert any(m.label=="سناریوهای موفق درک درخواست" and m.value=="20/20" for m in a.metric)
