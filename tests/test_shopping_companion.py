"""Shopping Companion regression and failure-path coverage. No live network."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from bonus.observability import ROOT, ResultCache, TraceStore
from bonus.smart_policy import RequestBudget, DEFAULT_MODELS
from bonus.shopping.checkout import CheckoutError, CheckoutSession
from bonus.shopping.evaluation import ControlledTransport, REPORT_PATH
from bonus.shopping.harness import ShoppingCompanion
from bonus.shopping.policy import PolicyEngine, routing_score
from bonus.shopping.schemas import ShoppingRequest, Profile, SearchInput, CheckInput, RetrieveInput, StatsInput, RankInput, ValidateInput
from bonus.shopping.tools import ToolRuntime, ToolRunner, parse_requirements, relevance, MAX_TOOL_CALLS
from src.task2_review_store import MemoryReviewStore


def row(pid, title, price, brand="آلفا"):
    return {"product_id": pid, "title_fa": title, "category1": "هدفون و هندزفری",
            "category2": "", "sub_category": "", "brand": brand, "price_recorded": price,
            "price_toman": None, "price_conflict": 0, "rating_100": 80.}


class FixtureGateway:
    def __init__(self):
        self.version = "v1"
        self.products = {1: row(1, "هدفون آلفا مدل یک", 100.),
                         2: row(2, "هدفون آلفا مدل دو", 150.),
                         3: row(3, "هدفون بتا", 250., "بتا"),
                         4: row(4, "هدفون بدون قیمت", None)}
        self.reviews = []
        for pid in (1, 2, 3, 4):
            bodies = ["کیفیت ساخت عالی است. صدای خوب و باتری خوب.",
                      "باتری و شارژ خوب. کیفیت ساخت خوب، صدای عالی.",
                      "باتری ضعیف بود. کیفیت ساخت پایین، صدا بد."]
            for i, body in enumerate(bodies[:1] if pid == 3 else bodies, 1):
                self.reviews.append({"product_id": pid, "comment_id": pid*100+i, "body_raw": body,
                                     "recommendation_status": "recommended" if i < 3 else "not_recommended"})
        self.searches, self.reads = 0, 0

    def signature(self):
        return self.version

    def recorded_filters(self, c):
        return {}

    def search(self, query, filters, limit, method):
        self.searches += 1
        # Intentionally not filtering: the independent policy is mandatory.
        return {"items": [{"product_id": x} for x in self.products], "retrieval_method": method}

    def facts(self, ids):
        return {x: deepcopy(self.products[x]) for x in ids if x in self.products}

    def get_reviews(self, pid):
        self.reads += 1
        return MemoryReviewStore(self.reviews, complete=True).get(pid)


class TrackingFactory:
    def __init__(self, outcome="valid"):
        self.outcome = outcome
        self.calls = []
    def __call__(self, stage, model, limit):
        owner = self
        class Client:
            def generate(self, system, user):
                owner.calls.append(stage)
                if owner.outcome == "failure":
                    raise RuntimeError("fixture provider error")
                output = ControlledTransport(stage, model, limit).generate(system, user)
                data = json.loads(output["text"])
                if owner.outcome == "invalid":
                    data["highlight_ids"] = ["fake"]
                if owner.outcome == "override":
                    data["winner"] = 3
                if owner.outcome == "suppress":
                    data["highlight_ids"] = [data["highlight_ids"][-1]]
                return {**output, "text":json.dumps(data), "usage_known":True,
                        "prompt_tokens":140, "completion_tokens":30}
        return Client()


@pytest.fixture(autouse=True)
def safe_environment(monkeypatch):
    for k, v in {"QBC13_API_KEY": "", "OPENAI_API_KEY": "", "FOROUHAR_LANGFUSE_ENABLED": "0",
                 "QBC13_SOURCE_PRICE_UNIT": "", "QBC13_PRO_MAX_ATTEMPTS": "2",
                 "QBC13_MODEL_TARIFFS_JSON": "{}", "QBC13_REVIEW_GENERATION_MODE": "extractive",
                 "QBC13_BACKEND_URL": "", "QBC13_REVIEW_SOURCE": str(ROOT/"storage/catalog.sqlite3"),
                 **{"QBC13_"+k.upper()+"_MODEL": v for k,v in DEFAULT_MODELS.items()}}.items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def gateway():
    return FixtureGateway()


def make_flow(gateway, tmp_path, factory=None, **kwargs):
    return ShoppingCompanion(gateway_factory=lambda:gateway, client_factory=factory,
                             export=False, store=TraceStore(tmp_path/"shopping.sqlite"), **kwargs)


def complex_request(**kwargs):
    return {"query": "مقایسه هدفون از نظر کیفیت، صدا و باتری", "product_ids": [1, 2],
            "limit": 2, "allow_llm": True, **kwargs}


def test_score_and_mandatory_permissions():
    assert routing_score(.5, .8, .9, .6) == pytest.approx(.585)
    budget = RequestBudget(authorized=True, available=True, models=DEFAULT_MODELS)
    policy = PolicyEngine(budget)
    assert policy.route("critic", confidence=0., complexity=1., value=1.).mode == "rule"
    assert policy.route("checkout", confidence=0., complexity=1., value=1.).mode == "human"
    assert policy.route("recommendation", confidence=0., complexity=1., value=1., evidence=False).mode == "local_validate"
    assert policy.route("recommendation", confidence=0., complexity=1., value=1.).mode == "llm"
    assert policy.route("recommendation", confidence=1., complexity=0., value=0.).mode == "local"
    assert policy.route("recommendation", confidence=.5, complexity=.5, value=.2).mode == "local_validate"
    with pytest.raises(ValueError):
        routing_score(float("nan"), 0., 0., 0.)


@pytest.mark.parametrize("req", [
    {"query":"",}, {"query":"هدفون", "allow_llm":"true"}, {"query":"هدفون","product_ids":[True]},
    {"query":"هدفون","priorities":{"ساختگی":2}}, {"query":"هدفون","max_price":float("nan")},
    {"query":"هدفون","min_price":200,"max_price":100}, {"query":"هدفون","unknown":1},
])
def test_request_schema_rejects_invalid(req):
    with pytest.raises(ValidationError):
        ShoppingRequest.model_validate(req)


def test_parse_intersects_budget_and_detects_unparsed_hard_constraints():
    p = parse_requirements(ShoppingRequest(query="هدفون با بودجه ۲ میلیون", max_price=1500000,
                                           priorities={"صدا":5}))
    assert p.constraints.max_price == 1500000 and p.search_text == "هدفون" and p.priorities["صدا"] == 5
    p = parse_requirements(ShoppingRequest(query="هدفون تا ۲ میلیون تومان"))
    assert p.constraints.max_price == 2000000 and p.constraints.price_unit == "toman"
    for q in ("هدفون تا 500000", "هدفون حتما سازگار با همه دستگاه ها", "هدفون برند سونی"):
        assert parse_requirements(ShoppingRequest(query=q)).clarification
    assert parse_requirements(ShoppingRequest(query="مقایسه #۱ و #۲")).constraints.product_ids == [1,2]


def test_publisher_not_product_anchor():
    book = {"title_fa":"کتاب بدخواهی اثر نویسنده انتشارات کتاب کوله پشتی", "brand":"کوله پشتی",
            "category1":"کتاب و مجله"}
    assert relevance("کوله پشتی", book) == 0
    assert relevance("کوله پشتی", {"title_fa":"کوله پشتی مردانه"}) == 1


def test_real_graph_and_scores(gateway, tmp_path):
    w = make_flow(gateway, tmp_path, TrackingFactory(), engine="langgraph")
    o = w.run(complex_request())
    s, t = o["state"], o["trace"]
    assert t["engine"] == "LangGraph" and s["decision"]["status"] == "recommended" and s["validation"]["passed"]
    assert s["decision"]["product_id"] == 1 and s["decision"]["highlight_mode"] == "llm"
    assert t["api_attempts"] == 1 and t["estimated_cost_usd"] is None
    assert 0 < t["tool_calls"] <= MAX_TOOL_CALLS
    assert {e["agent"] for e in t["events"]} >= {"Discovery","Evidence","Recommendation","Critic","Human Checkout"}
    assert w.checkout.order is None and s["checkout"]["status"] == "awaiting_human_preview"
    # Persistent metadata has no raw query/quote or key.
    persisted = json.dumps(w.store.recent(), ensure_ascii=False)
    assert complex_request()["query"] not in persisted
    assert gateway.reviews[0]["body_raw"] not in persisted


def test_python_and_langgraph_parity(gateway, tmp_path):
    outs = [make_flow(gateway,tmp_path,engine=e).run(complex_request(allow_llm=False), record=False)
            for e in ("python", "langgraph")]
    for field in ("decision","evidence","scores","candidates","validation"):
        assert outs[0]["state"][field] == outs[1]["state"][field]


def test_budget_filters_and_unknown_currency(gateway,tmp_path):
    w = make_flow(gateway,tmp_path)
    s = w.run({"query":"هدفون","brand":"آلفا","max_price":120.})["state"]
    assert [x["product_id"] for x in s["candidates"]] == [1]
    assert s["decision"]["product_id"] == 1 and s["validation"]["passed"]
    rejected = {r["product_id"]:r["reasons"] for r in s["rejected"]}
    assert "over_budget" in rejected[2] and "brand_mismatch" in rejected[3]
    assert "price_or_unit_unknown" in rejected[4]
    s = w.run({"query":"هدفون","product_ids":[1],"max_price":300.,"price_unit":"toman"})["state"]
    assert s["decision"]["status"] == "no_match" and not w.checkout.eligible_products()


def test_insufficient_evidence_and_clarification_never_call(gateway,tmp_path):
    f = TrackingFactory()
    w = make_flow(gateway,tmp_path,f)
    for req, status in (({"query":"هدفون","product_ids":[3],"allow_llm":True},"insufficient_evidence"),
                        ({"query":"هدفون حتما اصل","allow_llm":True},"clarify"),
                        ({"query":"هدفون","product_ids":[99],"allow_llm":True},"no_match")):
        o = w.run(req,strategy="llm_first")
        assert o["state"]["decision"]["status"] == status and o["trace"]["api_attempts"] == 0
        assert o["state"]["checkout"]["status"] == "blocked"
    assert not f.calls


@pytest.mark.parametrize("failure", ["invalid","override","suppress","failure"])
def test_llm_failure_and_forgery_fallback(gateway,tmp_path,failure):
    f = TrackingFactory(failure)
    w = make_flow(gateway,tmp_path,f)
    a = w.run(complex_request())
    b = w.run(complex_request())
    assert a["state"]["decision"]["highlight_mode"] == "local" and a["state"]["validation"]["passed"]
    assert a["state"]["decision"]["product_id"] == 1
    assert a["trace"]["api_attempts"] == 1 and b["trace"]["api_attempts"] == 1
    assert not b["trace"]["cached"] and len(f.calls)==2
    assert any(d["reason"] == "llm_failed_or_invalid_citations_local_fallback" for d in a["trace"]["decisions"])


def test_consent_attempt_budget_and_cache_invalidation(gateway,tmp_path,monkeypatch):
    f = TrackingFactory()
    w = make_flow(gateway,tmp_path,f)
    a = w.run(complex_request(allow_llm=False))
    assert a["trace"]["api_attempts"] == 0
    assert w.run(complex_request(allow_llm=False))["trace"]["cached"]
    b = w.run(complex_request()); assert b["trace"]["api_attempts"] == 1
    c = w.run(complex_request()); assert c["trace"]["cached"] and c["trace"]["api_attempts"] == 0
    assert b["state"]["decision"] == c["state"]["decision"] and len(f.calls) == 1
    gateway.version = "v2"
    assert not w.run(complex_request())["trace"]["cached"]
    monkeypatch.setenv("QBC13_COMPARE_MODEL","openai/gpt-4o-mini")
    assert not w.run(complex_request())["trace"]["cached"]
    monkeypatch.setenv("QBC13_PRO_MAX_ATTEMPTS","0")
    d = w.run(complex_request())
    assert not d["trace"]["api_attempts"] and d["state"]["decision"]["highlight_mode"] == "local"


def test_cache_expiry_and_no_price_checkout(gateway,tmp_path):
    w = make_flow(gateway,tmp_path,cache=ResultCache(ttl=0))
    req = {"query":"هدفون","product_ids":[4]}
    out = w.run(req)
    assert out["state"]["decision"]["status"] == "recommended"
    assert not w.checkout.eligible_products()
    assert not w.run(req)["trace"]["cached"]


def test_tool_allowlist_schema_and_call_cap(gateway):
    events = []
    runner = ToolRunner(ToolRuntime(gateway), events)
    with pytest.raises(PermissionError):
        runner.call("Evidence","parse_requirements", {"query":"هدفون"})
    with pytest.raises(PermissionError):
        runner.call("Recommendation","create_mock_order", {})
    with pytest.raises(ValidationError):
        runner.call("Discovery","parse_requirements",{"query":""})
    for _ in range(MAX_TOOL_CALLS-1):
        runner.call("Discovery","parse_requirements",{"query":"هدفون"})
    with pytest.raises(PermissionError):
        runner.call("Discovery","parse_requirements",{"query":"هدفون"})
    assert events[-1]["status"]=="denied"


def test_critic_catches_fabricated_price_citation_and_rank(gateway):
    r = ToolRuntime(gateway)
    p = parse_requirements(ShoppingRequest.model_validate(complex_request(allow_llm=False)))
    discovered = r.search(SearchInput(profile=p, limit=2, method="bm25"))
    candidates = r.constraints(CheckInput(profile=p,candidates=discovered.candidates)).accepted
    packs = [r.retrieve(RetrieveInput(candidate=c,priorities=p.priorities)) for c in candidates]
    scores = r.stats(StatsInput(profile=p,candidates=candidates,evidence=packs)).scores
    decision = r.rank(RankInput(profile=p,candidates=candidates,evidence=packs,scores=scores))
    base = ValidateInput(profile=p,candidates=candidates,evidence=packs,scores=scores,decision=decision)
    assert r.validate(base).passed
    v = base.model_copy(deep=True); v.candidates[0].price_recorded=1.
    assert not r.validate(v).constraints_ok
    v = base.model_copy(deep=True); v.evidence[0].citations[0].text="نقل قول ساختگی"
    assert not r.validate(v).citations_ok
    v = base.model_copy(deep=True); v.scores[0].score=0.
    assert not r.validate(v).ranking_ok
    v = base.model_copy(deep=True); v.decision.product_id=99
    assert not r.validate(v).recommendation_ok


def test_human_approval_rejection_idempotency_and_stale_drafts(gateway,tmp_path):
    w = make_flow(gateway,tmp_path)
    w.run(complex_request(allow_llm=False))
    with pytest.raises(CheckoutError):
        w.prepare_checkout(3)
    draft = w.prepare_checkout(1)
    for consent in (False, "true", 1, None):
        with pytest.raises(CheckoutError):
            w.approve_checkout(draft["draft_id"],confirmed=consent)
    with pytest.raises(CheckoutError):
        w.approve_checkout("wrong",confirmed=True)
    w.cancel_checkout(draft["draft_id"])
    assert w.checkout.order is None
    with pytest.raises(CheckoutError):
        w.approve_checkout(draft["draft_id"],confirmed=True)
    new = w.prepare_checkout(1)
    receipt = w.approve_checkout(new["draft_id"],confirmed=True)
    assert receipt == w.approve_checkout(new["draft_id"],confirmed=True)
    assert not receipt["external_transaction"] and not receipt["payment_processed"]
    with pytest.raises(CheckoutError):
        w.prepare_checkout(2)
    w.run(complex_request(allow_llm=False))
    assert w.checkout.order is None
    with pytest.raises(CheckoutError):
        w.approve_checkout(new["draft_id"],confirmed=True)


def test_snapshot_expiry_and_session_isolation(gateway,tmp_path):
    clock = [0.]
    w = make_flow(gateway,tmp_path,checkout=CheckoutSession(ttl=10,clock=lambda:clock[0]))
    other = make_flow(gateway,tmp_path)
    w.run(complex_request(allow_llm=False)); draft = w.prepare_checkout(1)
    with pytest.raises(CheckoutError):
        other.approve_checkout(draft["draft_id"],confirmed=True)
    gateway.version="changed"
    with pytest.raises(CheckoutError):
        w.approve_checkout(draft["draft_id"],confirmed=True)
    w.run(complex_request(allow_llm=False)); draft=w.prepare_checkout(1)
    clock[0]=11.
    with pytest.raises(CheckoutError):
        w.approve_checkout(draft["draft_id"],confirmed=True)


def test_bundled_real_data_with_budget_and_report():
    w = ShoppingCompanion(engine="langgraph",export=False)
    req={"query":"کفش پیاده روی","product_ids":[1696173,2896502],"max_price":2000000.,"limit":2}
    s = w.run(req,record=False)["state"]
    assert s["decision"]["product_id"] == 1696173 and s["validation"]["passed"]
    assert s["rejected"][0]["product_id"] == 2896502
    assert all(c["product_id"] == 1696173 for e in s["evidence"] for c in e["citations"])
    report=json.loads(REPORT_PATH.read_text(encoding="utf8"))
    assert report["all_passed"] and report["total_runs"] == 30
    assert report["real_gateway_attempts"] == 0 and not report["live_model_quality_measured"]
    assert report["summary"]["adaptive"]["simulated_attempts"] < report["summary"]["llm_first"]["simulated_attempts"]


def test_streamlit_full_interaction_no_network():
    from streamlit.testing.v1 import AppTest
    with patch("requests.request", side_effect=AssertionError("No HTTP")):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
        app.session_state["main_tabs"] = "همراه خرید هوشمند"
        app.run()
        assert not app.exception and not app.error
        app.button(key="shop_example_complex").click().run()
        app.button(key="FormSubmitter:shopping_request_form-اجرای همراه خرید").click().run()
        assert not app.exception and not app.error
        out=app.session_state["shopping_result"]
        assert out["state"]["validation"]["passed"] and out["trace"]["api_attempts"] == 0
        assert app.session_state["shopping_companion"].checkout.order is None
        app.button(key="shop_prepare_checkout").click().run()
        draft=app.session_state["shopping_companion"].checkout.draft
        assert app.button(key="shop_approve_checkout").disabled and draft["status"]=="pending_human"
        app.checkbox(key="shop_confirm_"+draft["draft_id"]).check().run()
        app.button(key="shop_approve_checkout").click().run()
        assert app.session_state["shopping_companion"].checkout.order["status"]=="mock_created"
        app.session_state["shopping_tabs"]="عامل‌ها، سیاست و ردیابی"; app.run()
        assert not app.exception and not app.error
        app.session_state["shopping_tabs"]="ارزیابی"; app.run()
        assert not app.exception and not app.error
        assert any(m.label=="فراخوانی واقعی Gateway" and m.value=="0" for m in app.metric)
