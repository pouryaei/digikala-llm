"""Regression tests for the new RAG route. No paid/API network calls."""
from __future__ import annotations
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from src.absa.intent import parse_intent
from src.absa.taxonomy import category_for
from src.absa.extractor import extract_mentions
from src.absa.service import analyze_batch, apply_plan, model_inputs
from src.absa.validator import validate_plan
from src.config import ROOT,Config
from src.task2_review_store import MemoryReviewStore,SQLiteReviewStore,FIELDS
from src.review_qa import ask_reviews
from src.rag import run_rag_pipeline
from src.dashboard_rag import ask
from bonus.professional import ProfessionalWorkflow
from bonus.observability import ResultCache,TraceStore

PID=3056743
PRODUCT={"product_id":PID,"title_fa":"کفش پیاده روی مردانه مدل 01","category1":"کفش مردانه"}
BOTH="ویژگی‌های خوب و بد پرتکرار این محصول چیست؟"
SOURCE=Config.CATALOG_PATH

@pytest.fixture(autouse=True)
def offline(monkeypatch,tmp_path):
    for k,v in {
        "QBC13_API_KEY":"","OPENAI_API_KEY":"","QBC13_BACKEND_URL":"",
        "FOROUHAR_LANGFUSE_ENABLED":"0","QBC13_REVIEW_SOURCE":str(SOURCE),
        "QBC13_PRO_MAX_ATTEMPTS":"2","QBC13_LLM_CACHE_PATH":str(tmp_path/"model.sqlite"),
        "QBC13_REVIEW_GENERATION_MODE":"extractive",
    }.items():monkeypatch.setenv(k,v)
    with patch("requests.request",side_effect=AssertionError("network not allowed for tests")):
        yield

def record(cid,body=None,*,pid=PID,title=None,adv=None,dis=None,label="recommended"):
    return {"comment_id":cid,"product_id":pid,"body_raw":body,"title_raw":title,
            "advantages_raw":adv,"disadvantages_raw":dis,"recommendation_status":label}

@pytest.mark.parametrize("q,kind,targets,polarity",[
    ("ویژگی های خوب پرتکرار این محصول چیه؟","positive",(), "positive"),
    ("ویژگی های بد پرتکرار این محصول چیه؟","negative",(), "negative"),
    ("مشتری ها بیشتر از چی ناراضی بودن؟","negative",(), "negative"),
    ("دلایل عدم رضایت چیست؟","negative",(), "negative"),
    ("چه ویژگی‌های خوب و بد پرتکراری دارد؟","both",(),None),
    ("در مجموع چه مزایا و معایبی دارد؟","both",(),None),
    ("نقاط قوت و ضعف","both",(),None),
    ("کیفیت دوخت چطوره؟","aspect",("stitching",),None),
    ("زیره کفش چطوره؟","aspect",("outsole",),None),
    ("خریداران درباره باتری چه گفته‌اند؟","aspect",("battery",),None),
    ("چند نفر این محصول را پیشنهاد کرده‌اند؟","legacy",(),None),
    ("آیا خریدش ارزش دارد؟","legacy",(),None),
    ("نظر کاربران درباره جوهر چیه؟","legacy",(),None),
    ("qwertynonexistent","legacy",(),None),
])
def test_query_router(q,kind,targets,polarity):
    i=parse_intent(q,category="shoes",title=PRODUCT["title_fa"])
    assert (i.kind,i.aspects,i.polarity)==(kind,targets,polarity)

@pytest.mark.parametrize("body,expected",[
    ("جنس خوبه ولی دوخت ضعیفه",{("material","positive"),("stitching","negative")}),
    ("راحت نیست و سبک است",{("comfort","negative"),("weight","positive")}),
    ("کیفیت بد نیست",{("quality","positive")}),
    ("کیفیت معمولی است",set()),
    ("چسبش زود وامیره",{("glue","negative")}),
    ("لژ کفش فوق العاده بی کیفیت هست",{("outsole","negative")}),
    ("جنس کف کفش یه کم ضعیف هست",{("outsole","negative")}),
    ("دوخت و جنس عالی",{("stitching","positive"),("material","positive")}),
    ("راحت اما زشت",{("comfort","positive"),("appearance","negative")}),
    ("تمیز کردنش سخته",{("cleaning","negative")}),
    ("ضربه زمین رو خیلی خوب جذب میکنه",{("cushion","positive")}),
    ("به احتمال زیاد زرد میشه",set()),
    ("کفش برای راه رفتن های سبک",set()),
    ("كفش خيلي راحت است",{("comfort","positive")}),
    ("کفی نرم و انعطاف‌پذیر داره",{("insole","positive"),("softness","positive")}),
])
def test_clause_aspect_and_sentiment(body,expected):
    mentions=list(extract_mentions(record(1,body),"shoes"))
    assert {(m.aspect_id,m.polarity) for m in mentions if m.polarity!="unknown"}==expected
    assert all(m.quote in body for m in mentions)

def test_categories_use_metadata_not_misleading_design_word():
    assert category_for({"category1":"پسرانه","sub_category":"clothe","title_fa":"هودی طرح هدفون"})=="wear"
    assert category_for({"category1":"تجهیزات استودیویی","category2":"هدفون حرفه‌ای","sub_category":"book & stationary & art"})=="electronics"
    assert category_for({"category1":"مراقبت پوست"})=="beauty"

def _rows():
    return [
        record(1,"راحت است ولی سایزش کوچک است",title="راحت است",adv="['راحت','سبک']",dis="['راحت نیست']"),
        record(1,"راحت است"),  # duplicate ID must not boost frequency
        record(2,"راحت نیست ولی دوخت خوب است",adv="['راحتی']"),  # weak field hint not stronger than explicit fault
        record(3,"وزن و کیفیت",label="recommended"), # no overall-label projection
        record(4,"کیفیت خوب است و جنس خوب است",adv="['زشته']",label="not_recommended"),
        record(5,"لژ کفش ضعیفه",pid=PID+1),
        record(6,None,label="recommended"),
    ]

def ask_fixture(q=BOTH,**kwargs):
    store=kwargs.pop("store",MemoryReviewStore(_rows(),complete=True))
    return ask_reviews(PID,q,store=store,product=PRODUCT,analysis_mode="absa",**kwargs)

def validate_result(r,original):
    assert r["absa"]["summary"]==r["answer"]
    for row in r["absa"]["aspects"]:
        assert row["positive_count"]==row["positive_only"]+row["mixed_count"]
        assert row["negative_count"]==row["negative_only"]+row["mixed_count"]
        assert row["mentioned_count"]==row["positive_only"]+row["negative_only"]+row["mixed_count"]+row["unknown_count"]
        assert 0<=row["mentioned_count"]<=row["denominator"]==r["stats"]["text_review_count"]
        for sign in ("positive","negative","unknown"):
            assert len({e["comment_id"] for e in row["evidence"][sign]})==len(row["evidence"][sign])
            assert bool(row[sign+"_count"])==bool(row["evidence"][sign])
            for e in row["evidence"][sign]:
                assert e["aspect_id"]==row["aspect_id"] and e["polarity"]==sign
                assert e["product_id"]==r["product_id"]
                assert e["comment_id"] in original
                assert e["text"] in (original[e["comment_id"]].get(e["field"]) or "")
    assert len({e["comment_id"] for e in r["evidence"]})==len(r["evidence"])
    assert "«" not in r["answer"] and "نظر 53780363" not in r["answer"]

def test_all_rows_dedup_mixed_unknown_and_top_k_independent():
    store=MemoryReviewStore(_rows(),complete=True)
    a=ask_fixture(store=store,top_k=1,use_cache=False)
    b=ask_fixture(store=store,top_k=8,use_cache=False)
    assert a["stats"]["total_reviews"]==5 and a["stats"]["text_review_count"]==4
    assert a["absa"]["aspects"]==b["absa"]["aspects"]
    assert a["absa"]["positive_aspects"]==b["absa"]["positive_aspects"]
    assert a["absa"]["negative_aspects"]==b["absa"]["negative_aspects"]
    assert len(a["evidence"])==1
    assert len(b["evidence"])>1
    rows={r["aspect_id"]:r for r in b["absa"]["aspects"]}
    assert rows["comfort"]["positive_count"]==1
    assert rows["comfort"]["negative_count"]==2
    assert rows["comfort"]["mixed_count"]==1
    assert rows["weight"]["unknown_count"]==1
    assert rows["appearance"]["negative_count"]==1 and rows["appearance"]["positive_count"]==0
    assert "outsole" not in rows
    validate_result(b,{r["comment_id"]:r for r in store.get(PID).reviews})

def test_no_cross_product_and_no_uncovered_facet_hallucination():
    missing=ask_fixture("باتری چطوره؟",llm=NeverCall())
    assert missing["answer_mode"]=="insufficient_evidence"
    assert not missing["evidence"] and missing["meta"]["api_attempts"]==0
    partial=ask_fixture("کیفیت و باتری این محصول را جمع بندی کن",llm=NeverCall())
    assert partial["absa"]["uncovered_aspects"]==["battery"]
    assert "شاهد مرتبط کافی" in partial["answer"] and partial["meta"]["api_attempts"]==0

def test_numerical_recommendation_uses_legacy_exact_labels_without_call():
    r=ask_fixture("چند نفر خرید این محصول را پیشنهاد کرده‌اند؟",generation_mode="llm",llm=NeverCall())
    assert "absa" not in r and r["stats"]["valid_label_count"]==5 and r["stats"]["recommended_count"]==4
    assert r["meta"]["api_calls"]==0 and "«" not in r["answer"]

def test_absa_cache_is_content_versioned():
    a=ask_fixture(store=MemoryReviewStore([record(123,"دوخت عالی")],complete=True))
    assert not a["meta"]["aspect_cache_hit"]
    b=ask_fixture("دوخت چطوره",store=MemoryReviewStore([record(123,"دوخت عالی")],complete=True))
    assert b["meta"]["aspect_cache_hit"]
    c=ask_fixture("دوخت چطوره",store=MemoryReviewStore([record(123,"دوخت ضعیف")],complete=True))
    assert not c["meta"]["aspect_cache_hit"] and c["absa"]["aspects"][0]["negative_count"]==1

def test_scope_is_explicit_and_legacy_mode_preserved():
    r=ask_fixture(store=MemoryReviewStore(_rows(),complete=False))
    assert "نه همهٔ نظرات محصول" in r["answer"]
    legacy=run_rag_pipeline("ایرادهای پرتکرار چیست؟",PID,analysis_mode="legacy",generation_mode="extractive")
    assert "absa" not in legacy and "«" in legacy["answer"]

def test_actual_199_review_example_has_fine_facets_and_verified_sources():
    r=ask(PID,BOTH)
    assert r["status"]=="answered" and r["absa"]["scanned_review_count"]==199
    assert r["absa"]["text_review_count"]==199 and r["meta"]["api_attempts"]==0
    by_id={x["aspect_id"]:x for x in r["absa"]["aspects"]}
    # Hand-reviewed lower bounds from the actual comments, not claims of
    # exact human-gold totals for the corpus.
    for aspect,sign,lower in [("weight","positive",18),("softness","positive",6),
                             ("cleaning","negative",7),("outsole","negative",3),
                             ("glue","negative",2),("color_stability","negative",3)]:
        assert by_id[aspect][sign+"_count"]>=lower
    validate_result(r,{row["comment_id"]:row for row in SQLiteReviewStore(SOURCE).get(PID).reviews})
    a=ask(PID,"ویژگی های خوب پرتکرار این محصول چیه؟")
    b=ask(PID,"ویژگی های بد پرتکرار این محصول چیه؟")
    assert a["absa"]["positive_aspects"] and not a["absa"]["negative_aspects"]
    assert b["absa"]["negative_aspects"] and not b["absa"]["positive_aspects"]
    assert a["answer"]!=b["answer"] and len(a["answer"])<400 and len(b["answer"])<400

class NeverCall:
    model="never"
    def generate(self,*_):
        raise AssertionError("Should remain local")

class PlanLLM:
    model="fixture-absa"
    def __init__(self,invalid=None):self.calls=0;self.invalid=invalid
    def generate(self,system,user):
        self.calls+=1
        data=json.loads(user)
        row=data["facts"]
        pos=next((x["id"] for x in row if x["focus"]=="positive"),None)
        neg=next((x["id"] for x in row if x["focus"]=="negative"),None)
        plan={"highlights":[x for x in (pos,neg) if x],"uncertain":[]}
        if self.invalid=="fact":plan["highlights"]=["fabricated:positive"]
        if self.invalid=="number":plan["count"]=10000
        if self.invalid=="quote":plan["uncertain"]=[{"id":"U999","polarity":"positive","quote":"ساختگی"}]
        if self.invalid=="balance":plan["highlights"]=[pos]
        return {"text":json.dumps(plan,ensure_ascii=False),"api_attempts":1,
                "prompt_tokens":125,"completion_tokens":21,"usage_known":True}

def test_llm_plan_replaces_summary_not_counts_and_cache_cost_zero():
    fake=PlanLLM()
    base=ask_fixture(use_cache=False)
    live=ask_fixture(llm=fake,generation_mode="llm")
    assert live["answer_mode"]=="grounded" and live["absa"]["summary_method"]=="validated_llm_prioritization"
    assert live["answer"]!=base["answer"] and live["absa"]["aspects"]==base["absa"]["aspects"]
    assert live["absa"]["positive_aspects"]==base["absa"]["positive_aspects"]
    assert live["absa"]["negative_aspects"]==base["absa"]["negative_aspects"]
    assert live["meta"]["api_attempts"]==1 and fake.calls==1 and "«" not in live["answer"]
    cached=ask_fixture(llm=fake,generation_mode="llm")
    assert cached["meta"]["cached"] and cached["meta"]["api_attempts"]==0 and fake.calls==1

@pytest.mark.parametrize("invalid",["fact","number","quote","balance"])
def test_invalid_model_plans_fall_back_unchanged(invalid):
    base=ask_fixture(use_cache=False)
    fake=PlanLLM(invalid)
    r=ask_fixture(llm=fake,generation_mode="llm",use_cache=False)
    assert fake.calls==1 and r["answer_mode"]=="extractive" and r["answer"]==base["answer"]
    assert r["absa"]["aspects"]==base["absa"]["aspects"]
    assert r["meta"]["fallback_reason"]=="absa_model_validation_failed"

def test_ambiguity_suggestions_are_not_incremented_into_statistics():
    r=ask_fixture(use_cache=False)
    facts,unknown=model_inputs(r)
    assert unknown
    ids=[next(x["id"] for x in facts if x["focus"]==sign) for sign in ("positive","negative")]
    plan={"highlights":ids,"uncertain":[{"id":unknown[0]["id"],"polarity":"positive","quote":unknown[0]["quote"]}]}
    a=apply_plan(r,plan)
    assert a["absa"]["aspects"]==r["absa"]["aspects"]
    assert a["absa"]["uncertain_model_observations"][0]["counted"] is False
    bad={**plan,"uncertain":[{**plan["uncertain"][0],"quote":"غيرواقعی"}]}
    with pytest.raises(ValueError):apply_plan(r,bad)

def test_model_budget_and_missing_key_do_not_call(monkeypatch):
    without=ask_fixture(generation_mode="llm",use_cache=False)
    assert without["answer_mode"]=="extractive" and without["meta"]["api_attempts"]==0
    monkeypatch.setenv("QBC13_PRO_MAX_ATTEMPTS","0")
    fake=PlanLLM()
    local=ask_fixture(generation_mode="llm",llm=fake)
    assert local["meta"]["api_attempts"]==0 and fake.calls==0

def workflow(tmp_path,engine="python",factory=None):
    return ProfessionalWorkflow(engine=engine,export=False,
        store=TraceStore(tmp_path/"trace.sqlite"),cache=ResultCache(capacity=10,ttl=600),client_factory=factory)

def test_graph_absa_real_python_langgraph_parity_and_budget(tmp_path):
    request={"intent":"qa","query":BOTH,"product_ids":[PID],"review_analysis_mode":"absa","allow_llm":False}
    a=workflow(tmp_path).run(request)
    b=workflow(tmp_path,"langgraph").run(request)
    assert a["result"]["answer"]==b["result"]["answer"]
    assert a["result"]["absa"]==b["result"]["absa"]
    assert b["trace"]["engine"]=="LangGraph" and b["trace"]["api_attempts"]==0
    f=PlanLLM()
    w=workflow(tmp_path,"langgraph",lambda *_:f)
    r=w.run({**request,"allow_llm":True})
    assert r["trace"]["api_attempts"]==f.calls==1 and r["trace"]["model_outcome"]=="citations_verified"
    assert r["result"]["answer_mode"]=="grounded"
    assert r["result"]["absa"]["aspects"]==a["result"]["absa"]["aspects"]
    assert w.run({**request,"allow_llm":True})["trace"]["cached"]
    old=w.run({**request,"review_analysis_mode":"legacy"})
    assert not old["trace"]["cached"] and "absa" not in old["result"]
    for trace in w.store.recent():assert BOTH not in json.dumps(trace,ensure_ascii=False)

def test_real_streamlit_tab_shows_summary_table_and_separate_quotes():
    from streamlit.testing.v1 import AppTest
    a=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60)
    a.session_state["main_tabs"]="دستیار تحلیلی کالا (RAG)"
    a.session_state["review_product_catalog"]={PID:PRODUCT["title_fa"]}
    a.session_state["review_product_choice"]=PID
    a.run()
    assert not a.exception
    assert a.checkbox(key=f"review_absa_llm_{PID}").value is False
    a.button(key="review_example_خلاصهٔ نقاط قوت و ضعف").click().run()
    assert not a.exception
    r=a.session_state["review_chats"][PID][-1]["entry"]["data"]
    assert r["absa"]["scanned_review_count"]==199
    assert r["meta"]["api_attempts"]==0
    assert any("شواهد نظرات" in box.label for box in a.expander)
    assert any("ویژگی" in df.value.columns for df in a.dataframe)
    assert len(a.tabs)==6 and not any(b.key=="open_shopping" for b in a.button)
    assert "«" not in r["answer"]

def test_coordination_of_multiple_facets_and_colloquial_fault():
    r=record(101,"قیمت و تاریخ و کیفیت محصول مناسب بود")
    assert {(m.aspect_id,m.polarity) for m in extract_mentions(r,"beauty") if m.polarity!="unknown"}=={
        ("price","positive"),("freshness","positive"),("quality","positive")}
    r=record(102,"جنس و دوختش مورد پسندم نبود")
    assert {(m.aspect_id,m.polarity) for m in extract_mentions(r,"wear") if m.polarity!="unknown"}=={
        ("material","negative"),("stitching","negative")}

def test_optional_api_supports_absa_and_preserves_legacy_contract():
    from fastapi.testclient import TestClient
    from task2_api import app
    with TestClient(app) as client:
        data=client.post("/api/reviews/ask",json={"product_id":PID,"query":BOTH,"analysis_mode":"absa"}).json()["data"]
        assert data["absa"]["scanned_review_count"]==199 and data["meta"]["api_attempts"]==0
        response=client.post("/api/reviews/ask",json={"product_id":PID,"query":BOTH,"allow_llm":"false"})
        assert response.status_code==422

def test_benchmark_source_integrity_and_disjoint_verification():
    from scripts.evaluate_absa import evaluate_set
    names=("annotated_statements.json","random_review_audit.json","random_review_verification.json")
    idsets=[]
    for name in names:
        data=json.loads((ROOT/"evaluation/absa"/name).read_text(encoding="utf8"))
        idsets.append({r["comment_id"] for r in data["cases"]})
        result=evaluate_set(name)
        assert result["overall"]["cases"]==len(data["cases"])
        assert 0<=result["overall"]["f1"]<=1
    assert not (idsets[0]&idsets[1] or idsets[0]&idsets[2] or idsets[1]&idsets[2])

def test_contextual_extraction_of_unrecognized_review_is_separate_and_allowlisted():
    store=MemoryReviewStore(_rows()+[record(90,"با فشار کمی از هم باز شد و دیگر نتوانستم از آن استفاده کنم")],complete=True)
    r=ask_fixture(store=store,use_cache=False)
    facts,unknown=model_inputs(r)
    source=next(row for row in unknown if row["comment_id"]==90 and row["aspect_id"] is None)
    plan={"highlights":[next(x["id"] for x in facts if x["focus"]==sign) for sign in ("positive","negative")],
          "uncertain":[{"id":source["id"],"aspect_id":"durability","polarity":"negative","quote":source["quote"]}]}
    updated=apply_plan(r,plan)
    assert updated["absa"]["aspects"]==r["absa"]["aspects"]
    assert updated["absa"]["uncertain_model_observations"][0]["aspect_id"]=="durability"
    assert updated["absa"]["uncertain_model_observations"][0]["counted"] is False
    plan["uncertain"][0]["aspect_id"]="battery"
    with pytest.raises(ValueError):apply_plan(r,plan)
