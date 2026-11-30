"""Target-aware hybrid release regressions. Remote transport is simulated."""
import json
from unittest.mock import patch

import pytest

from bonus.professional import ProfessionalWorkflow
from bonus.observability import ResultCache, TraceStore
from src.absa.aggregator import aggregate
from src.absa.context_model import ContextTransformer, load_model
from src.absa.contextual import prepare_work, try_contextual, _remote_candidates
from src.catalog import open_catalog
from src.config import Config
from src.review_qa import ask_reviews
from src.task2_review_store import MemoryReviewStore, SQLiteReviewStore

PID=763293
Q="ویژگی‌های خوب و بد پرتکرار این محصول چیست؟"
FIXTURE_PID=99999
PRODUCT={"product_id":FIXTURE_PID,"title_fa":"کفش مردانه","category1":"کفش"}
DURABILITY="دوام این محصول چطوره؟"
IMPLICIT="با فشار کمی از هم باز شد و دیگر نتوانستم از آن استفاده کنم"


@pytest.fixture(autouse=True)
def offline(monkeypatch,tmp_path):
    for k,v in {
        "QBC13_API_KEY":"","OPENAI_API_KEY":"","QBC13_BACKEND_URL":"",
        "FOROUHAR_LANGFUSE_ENABLED":"0","QBC13_REVIEW_SOURCE":str(Config.CATALOG_PATH),
        "QBC13_PRO_MAX_ATTEMPTS":"2","QBC13_LLM_CACHE_PATH":str(tmp_path/"llm.sqlite"),
        "QBC13_REVIEW_GENERATION_MODE":"extractive",
    }.items():monkeypatch.setenv(k,v)
    with patch("requests.request",side_effect=AssertionError("network prohibited")):
        yield


def record(i,s,pid=FIXTURE_PID):
    return {"product_id":pid,"comment_id":i,"body_raw":s}


def fixture_store():
    return MemoryReviewStore([record(1,"دوام خوبه"),record(2,IMPLICIT),
                              record(3,"دوام خیلی بد",FIXTURE_PID+1)],complete=True)


def ask_fixture(**kw):
    return ask_reviews(FIXTURE_PID,DURABILITY,store=fixture_store(),product=PRODUCT,
                       analysis_mode="contextual",**kw)


def durability(r):
    return next(x for x in r["absa"]["aspects"] if x["aspect_id"]=="durability")


def test_trained_model_not_just_keyword_sign_and_integrity():
    m=load_model()
    assert isinstance(m,ContextTransformer)
    assert m.meta["train_count"]==24537 and m.meta["architecture"]["layers"]==2
    p=m.predict([("price","قیمت این محصول گرونه","","","body_raw"),
                 ("price","از معروف ترین و گرون ترین مارک ها هم بهتر بود","","","body_raw")])
    assert p[0].label=="negative" and p[1].label=="other"
    assert all(x.confidence>=m.threshold for x in p)


def test_actual_review_regressions_all_scoped():
    a,w=try_contextual(PID,Q,source=Config.CATALOG_PATH,use_cache=False)
    index=aggregate(w.rows,w.mentions,PID,w.denominator,w.category)
    assert len(w.rows)==172==a["absa"]["scanned_review_count"]
    assert 2133055 not in index["price"]["mentioned_ids"]
    assert any(e["comment_id"]==2133055 and e["polarity"]=="positive" for e in w.overall)
    assert 13166033 in index["price"]["positive_ids"]
    assert 13166033 not in index["price"]["negative_ids"]
    assert 13166033 not in index["authenticity"]["negative_ids"]
    assert 6885596 in index["quality"]["positive_ids"] and 6885596 not in index["quality"]["negative_ids"]
    for m in w.mentions:
        assert m.product_id==PID and m.quote in w.rows[m.comment_id][m.field]
    assert a["absa"]["contextual"]["transformer_evaluated"]>0
    assert a["absa"]["contextual"]["transformer_confirmed"]>0


def test_guarded_fallback_without_model():
    with patch("src.absa.contextual.load_model",return_value=None):
        a,w=try_contextual(PID,Q,source=Config.CATALOG_PATH,use_cache=False)
    assert not a["absa"]["contextual"]["transformer_available"]
    index=aggregate(w.rows,w.mentions,PID,w.denominator,w.category)
    assert 2133055 not in index["price"]["mentioned_ids"]
    assert 13166033 not in index["price"]["negative_ids"]
    assert 13166033 not in index["authenticity"]["negative_ids"]


@pytest.mark.parametrize("sentence,expected",[
    ("از برندهای گرون بهتر بود",set()),
    ("کیفیت برند قبلی عالی بود",set()),
    ("قیمتش از برندهای قبلی پایین تره",{("price","positive")}),
    ("از برندهای ارزون گرون تره",{("price","negative")}),
    ("کیفیت خوبه ولی قیمتش گرونه",{("quality","positive"),("price","negative")}),
])
def test_comparative_and_multi_aspect_pairs(sentence,expected):
    row=record(1,sentence)
    batch=MemoryReviewStore([row]).get(FIXTURE_PID)
    _,w=prepare_work(batch,Q,product=PRODUCT,use_cache=False)
    found={(m.aspect_id,m.polarity) for m in w.mentions if m.polarity!="unknown"}
    assert found==expected


class ExtractionMock:
    model="contextual-extraction-test"
    def __init__(self,invalid=None):
        self.calls=0
        self.invalid=invalid
    def generate(self,system,user):
        self.calls+=1
        data=json.loads(user)
        assert len(data["units"])<=2
        decisions=[]
        for c in data["units"]:
            d={"id":c["id"],"aspect_id":None,"target":"uncertain","polarity":"unknown","quote":None}
            if c["focus"]==IMPLICIT:
                d.update(aspect_id="durability",target="selected",polarity="negative",quote=c["focus"])
            decisions.append(d)
        if self.invalid=="quote":decisions[0]["quote"]="نظر ساختگی"
        if self.invalid=="aspect":decisions[0]["aspect_id"]="not_in_taxonomy"
        if self.invalid=="id":decisions[0]["id"]="C999"
        if self.invalid=="target":decisions[0].update(target="other",polarity="negative")
        if self.invalid=="other":decisions[0].update(target="other",polarity="unknown")
        return {"text":json.dumps({"decisions":decisions},ensure_ascii=False),"api_attempts":1,
                "prompt_tokens":120,"completion_tokens":50,"usage_known":True}


def test_llm_classifies_implicit_aspect_then_counts_exact_reviews():
    base=ask_fixture(use_cache=False)
    assert durability(base)["negative_count"]==0
    assert base["absa"]["contextual"]["unresolved_units"]>0
    fake=ExtractionMock()
    updated=ask_fixture(llm=fake,generation_mode="llm")
    x=durability(updated)
    assert updated["answer_mode"]=="grounded"
    assert (x["positive_count"],x["negative_count"],x["denominator"])==(1,1,2)
    assert x["evidence"]["negative"][0]["text"]==IMPLICIT
    assert x["evidence"]["negative"][0]["method"]=="llm_contextual_extraction"
    assert updated["absa"]["contextual"]["llm_reviewed_units"]==1
    assert fake.calls==1 and updated["meta"]["api_attempts"]==1
    cached=ask_fixture(llm=fake,generation_mode="llm")
    assert durability(cached)==x and cached["meta"]["cached"] and cached["meta"]["api_attempts"]==0
    assert fake.calls==1


@pytest.mark.parametrize("invalid",["quote","aspect","id","target","other"])
def test_invalid_or_other_target_never_fabricates_count(invalid):
    fake=ExtractionMock(invalid)
    r=ask_fixture(llm=fake,generation_mode="llm",use_cache=False)
    assert fake.calls==1
    assert durability(r)["negative_count"]==0
    assert r["absa"]["contextual"]["llm_counted_mentions"]==0


def test_missing_key_or_budget_respects_local(monkeypatch):
    a=ask_fixture(generation_mode="llm",use_cache=False)
    assert a["meta"]["api_attempts"]==0
    monkeypatch.setenv("QBC13_PRO_MAX_ATTEMPTS","0")
    fake=ExtractionMock()
    a=ask_fixture(llm=fake,generation_mode="llm",use_cache=False)
    assert a["meta"]["api_attempts"]==fake.calls==0


def test_graph_consent_budget_python_langgraph(tmp_path):
    r={"intent":"qa","query":Q,"product_ids":[PID],"review_analysis_mode":"contextual","allow_llm":False}
    f=ExtractionMock()
    def workflow(engine):
        return ProfessionalWorkflow(engine=engine,export=False,store=TraceStore(tmp_path/f"{engine}.sqlite"),
                    cache=ResultCache(capacity=10,ttl=600),client_factory=lambda *_:f)
    a=workflow("python").run(r)
    w=workflow("langgraph")
    b=w.run(r)
    assert a["result"]["answer"]==b["result"]["answer"]
    assert a["result"]["absa"]["aspects"]==b["result"]["absa"]["aspects"]
    assert b["trace"]["api_attempts"]==f.calls==0
    c=w.run({**r,"allow_llm":True})
    assert c["trace"]["api_attempts"]==f.calls==1
    assert c["result"]["absa"]["contextual"]["llm_reviewed_units"]>0
    assert w.run({**r,"allow_llm":True})["trace"]["cached"]
    assert f.calls==1


def test_real_streamlit_contextual_route_and_provenance():
    from streamlit.testing.v1 import AppTest
    from src.config import ROOT
    title=open_catalog().get_products([PID])[PID]["title_fa"]
    a=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60)
    a.session_state["main_tabs"]="دستیار تحلیلی کالا (RAG)"
    a.session_state["review_product_catalog"]={PID:title}
    a.session_state["review_product_choice"]=PID
    a.run()
    assert not a.exception and len(a.tabs)==6
    assert not a.checkbox(key=f"review_absa_llm_{PID}").value
    a.button(key="review_example_خلاصهٔ نقاط قوت و ضعف").click().run()
    assert not a.exception
    r=a.session_state["review_chats"][PID][-1]["entry"]["data"]
    assert r["absa"]["method"]=="contextual_target_absa"
    assert r["absa"]["contextual"]["transformer_available"]
    assert r["meta"]["api_attempts"]==0
    assert any("Transformer" in c.value for c in a.caption)
    assert any("مقایسه‌های کلی" in e.label for e in a.expander)
