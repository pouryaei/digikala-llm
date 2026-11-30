"""Product-local full-corpus ABSA, with a bounded content-versioned cache.

Counts are produced locally from unique comments and source-checked statements.
Only the current product is loaded. Existing QA remains the compatibility
path for recommendation statistics and unsupported open questions.
"""
from __future__ import annotations
from collections import Counter, OrderedDict
import hashlib
import json
from threading import RLock
from time import perf_counter

from . import ABSA_VERSION
from .aggregator import aggregate, select, serial_row, pick_evidence, evidence_dict
from .extractor import extract_mentions
from .intent import parse_intent
from .taxonomy import category_for, CATEGORY_LABEL, BY_ID, expand, active_aspects, norm
from .summarizer import render, candidates
from .validator import validate_plan
from .sentiment import _SPECULATION
from src.task2_review_store import ReviewDataError, identifier, resolve_review_store, unique_product_reviews, FIELDS
from src.task2_evidence_selector import useful

_CACHE = OrderedDict()
_LOCK = RLock()
_CACHE_CAPACITY=12

def _index(batch,rows,category,use_cache):
    payload=[ABSA_VERSION,category,batch.product_id,batch.scope,batch.complete_for_product,batch.source,
             [rows[cid] for cid in sorted(rows)]]
    fingerprint=hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode("utf8")).hexdigest()
    if use_cache:
        with _LOCK:
            if fingerprint in _CACHE:
                value=_CACHE.pop(fingerprint);_CACHE[fingerprint]=value
                return value,True
    denominator=sum(any(useful(row.get(f)) for f in FIELDS) for row in rows.values())
    mentions=(m for row in rows.values() for m in extract_mentions(row,category))
    index=aggregate(rows,mentions,batch.product_id,denominator,category)
    value=(index,denominator)
    # Cap both entry count and size of a cache entry; large products still
    # receive a complete scan but cannot occupy unbounded memory in the cache.
    if use_cache and len(rows)<=5000 and sum(r["mentioned_count"] for r in index.values())<=20000:
        with _LOCK:
            _CACHE[fingerprint]=value
            while len(_CACHE)>_CACHE_CAPACITY:_CACHE.popitem(last=False)
    return value,False

def _stats(rows,denominator,relevant,complete):
    labels=Counter(r.get("recommendation_status") for r in rows.values())
    valid=sum(labels[k] for k in ("recommended","not_recommended","no_idea"))
    return {"total_reviews":len(rows),"text_review_count":denominator,"relevant_review_count":len(relevant),
            "valid_label_count":valid,"recommended_count":labels["recommended"],
            "not_recommended_count":labels["not_recommended"],"no_idea_count":labels["no_idea"],
            "recommendation_rate":labels["recommended"]/valid if valid else None,"complete_for_product":bool(complete)}

def _reason(batch,rows,denominator,spec):
    if batch.status=="outside_sample":return "این محصول در محدودهٔ نمونهٔ ارزیابی نیست؛ فایل کامل نظرات را تعیین کنید."
    if batch.status=="outside_catalogue":return "این شناسه خارج از مجموعهٔ محصولات بسته است. برای پاسخ‌گویی از فایل کامل نظرات استفاده کنید."
    if not rows:return "برای این شناسه در دادهٔ در دسترس هیچ نظری پیدا نشد."
    if not denominator:return "نظرات این محصول متن قابل استناد ندارند."
    if spec.aspects:
        return "برای "+ "، ".join(BY_ID[a].label for a in spec.aspects)+" در متن نظرات این محصول شاهد مرتبط پیدا نشد."
    return "در نظرات این محصول اشارهٔ قابل تشخیص به ویژگی‌های کالا پیدا نشد."

def _meta(started,retrieval_seconds=0,cached=False):
    return {"analysis_method":"absa","absa_version":ABSA_VERSION,"generation_mode":"extractive",
            "api_calls":0,"api_attempts":0,"prompt_tokens":0,"completion_tokens":0,"usage_known":True,
            "cached":False,"aspect_cache_hit":cached,"retrieval_seconds":round(retrieval_seconds,6),
            "total_seconds":round(perf_counter()-started,6),
            "citation_check":"validated product, comment ID and exact source-field span"}

def analyze_batch(batch,question,*,product=None,top_k=8,use_cache=True,started=None,prepared_index=None):
    """Return None for legacy-compatible intents, otherwise a stable QA result."""
    started=perf_counter() if started is None else started
    category=category_for(product,batch.title)
    spec=parse_intent(question,title=batch.title or (product or {}).get("title_fa"),category=category)
    if not spec.supported:
        return None
    rows={r["comment_id"]:r for r in unique_product_reviews(batch.reviews,batch.product_id)}
    if prepared_index is None:
        (index,denominator),cached=_index(batch,rows,category,use_cache)
    else:
        index,denominator,cached=prepared_index
    entries,pos,neg,relevant=select(index,spec,category)
    # All count rows remain available, including aspects not in the limited
    # first evidence display. Per-aspect witnesses are independently verified.
    entries.sort(key=lambda r:(-r["mentioned_count"],r["aspect_id"]))
    serial=[serial_row(r,rows) for r in entries]
    by_id={r["aspect_id"]:r for r in serial}
    identified=set().union(*(r["mentioned_ids"] for r in index.values())) if index else set()
    polarized=set().union(*(r["positive_ids"]|r["negative_ids"] for r in index.values())) if index else set()
    a_count,p_count=len(identified),len(polarized)
    # Keep a tiny, deterministic set of otherwise unmapped real review
    # bodies for optional contextual extraction in broad summary requests.
    # They are not local facts, not counted, and never sent without consent.
    unresolved=[]
    if spec.kind in ("general","both"):
        eligible=[]
        for cid,row in rows.items():
            quote=(row.get("body_raw") or "").strip()
            if cid not in identified and 20<=len(quote)<=180 and useful(quote) and not _SPECULATION.search(norm(quote)):
                eligible.append((cid,quote))
        for cid,quote in sorted(eligible,key=lambda x:(-len(x[1]),x[0]))[:3]:
            unresolved.append({"comment_id":cid,"product_id":batch.product_id,"field":"body_raw","quote":quote})
    def ranked(source,sign):
        return [{"aspect_id":r["aspect_id"],"label":r["label"],"count":r[sign+"_count"],
                 "denominator":denominator,"evidence_ids":[e["comment_id"] for e in by_id[r["aspect_id"]]["evidence"][sign]]}
                for r in source]
    requested=[]
    for aid in spec.aspects:
        related=[r for k,r in index.items() if k in expand((aid,),category)]
        ids=set().union(*(r["mentioned_ids"] for r in related)) if related else set()
        requested.append({"aspect_id":aid,"label":BY_ID[aid].label,"matched_review_count":len(ids),
                          "covered":bool(ids)})
    missing=[r["aspect_id"] for r in requested if not r["covered"]]
    analysis={"version":ABSA_VERSION,"method":"local_clause_absa","category":category,
        "category_label":CATEGORY_LABEL[category],"intent":spec.kind,"polarity_filter":spec.polarity,
        "numeric":spec.numeric,"synthesis":spec.synthesis,"scope":batch.scope,
        "complete_for_product":bool(batch.complete_for_product),"review_count":len(rows),
        "text_review_count":denominator,"scanned_review_count":len(rows),
        "identified_review_count":a_count,"polarized_review_count":p_count,
        "requested_aspects":requested,"uncovered_aspects":missing,
        "aspects":serial,"positive_aspects":ranked(pos,"positive"),"negative_aspects":ranked(neg,"negative"),
        "model_review_candidates":unresolved,"uncertain_model_observations":[],"summary_method":"deterministic_aggregate"}
    evidence=pick_evidence(entries,pos,neg,rows,min(max(1,int(top_k)),20))
    # If the requested sign is absent but a facet was mentioned, display
    # literal examples of the available (opposite/unknown) experience, never
    # manufacture a witness of the requested sentiment.
    if not evidence and entries:
        evidence=pick_evidence(entries,
            [r for r in entries if r["positive_count"]],
            [r for r in entries if r["negative_count"]],rows,min(max(1,int(top_k)),20))
    summary=render(analysis) if evidence else None
    analysis["summary"]=summary
    stats=_stats(rows,denominator,relevant,batch.complete_for_product)
    main_ids={e["comment_id"] for e in evidence}
    # Retain the legacy contract: old consumers see only counts with an
    # actual matching main-list witness. ABSA details hold all facet counts.
    theme_counts=[]
    for sign,rank in (("positive",pos),("negative",neg)):
        for r in rank[:5]:
            refs=[e["comment_id"] for e in evidence if e.get("aspect_id")==r["aspect_id"] and e["polarity"]==sign]
            if refs:
                theme_counts.append({"theme":r["label"],"polarity":sign,"count":r[sign+"_count"],
                     "denominator":denominator,"evidence_ids":refs,"source":"full-product clause ABSA"})
    facets=[]
    for r in requested:
        related=expand((r["aspect_id"],),category)
        ids=[e["comment_id"] for e in evidence if e.get("aspect_id") in related and e["comment_id"] in main_ids]
        facets.append({"theme":r["label"],"matched_review_count":r["matched_review_count"],"evidence_ids":ids})
    result={"product_id":batch.product_id,"answer_mode":"extractive" if summary else "insufficient_evidence",
        "answer":summary,"evidence":evidence,"scope":batch.scope,"source":batch.source,"stats":stats,
        "theme_counts":theme_counts,"facet_coverage":facets,"requested_themes":[x["label"] for x in requested],
        "intent":spec.kind,"absa":analysis,"meta":_meta(started,perf_counter()-started,cached)}
    if not summary:result["reason"]=_reason(batch,rows,denominator,spec)
    return result

def try_absa(pid,question,*,source=None,data_dir=None,store=None,product=None,product_title=None,top_k=8,use_cache=True,started=None):
    from dataclasses import replace
    started=perf_counter() if started is None else started
    if product or product_title:
        category=category_for(product,product_title)
        if not parse_intent(question,title=product_title or (product or {}).get("title_fa"),category=category).supported:
            return None
    try:
        s=store if store is not None else resolve_review_store(source=source,data_dir=data_dir)
        batch=s.get(pid)
        if batch.product_id!=pid:raise ReviewDataError("شناسهٔ نظرات با محصول انتخاب‌شده یکسان نیست.")
        if product_title and not batch.title:batch=replace(batch,title=product_title)
        return analyze_batch(batch,question,product=product,top_k=top_k,use_cache=use_cache,started=started)
    except ReviewDataError as exc:
        from src.review_qa import _insufficient
        return _insufficient(pid,str(exc),started=started)
    except (OSError,ValueError,KeyError):
        from src.review_qa import _insufficient
        return _insufficient(pid,"خواندن دادهٔ نظرها ناموفق بود؛ مسیر و ساختار فایل را بررسی کنید.",started=started)

def model_inputs(result):
    a=result["absa"];by_id={r["aspect_id"]:r for r in a["aspects"]}
    pos=[by_id[r["aspect_id"]] for r in a["positive_aspects"]]
    neg=[by_id[r["aspect_id"]] for r in a["negative_aspects"]]
    facts=candidates(pos,neg)
    # Supply exact samples of each fact, limited to one; no other raw reviews.
    for fact in facts:
        r=by_id[fact["aspect_id"]]
        e=r["evidence"][fact["focus"]][0]
        fact["sample"]={"comment_id":e["comment_id"],"quote":e["text"][:180]}
    unknown=[]
    allowed=[x.id for x in active_aspects(a["category"])]
    for row in a["aspects"]:
        for e in row["evidence"]["unknown"][:1]:
            if len(unknown)>=3:break
            # A hypothetical experience is not a candidate for implicit
            # observed sentiment. Keep it unknown even with a remote model.
            if e["method"]=="speculative_or_uncertain" or len(e["text"])>180:continue
            unknown.append({"id":f"U{len(unknown)+1}","aspect_id":row["aspect_id"],"label":row["label"],
                "comment_id":e["comment_id"],"product_id":result["product_id"],"quote":e["text"],"field":e["field"],
                "allowed_aspects":[row["aspect_id"]]})
    for row in a.get("model_review_candidates",[])[:2]:
        unknown.append({**row,"id":f"U{len(unknown)+1}","aspect_id":None,"label":None,
                        "allowed_aspects":allowed})
    return facts,unknown

def generation_value(result):
    a=result.get("absa") or {}
    if a.get("method")=="contextual_target_absa":
        return (True,"contextual_extraction_needed") if a["contextual"]["remote_candidates"] else (False,"simple_question_local_answer_sufficient")
    if not result.get("answer") or not result.get("evidence"):return False,"missing_or_insufficient_evidence"
    if a.get("uncovered_aspects"):return False,"requested_facets_uncovered"
    if a.get("numeric"):return False,"simple_question_local_answer_sufficient"
    if len({e["comment_id"] for e in result["evidence"]})<2:return False,"too_few_distinct_witnesses"
    # Cost-aware: numeric rankings and direct clear one-facet questions
    # are already complete. More complex synthesis and selected ambiguous
    # mentions may benefit from contextual prioritization.
    facts,uncertain=model_inputs(result)
    if (a.get("intent") in ("both","general") or
        (a.get("synthesis") and len(a.get("requested_aspects",[]))>=2) or
        (a.get("intent")=="aspect" and a.get("synthesis") and uncertain)):
        return bool(facts or uncertain),"absa_contextual_synthesis"
    return False,"simple_question_local_answer_sufficient"

def apply_plan(result,plan):
    from copy import deepcopy
    candidates_,uncertain=model_inputs(result)
    selected,observations=validate_plan(plan,candidates_,uncertain)
    updated=deepcopy(result);analysis=updated["absa"]
    analysis["uncertain_model_observations"]=observations
    summary=render(analysis,selected)
    if summary is None:raise ValueError("Empty ABSA summary")
    analysis["summary"]=summary;analysis["summary_method"]="validated_llm_prioritization"
    updated["answer"]=summary
    updated["answer_mode"]="grounded"
    updated["meta"].update(generation_mode="llm",citation_check="validated facet IDs and exact uncertain spans; suggested polarity not counted")
    return updated

def optional_summary(result,question,*,llm=None,use_cache=True):
    """Standalone RAG opt-in uses the same Professional budget/policy.

    The graph path supplies its own shared RequestBudget and calls the ABSA
    model service directly instead of allocating another budget.
    """
    from bonus.smart_policy import RequestBudget,BoundedClient,configured_models,OUTPUT_LIMITS
    from phase4_llm.llm_client import LLMClient,is_configured_key
    from phase4_llm.absa_service import ABSASummaryService
    import os
    value,why=generation_value(result)
    if not value:
        result["meta"]["llm_policy"]=why
        # Explicit model request resolved locally by the policy, including
        # when no key exists. This is not a failed hallucination check.
        result["meta"]["fallback_reason"]=why
        return result
    budget=None
    try:
        from dotenv import load_dotenv
        from src.config import ROOT
        load_dotenv(ROOT/".env",override=False)
    except ImportError:pass
    try:
        models=configured_models()
        budget=RequestBudget(authorized=True,available=llm is not None or is_configured_key(os.getenv("QBC13_API_KEY")),
                             models=models,simulated=llm is not None)
        choice=budget.choose("qa",value=True,evidence=True)
        result["meta"]["llm_policy"]=choice.reason
        if choice.mode!="llm":
            result["meta"]["fallback_reason"]=choice.reason
            result["meta"].update(budget.totals())
            return result
        transport=llm or LLMClient(model=models["qa"],max_retries=1,max_tokens=OUTPUT_LIMITS["qa"],timeout=25)
        client=BoundedClient("qa",budget,transport)
        response=ABSASummaryService(client,use_cache=use_cache).answer(question,result)
        result["meta"].update(response["meta"])
        if response.get("plan") is None:
            result["meta"]["fallback_reason"]="absa_model_validation_failed"
        else:
            result=apply_plan(result,response["plan"])
    except Exception as exc:
        result["meta"]["fallback_reason"]=type(exc).__name__
    if budget is not None:result["meta"].update(budget.totals())
    return result
