"""Hybrid target-aware extraction. One product only, all available reviews.

Lexical candidates + a trained target-conditioned Transformer; independently
guard referent scope. Disagreement and implicit aspects go to a small
consented LLM batch, never to fabricated whole-product counts.
"""
from __future__ import annotations
from collections import Counter,OrderedDict
from dataclasses import dataclass
from copy import deepcopy
import hashlib,json,re
from threading import RLock
from time import perf_counter

from .schemas import Mention
from .taxonomy import active_aspects,aspect_hits,category_for,norm,BY_ID,expand
from .extractor import clauses
from .sentiment import resolve_polarities,_SPECULATION,generic_cues
from .target_scope import scope_chunks,facet_scope,comparative_risk,overall_comparison
from .context_model import load_model,model_signature,tokenize
from .aggregator import aggregate
from .intent import parse_intent
from src.task2_review_store import FIELDS,unique_product_reviews,resolve_review_store,ReviewDataError,SQLiteReviewStore
from src.task2_evidence_selector import useful

_POLICY="contextual-target-v2-aspect-relevance"
_LOCK=RLock()
_CACHE=OrderedDict()
_CAPACITY=8
_MAX_REMOTE=2
_NEUTRAL=re.compile(r"معمولی|متوسط|نه\s+خوب|نه\s+بد|نه\s+عالی|نمی\s*دانم|نمیدونم|نمی دونم")
_COMPARE_UNKNOWN=re.compile(r"(?:بهتر|بدتر|نسبت به|قبلا|مارک های|برند های)")

@dataclass(frozen=True)
class Candidate:
    comment_id:int
    field:str
    quote:str
    aspect_id:str|None
    local:tuple
    before:str
    after:str
    target:str
    forced_sign:str|None
    reason:str
    suggested_aspect:str|None=None

@dataclass
class ContextualWork:
    batch:object
    product:dict
    question:str
    rows:dict
    category:str
    mentions:tuple
    candidates:tuple
    unresolved:tuple
    overall:tuple
    excluded:tuple
    statistics:dict
    denominator:int
    cache_hit:bool
    started:float
    top_k:int
    use_cache:bool

def _literal_unit(raw,quote,cid,field,aid,local,target,forced,reason):
    # Exact source text is the only quote allowed. Full surrounding context is
    # passed to the local encoder; never copied into an unsupported claim.
    at=raw.find(quote)
    if at<0:return None
    return Candidate(cid,field,quote,aid,tuple(local),raw[max(0,at-380):at],
                     raw[at+len(quote):at+len(quote)+380],target,forced,reason)

def _candidate_scan(rows,category,product):
    candidates=[];unmapped=[];overall=[];excluded=[]
    for cid,row in rows.items():
        seen=set()
        for field in FIELDS:
            raw=row.get(field)
            if not useful(raw):continue
            for chunk in scope_chunks(raw,product):
                for quote in clauses(chunk.text,field,category):
                    if not useful(quote):continue
                    text=norm(quote)
                    hits=aspect_hits(text,category)
                    pol=resolve_polarities(text,hits,field)
                    # Detect price comparisons with a comparative predicate
                    # even when the focal clause has no keyword alias.
                    target,forced,reason=facet_scope(text,category,"price",chunk.target)
                    if forced and "price" not in pol:pol["price"]=[(forced,"target_scope_comparison")]
                    sign=overall_comparison(text,category) if chunk.target=="selected" else None
                    if sign and not _SPECULATION.search(text):
                        overall.append({"product_id":row["product_id"],"comment_id":cid,
                                        "field":field,"quote":quote,"polarity":sign,"target":"selected"})
                    if not pol and field=="body_raw" and chunk.target=="selected" and 20<=len(quote)<=220 and not sign and not _SPECULATION.search(text):
                        unit=_literal_unit(raw,quote,cid,field,None,(),chunk.target,None,"unmapped_context")
                        if unit:unmapped.append(unit)
                    for aid,l in pol.items():
                        t,f,r=facet_scope(text,category,aid,chunk.target)
                        key=(cid,field,quote,aid)
                        if key in seen:continue
                        seen.add(key)
                        unit=_literal_unit(raw,quote,cid,field,aid,l,t,f,r)
                        if unit:candidates.append(unit)
    return candidates,unmapped,overall,excluded

def _clear_polarity(unit):
    return {x[0] for x in unit.local if x[0] in ("positive","negative")}

def _predict(model,units):
    if not model or not units:return [None]*len(units)
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2):
            return model.predict([(u.aspect_id,u.quote,u.before,u.after,u.field) for u in units])
    except Exception:
        # An unavailable/incompatible trained model must not be called a
        # successful semantic pass. Keep guarded fallback and disclose.
        return [None]*len(units)

def _local_decision(unit,prediction,model):
    """Returns (signs, method, unresolved reason). High model confidence is
    calibrated on generated data only and cannot override a hard scope guard.
    """
    text=norm(unit.quote)
    if unit.target in ("other","absent"):return (),None,None
    if _SPECULATION.search(text):
        return ("unknown",),"speculative_or_uncertain",None
    if unit.target=="uncertain":return (),None,"unclear_target"
    if unit.forced_sign:return (unit.forced_sign,),"target_scope_comparison",None
    if _NEUTRAL.search(text) and not _clear_polarity(unit):
        return ("unknown",),"no_clear_aspect_polarity",None
    local=_clear_polarity(unit)
    # Truncated focus is unsuitable for semantic override.
    trusted=bool(prediction and model and prediction.confidence>=model.threshold
                 and prediction.margin>=.22 and len(tokenize(unit.quote))<=43)
    risk=comparative_risk(text)
    if risk and unit.reason=="current_review" and not local:
        # A model can confirm a current aspect, but comparative ambiguity
        # alone never creates a product-specific fact.
        return ("unknown",),"no_clear_aspect_polarity","comparative_ambiguity"
    if trusted:
        label=prediction.label
        if label in ("positive","negative"):
            if label in local:
                # Preserve a genuine mixed local assertion.
                return tuple(sorted(local)),"transformer_confirmed",None
            if local:
                # Disagreement: do not replace a clear statement with an
                # unverified generated guess. Route this local conflict.
                if risk:return ("unknown",),"no_clear_aspect_polarity","local_transformer_disagreement"
                return tuple(sorted(local)),"lexical_context_fallback","local_transformer_disagreement"
            # Neural-only proposals were not accurate enough on real
            # diagnostic reviews. Promote only when a separate, unambiguous
            # current-predicate assertion supports the same target and sign.
            # Otherwise they become extraction candidates for the LLM.
            if unit.aspect_id=="price" and label=="positive" and not risk and re.search(
                    r"(?<!\w)ارزش خرید(?:ش)?\s+(?:داره|دارد|داشت)(?!\w)",text):
                return (label,),"transformer_contextual",None
            return ("unknown",),"no_clear_aspect_polarity","neural_only_unverified"
        if label=="other" and risk:
            return (),None,"transformer_target_disagreement"
        if label in ("absent","unknown") and local and risk:
            return ("unknown",),"no_clear_aspect_polarity","local_transformer_disagreement"
    if risk and unit.reason=="current_review" and _COMPARE_UNKNOWN.search(text):
        # If the comparison cannot be resolved and there is no explicit
        # first-person/current possessive assertion, abstain.
        if not re.search(r"(?<!\w)(?:این\s*(?:محصول|یکی|مدل|کالا)|قیمتش|کیفیتش|جنسش|دوختش|رنگش|باتریش)(?!\w)",text):
            return ("unknown",),"no_clear_aspect_polarity","comparative_ambiguity"
    if local:
        method="structured_field_hint" if all(x[1]=="structured_field_hint" for x in unit.local if x[0] in local) else "lexical_context_fallback"
        return tuple(sorted(local)),method,None
    return ("unknown",),"no_clear_aspect_polarity","unresolved_polarity"

def _scan(batch,rows,category,product,use_cache):
    model=load_model()
    sig=model_signature()
    fingerprint=hashlib.sha256(json.dumps([_POLICY,sig,model.digest if model else None,category,product.get("brand"),batch.product_id,batch.source,
                                  [rows[cid] for cid in sorted(rows)]],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    if use_cache:
        with _LOCK:
            if fingerprint in _CACHE:
                value=_CACHE.pop(fingerprint);_CACHE[fingerprint]=value
                return value,True
    candidates,unmapped,overall,excluded=_candidate_scan(rows,category,product)
    predictions=_predict(model,candidates)
    stats=Counter()
    stats["local_candidate_count"]=len(candidates)
    stats["transformer_evaluated"]=sum(p is not None for p in predictions)
    stats["unmapped_clauses"]=len(unmapped)
    mentions=[];unresolved=[]
    for unit,pred in zip(candidates,predictions):
        signs,method,reason=_local_decision(unit,pred,model)
        if not signs and unit.target=="other":
            stats["excluded_other_target"]+=1
            if len(excluded)<10:
                excluded.append({"product_id":batch.product_id,"comment_id":unit.comment_id,"field":unit.field,
                                 "quote":unit.quote,"aspect_id":unit.aspect_id,"reason":unit.reason,"target":"other"})
        if reason:unresolved.append((unit,reason,pred))
        if method:stats[method]+=1
        for sign in signs:
            mentions.append(Mention(batch.product_id,unit.comment_id,unit.aspect_id,sign,unit.field,unit.quote,method,
                                    "selected",round(pred.confidence,6) if pred else None,pred.label if pred else None))
    # Reserve a bounded subset of completely unmapped reviews for semantic
    # extraction; the classifier can suggest an aspect for ranking but not
    # assert an implicit feature without independently inspected evidence.
    from dataclasses import replace
    # Use the learned model to propose a likely aspect for a few implicit
    # texts even without a lexical candidate. It only prioritizes remote
    # review; no autonomous implicit count from weakly supervised weights.
    implicit=sorted(unmapped,key=lambda u:(-min(len(u.quote),180),u.comment_id))[:4]
    eligible=[a.id for a in active_aspects(category)]
    proposed={}
    if implicit and eligible and model:
        pairs=[replace(u,aspect_id=aid) for u in implicit for aid in eligible]
        pred=_predict(model,pairs)
        stats["transformer_implicit_evaluated"]=sum(x is not None for x in pred)
        for i,u in enumerate(implicit):
            scored=[(p.confidence,aid,p) for aid,p in zip(eligible,pred[i*len(eligible):(i+1)*len(eligible)])
                    if p and p.label in ("positive","negative") and p.confidence>=model.threshold
                    and (aid!="freshness" or facet_scope(u.quote,category,aid,u.target)[0]!="absent")]
            if scored:
                conf,aid,p=max(scored,key=lambda x:(x[0],x[1]))
                proposed[(u.comment_id,u.field,u.quote)]=(replace(u,suggested_aspect=aid),p)
    for u in unmapped:
        q,p=proposed.get((u.comment_id,u.field,u.quote),(u,None))
        unresolved.append((q,"unmapped_context",p))
    denominator=sum(any(useful(row.get(f)) for f in FIELDS) for row in rows.values())
    stats["transformer_available"]=bool(model and (not candidates or stats["transformer_evaluated"]==len(candidates)))
    info=dict(stats)
    info.update(model_kind=model.meta["model_kind"] if model else None,
                model_fingerprint=model.digest if model else None,threshold=model.threshold if model else None,
                llm_reviewed_units=0,llm_counted_mentions=0,remote_status="not_requested")
    value=(tuple(mentions),tuple(candidates),tuple(unresolved),tuple(overall),tuple(excluded),info,denominator)
    if use_cache and len(rows)<=5000 and len(candidates)<=20000:
        with _LOCK:
            _CACHE[fingerprint]=value
            while len(_CACHE)>_CAPACITY:_CACHE.popitem(last=False)
    return value,False

def _remote_candidates(work):
    spec=parse_intent(work.question,title=work.batch.title or work.product.get("title_fa"),category=work.category)
    target=expand(spec.aspects,work.category) if spec.aspects else None
    priority={"unclear_target":0,"comparative_ambiguity":1,"transformer_target_disagreement":1,
              "local_transformer_disagreement":2,"neural_only_unverified":3,"unmapped_context":4,"unresolved_polarity":5}
    ranked=sorted(work.unresolved,key=lambda t:(0 if target and t[0].aspect_id in target else 1,
                  priority.get(t[1],6),0 if t[0].suggested_aspect else 1,-min(180,len(t[0].quote)),t[0].comment_id))
    out=[];seen=set()
    eligible=[a.id for a in active_aspects(work.category)]
    for u,reason,pred in ranked:
        if u.comment_id in seen or not 8<=len(u.quote)<=240 or _SPECULATION.search(norm(u.quote)):continue
        if target and u.aspect_id not in target and u.aspect_id is not None:continue
        allowed=[u.aspect_id] if u.aspect_id is not None else [a for a in eligible if not target or a in target]
        allowed=[a for a in allowed if a!="freshness" or facet_scope(u.quote,work.category,a,"selected")[0]!="absent"]
        if not allowed:continue
        out.append({"id":f"C{len(out)+1}","product_id":work.batch.product_id,"comment_id":u.comment_id,
                    "field":u.field,"focus":u.quote,"before":u.before[-110:],"after":u.after[:110],
                    "allowed_aspects":allowed,"aspect_id":u.aspect_id,"reason":reason,
                    "local_signs":sorted(_clear_polarity(u)),"model_label":pred.label if pred else None,
                    "model_suggested_aspect":u.suggested_aspect})
        seen.add(u.comment_id)
        if len(out)>=_MAX_REMOTE:break
    return out

def render_work(work,mentions=None,remote_info=None):
    from .service import analyze_batch
    chosen=work.mentions if mentions is None else mentions
    index=aggregate(work.rows,chosen,work.batch.product_id,work.denominator,work.category)
    result=analyze_batch(work.batch,work.question,product=work.product,top_k=work.top_k,
                         use_cache=work.use_cache,started=work.started,
                         prepared_index=(index,work.denominator,work.cache_hit))
    if result is None:return None
    stats={**work.statistics,**(remote_info or {})}
    stats["unresolved_units"]=len(work.unresolved)
    stats["remote_candidates"]=len(_remote_candidates(work))
    stats["overall_comparison_count"]=len({x["comment_id"] for x in work.overall})
    result["absa"]["method"]="contextual_target_absa"
    result["absa"]["contextual"]=stats
    result["absa"]["overall_comparisons"]=list(work.overall[:6])
    result["absa"]["excluded_other_target_examples"]=list(work.excluded)
    result["meta"]["analysis_method"]="contextual_absa"
    result["meta"]["contextual_model"]=stats["model_kind"]
    result["meta"]["contextual_remote_candidates"]=stats["remote_candidates"]
    # Current product can have positive general comparison even when no
    # particular facet is explicitly asserted. Keep it outside frequency.
    if work.overall and not result.get("answer"):
        count=len({x["comment_id"] for x in work.overall if x["polarity"]=="positive"})
        negative=len({x["comment_id"] for x in work.overall if x["polarity"]=="negative"})
        result["absa"]["overall_note"]=f"در مقایسهٔ کلی {count} نظر مثبت و {negative} نظر منفی شناسایی شد؛ به ویژگی مشخصی نسبت داده نشده است."
    return result

def prepare_work(batch,question,*,product=None,top_k=8,use_cache=True,started=None):
    started=perf_counter() if started is None else started
    product=dict(product or {})
    category=category_for(product,batch.title)
    if not parse_intent(question,title=batch.title or product.get("title_fa"),category=category).supported:return None,None
    rows={r["comment_id"]:r for r in unique_product_reviews(batch.reviews,batch.product_id)}
    value,cached=_scan(batch,rows,category,product,use_cache)
    mentions,candidates,unresolved,overall,excluded,stats,n=value
    work=ContextualWork(batch,product,question,rows,category,mentions,candidates,unresolved,overall,excluded,
                        stats,n,cached,started,top_k,use_cache)
    return render_work(work),work

def try_contextual(pid,question,*,source=None,data_dir=None,store=None,product=None,product_title=None,top_k=8,use_cache=True,started=None):
    from dataclasses import replace
    from src.review_qa import _insufficient
    started=perf_counter() if started is None else started
    try:
        store=store if store is not None else resolve_review_store(source=source,data_dir=data_dir)
        batch=store.get(pid)
        if batch.product_id!=pid:raise ReviewDataError("شناسهٔ نظرات با محصول انتخاب‌شده یکسان نیست.")
        if product_title and not batch.title:batch=replace(batch,title=product_title)
        if product is None and isinstance(store,SQLiteReviewStore):
            # SQLite-backed standalone API callers also need the selected
            # product's brand metadata; use that store's own catalog.
            try:
                import sqlite3
                product=store.catalog.get_products([pid]).get(pid)
            except (OSError,ValueError,KeyError,AttributeError,sqlite3.Error):pass
        return prepare_work(batch,question,product=product,top_k=top_k,use_cache=use_cache,started=started)
    except ReviewDataError as exc:return _insufficient(pid,str(exc),started=started),None
    except (OSError,ValueError,KeyError):return _insufficient(pid,"خواندن داده یا مدل تحلیل زمینه‌ای ناموفق بود؛ ورودی‌ها را بررسی کنید.",started=started),None


def apply_contextual_plan(work,plan):
    from .validator import validate_contextual_plan
    candidates=_remote_candidates(work)
    verified=validate_contextual_plan(plan,candidates,work.rows,work.batch.product_id,work.category)
    mentions=list(work.mentions); added=removed=0; reviewed=[]
    for c,d in verified:
        # Replace only the exact disputed unit. Never remove separate,
        # genuine contrasting evidence for the same review/aspect.
        old_len=len(mentions)
        mentions=[m for m in mentions if not (m.comment_id==c["comment_id"] and
                 m.field==c["field"] and m.quote==c["focus"] and m.aspect_id==c["aspect_id"])]
        removed+=old_len-len(mentions)
        if d["target"]=="selected" and d["aspect_id"] is not None:
            quote=d["quote"] or c["focus"]
            mentions.append(Mention(work.batch.product_id,c["comment_id"],d["aspect_id"],d["polarity"],
                                    c["field"],quote,"llm_contextual_extraction","selected"))
            if d["polarity"]!="unknown":added+=1
        reviewed.append({"comment_id":c["comment_id"],"field":c["field"],"aspect_id":d["aspect_id"],
                         "quote":d["quote"],"target":d["target"],"polarity":d["polarity"]})
    outcome=render_work(work,tuple(mentions),{"llm_reviewed_units":len(verified),
                  "llm_counted_mentions":added,"llm_removed_local_mentions":removed,
                  "remote_status":"validated_extraction","llm_decisions":reviewed})
    outcome["meta"].update(citation_check="product/field/exact spans/allowed facets and explicit referent guards; semantic quality is not guaranteed",
                           generation_mode="llm")
    if outcome.get("answer"):outcome["answer_mode"]="grounded"
    return outcome

def optional_contextual(result,work,*,llm=None,use_cache=True):
    """Standalone consent path. LLM is for disputed extraction, not summaries."""
    import os
    from bonus.smart_policy import RequestBudget,BoundedClient,configured_models,OUTPUT_LIMITS
    from phase4_llm.llm_client import LLMClient,is_configured_key
    from phase4_llm.contextual_absa_service import ContextualExtractionService
    candidates=_remote_candidates(work)
    if not candidates:
        result["meta"].update(llm_policy="simple_question_local_answer_sufficient",fallback_reason="simple_question_local_answer_sufficient")
        return result
    budget=None
    try:
        from dotenv import load_dotenv
        from src.config import ROOT
        load_dotenv(ROOT/".env",override=False)
        models=configured_models()
        budget=RequestBudget(authorized=True,available=llm is not None or is_configured_key(os.getenv("QBC13_API_KEY")),
                             models=models,simulated=llm is not None)
        choice=budget.choose("qa",value=True,evidence=True)
        result["meta"]["llm_policy"]=choice.reason
        if choice.mode!="llm":
            result["absa"]["contextual"]["remote_status"]=choice.reason
            result["meta"].update(fallback_reason=choice.reason,**budget.totals())
            return result
        transport=llm or LLMClient(model=models["qa"],max_retries=1,max_tokens=OUTPUT_LIMITS["qa"],timeout=25)
        response=ContextualExtractionService(BoundedClient("qa",budget,transport),use_cache=use_cache).extract(work)
        result["meta"].update(response["meta"])
        if response.get("plan") is None:
            result["meta"]["fallback_reason"]="contextual_extraction_validation_failed"
            result["absa"]["contextual"]["remote_status"]="fallback"
        else:
            result=apply_contextual_plan(work,response["plan"])
            result["meta"].update(response["meta"],llm_policy=choice.reason)
    except Exception as exc:
        result["meta"]["fallback_reason"]=type(exc).__name__
        result["absa"]["contextual"]["remote_status"]="fallback"
    if budget is not None:result["meta"].update(budget.totals())
    return result
