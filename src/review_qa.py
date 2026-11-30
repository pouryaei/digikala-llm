"""Task 2 review question answering, ready for the existing Streamlit contract.

Example: from src.review_qa import ask_reviews
         ask_reviews(product_id=10133811, query="ایرادهای پرتکرار چیست؟")
"""
from __future__ import annotations

import os
from time import perf_counter
from .task2_review_store import ReviewDataError, identifier, resolve_review_store
from .task2_evidence_selector import EvidenceSelector, Selection


def _stats(s: Selection):
    return {
        "total_reviews": s.total_reviews, "text_review_count": s.text_review_count,
        "relevant_review_count": s.relevant_review_count, "valid_label_count": s.valid_label_count,
        "recommended_count": s.recommended_count, "not_recommended_count": s.not_recommended_count,
        "no_idea_count": s.no_idea_count,
        "recommendation_rate": s.recommended_count / s.valid_label_count if s.valid_label_count else None,
        "complete_for_product": s.complete_for_product,
    }


def _format_number(n): return f"{int(n):,}"


def _citation(ids): return "، ".join(f"نظر {i}" for i in ids)


def _extractive_answer(s, *, include_quotes=True):
    total = _format_number(s.total_reviews)
    relevant = _format_number(s.relevant_review_count)
    paragraphs = [f"در دادهٔ واقعیِ در دسترس برای این محصول، {total} نظر ثبت شده است."]
    if not s.complete_for_product:
        paragraphs.append("آمار زیر فقط دربارهٔ دادهٔ بارگذاری‌شده است و نمایندهٔ همهٔ نظرات محصول نیست.")
    if s.intent == "value":
        if s.valid_label_count:
            ratio = s.recommended_count / s.valid_label_count
            paragraphs.append(f"از {s.valid_label_count:,} نظر دارای برچسب معتبر، {s.recommended_count:,} مورد خرید را پیشنهاد کرده‌اند ({ratio:.1%})، {s.not_recommended_count:,} مورد پیشنهاد نکرده‌اند و {s.no_idea_count:,} مورد نظر مشخصی ثبت نکرده‌اند.")
            if ratio > .5:
                paragraphs.append("در میان نظرهای دارای برچسب، اکثریت خرید را پیشنهاد کرده‌اند.")
            paragraphs.append("این درصد یکی از نشانه‌های تجربهٔ کاربران است؛ ارزش خرید قطعی به نیاز و قیمت فعلی شما نیز بستگی دارد.")
        else:
            paragraphs.append("برچسب معتبری برای محاسبهٔ نرخ پیشنهاد خرید موجود نیست. فقط می‌توان به تجربه‌های متنی زیر رجوع کرد.")
    elif s.intent in ("positive", "negative") and s.theme_counts:
        denom = s.text_review_count
        polarity_label = "مثبت" if s.intent == "positive" else "منفی"
        paragraphs.append(f"در {denom:,} نظر دارای متن، موضوع‌های {polarity_label} زیر با قواعد مشخص روی فیلدهای مزایا/معایب و جمله‌های دارای نشانهٔ روشنِ رضایت یا نارضایتی شناسایی شدند:")
        for t in s.theme_counts:
            paragraphs.append(f"• {t['theme']}: {t['count']:,} نظر از {t['denominator']:,} ({_citation(t['evidence_ids'])}؛ نمونهٔ شاهد).")
        paragraphs.append("هر نظر در هر موضوع یک‌بار شمرده می‌شود. این شمارش فقط اشاره‌های صریحی را پوشش می‌دهد که قواعد شناسایی کرده‌اند.")
    elif s.intent in ("positive", "negative"):
        paragraphs.append(f"{relevant} نظر با نشانه‌های متنی مرتبط بازیابی شد. برای رتبه‌بندی قطعیِ فراوانی ویژگی‌ها شواهد صریح کافی نداریم؛ نمونه‌های واقعی زیر را ببینید.")
    else:
        topics = "، ".join(s.requested_themes)
        if topics:
            paragraphs.append(f"{relevant} نظر با شواهد مرتبط پیدا شد. نتیجهٔ بررسی موضوع‌های پرسش:")
            for facet in s.facet_coverage:
                theme = facet["theme"]
                if not facet["evidence_ids"]:
                    paragraphs.append(f"• {theme}: شاهد صریح کافی برای این بخش از سؤال در شواهد انتخاب‌شده پیدا نشد.")
                    continue
                paragraphs.append(f"• {theme}: در {facet['matched_review_count']:,} نظر نشانهٔ مرتبط پیدا شد ({_citation(facet['evidence_ids'])}).")
                for t in s.theme_counts:
                    if t["theme"] == theme:
                        kind = "مثبت" if t["polarity"] == "positive" else "منفی"
                        paragraphs.append(f"  نشانهٔ روشن {kind} در {t['count']:,} نظر از {t['denominator']:,} نظر دارای متن ({_citation(t['evidence_ids'])}).")
            if s.theme_counts:
                paragraphs.append("این شمارش قاعده‌محور است و همهٔ معنای ضمنی نظرها را پوشش نمی‌دهد.")
        else:
            paragraphs.append(f"{relevant} نظر دارای متن مرتبط پیدا شد. چند تجربهٔ واقعی کاربران:")
    # The first quotations are deliberately the real contiguous excerpts; the
    # UI also exposes the remaining evidence and comment/product identifiers.
    for e in s.evidence[:min(4, len(s.evidence))] if include_quotes else []:
        quote = e["text"].strip()
        if len(quote) > 230: quote = quote[:230].rstrip()
        paragraphs.append(f"• «{quote}» ({_citation([e['comment_id']])})")
    polarities = {e.get("polarity") for e in s.evidence}
    statuses = {e.get("recommendation_status") for e in s.evidence}
    if "mixed" in polarities or {"positive", "negative"} <= polarities or {"recommended", "not_recommended"} <= statuses:
        paragraphs.append("تجربه‌ها یکسان نیستند؛ نمونه‌های مثبت و منفی یا نظرهای ترکیبی را جداگانه بررسی کنید.")
    if s.relevant_review_count <= 2:
        paragraphs.append("تعداد شواهد مرتبط کم است؛ این چند تجربه برای تعمیم به همهٔ خریداران کافی نیست.")
    return "\n".join(paragraphs)


def _safe_model_points(response, evidence):
    """Only render model points whose references and exact quote are in retrieved text.

    This is a structural check, not a claim of automatic semantic faithfulness.
    Uncited summary/inference are deliberately never displayed as facts.
    """
    from .phase4_llm.response_schema import ProductAnswer
    from .phase4_llm.citation_validator import validate_citations
    answer = ProductAnswer.model_validate(response["answer"])
    if response["meta"].get("citation_warning") or answer.insufficient_evidence:
        return []
    if not validate_citations(answer, evidence, require_quotes=True)["is_valid"]:
        return []
    result = []
    for label, points in (("نکتهٔ مثبت", answer.positive_points), ("نکتهٔ منفی", answer.negative_points), ("مشاهده", answer.observations)):
        for point in points:
            # Do not expose generated quotes that exceed the input or unsupported IDs.
            result.append(f"• {label}: {point.point.strip()} ({_citation(point.comment_ids)}؛ شاهد: «{point.quote.strip()}»)")
    return result[:6]


def _insufficient(product_id, reason, *, scope="unavailable", stats=None, started=None):
    return {"product_id": product_id, "answer_mode": "insufficient_evidence", "answer": None,
            "reason": reason, "evidence": [], "scope": scope, "stats": stats or {},
            "meta": {"generation_mode": "none", "api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                     "usage_known": True, "total_seconds": round(perf_counter()-started, 6) if started is not None else 0.0}}


def retrieve_review_selection(pid, query, *, source=None, data_dir=None, store=None, top_k=8, product_title=None, started=None):
    """Load and select witnesses once; use the existing typed failure response."""
    try:
        store = store if store is not None else resolve_review_store(source=source, data_dir=data_dir)
        selector = EvidenceSelector(store, top_k=top_k)
        batch = store.get(pid)
        if product_title and not batch.title:
            from dataclasses import replace
            batch = replace(batch, title=product_title)
        if batch.product_id != pid:
            raise ReviewDataError("شناسهٔ نظرات با محصول انتخاب‌شده یکسان نیست.")
        return selector.select_batch(query, batch), None
    except ReviewDataError as exc:
        return None, _insufficient(pid, str(exc), started=started)
    except (OSError, ValueError, KeyError):
        return None, _insufficient(pid, "خواندن دادهٔ نظرها ناموفق بود؛ مسیر و ساختار فایل را بررسی کن.", started=started)


def build_extractive_review(pid, selection, *, started, retrieval_seconds, include_quotes=True):
    """Build the existing response contract from an already-computed selection."""
    retrieval_time = retrieval_seconds
    stats = _stats(selection)
    if selection.insufficient:
        result = _insufficient(pid, selection.reason, scope=selection.scope, stats=stats, started=started)
        result["meta"]["retrieval_seconds"] = round(retrieval_time, 6)
        return result
    evidence = selection.evidence
    answer = _extractive_answer(selection, include_quotes=include_quotes)
    meta = {"generation_mode": "extractive", "retrieval_seconds": round(retrieval_time, 6),
            "api_calls": 0, "api_attempts": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "usage_known": True, "cached": False, "citation_check": "exact source excerpts and product-scoped IDs"}
    meta["total_seconds"] = round(perf_counter()-started, 6)
    return {"product_id": pid, "answer_mode": "extractive", "answer": answer, "evidence": evidence,
            "scope": selection.scope, "source": selection.source, "stats": stats,
            "theme_counts": selection.theme_counts, "facet_coverage": selection.facet_coverage, "intent": selection.intent, "requested_themes": selection.requested_themes,
            "meta": meta}


def ask_reviews(product_id, query, *, source=None, data_dir=None, store=None, generation_mode=None, llm=None, top_k=8, use_cache=True, product_title=None, product=None, analysis_mode="legacy"):
    started = perf_counter()
    pid = identifier(product_id)
    if not isinstance(query, str) or not query.strip() or len(query.strip()) > 1000:
        raise ValueError("سؤال باید متن غیرخالی و حداکثر ۱۰۰۰ کاراکتر باشد.")
    query = query.strip()
    mode = (generation_mode or os.environ.get("QBC13_REVIEW_GENERATION_MODE", "extractive")).lower().strip()
    if mode not in {"extractive", "llm"}: raise ValueError("generation_mode must be extractive or llm")
    if analysis_mode not in {"contextual", "absa", "legacy"}:
        raise ValueError("analysis_mode must be contextual, absa or legacy")
    if analysis_mode == "contextual":
        from .absa.contextual import try_contextual,optional_contextual
        result,work=try_contextual(pid,query,source=source,data_dir=data_dir,store=store,
                    product=product,product_title=product_title,top_k=top_k,use_cache=use_cache,started=started)
        if result is not None:
            if work is not None and (mode=="llm" or llm is not None):
                result=optional_contextual(result,work,llm=llm,use_cache=use_cache)
            result["meta"]["total_seconds"]=round(perf_counter()-started,6)
            return result
        mode,llm="extractive",None
    if analysis_mode == "absa":
        from .absa.service import try_absa, optional_summary
        result = try_absa(pid, query, source=source, data_dir=data_dir, store=store,
                          product=product, product_title=product_title, top_k=top_k,
                          use_cache=use_cache, started=started)
        if result is not None:
            if "absa" in result and result.get("answer") and (mode == "llm" or llm is not None):
                result = optional_summary(result, query, llm=llm, use_cache=use_cache)
            result["meta"]["total_seconds"] = round(perf_counter()-started, 6)
            return result
        # Pure recommendation statistics and unsupported free-text questions
        # keep the old local retrieval. An API call for a legacy question
        # requires selecting analysis_mode="legacy" explicitly.
        mode, llm = "extractive", None
    selection, failure = retrieve_review_selection(pid, query, source=source, data_dir=data_dir, store=store,
                                                   top_k=top_k, product_title=product_title, started=started)
    if failure is not None:
        return failure
    answer = build_extractive_review(pid, selection, started=started, retrieval_seconds=perf_counter()-started,
                                     include_quotes=analysis_mode=="legacy")
    if answer["answer"] is None:
        return answer
    if mode == "llm" or llm is not None:
        evidence, meta = answer["evidence"], answer["meta"]
        try:
            from .phase4_llm.service import LLMService
            result = LLMService(llm=llm, require_quotes=True, use_cache=use_cache).answer(query, evidence)
            gen_meta = result["meta"]
            meta.update({"api_calls": gen_meta.get("calls", 0), "api_attempts": gen_meta.get("api_attempts", 0),
                         "prompt_tokens": gen_meta.get("prompt_tokens", 0), "completion_tokens": gen_meta.get("completion_tokens", 0),
                         "usage_known": gen_meta.get("usage_known", False), "model_seconds": gen_meta.get("latency", 0),
                         "cached": gen_meta.get("cached", False), "model": gen_meta.get("model")})
            points = _safe_model_points(result, evidence)
            if points:
                answer["answer"] += "\n\nجمع‌بندی مدل زبانی از همین شواهد (استنتاج محدود):\n" + "\n".join(points)
                answer["answer_mode"] = "grounded"
                meta["generation_mode"] = "llm"
                meta["citation_check"] = "verified retrieved IDs and verbatim model quotes; semantic assessment remains separate"
            else:
                meta["fallback_reason"] = "LLM did not return supported points with valid quotes"
        except Exception as exc:
            # Initialization failure (no SDK/key) or validation failure: retain
            # the already verified deterministic answer; do not expose secrets.
            meta["fallback_reason"] = type(exc).__name__
    answer["meta"]["total_seconds"] = round(perf_counter()-started, 6)
    return answer
