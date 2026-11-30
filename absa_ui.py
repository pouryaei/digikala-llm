"""Shared presentation for the analytical RAG tab and Professional graph.

Keep the blue answer card concise; verified excerpts and details appear in
their own section. This module does not calculate or infer any statistics.
"""
from __future__ import annotations
from html import escape
import streamlit as st
import pandas as pd

_SIGN={"positive":"مثبت","negative":"منفی","unknown":"نامشخص"}

def _ordered(analysis):
    rows=analysis["aspects"]
    sign=analysis["polarity_filter"]
    if sign:
        present=[r for r in rows if r[sign+"_count"]]
        return sorted(present or rows,key=lambda r:(-r[sign+"_count"],-r["mentioned_count"],r["aspect_id"]))
    return sorted(rows,key=lambda r:(-max(r["positive_count"],r["negative_count"]),-r["mentioned_count"],r["aspect_id"]))

def _card(e,label,sign):
    cid=escape(str(e["comment_id"]));pid=escape(str(e["product_id"]))
    method={"transformer_confirmed":"Transformer","transformer_contextual":"Transformer","target_scope_comparison":"کنترل هدف",
            "llm_contextual_extraction":"LLM","lexical_context_fallback":"قواعد محلی"}.get(e.get("method"))
    extra=f'<span class="meta-chip">{escape(method)}</span>' if method else ""
    return (f'<figure class="review-card"><figcaption class="meta-list">'
            f'<span class="meta-chip">{escape(label)} · {escape(_SIGN[sign])}</span>'
            f'<span class="meta-chip id-chip">نظر <bdi dir="ltr">{cid}</bdi></span>'
            f'<span class="meta-chip">محصول <bdi dir="ltr">{pid}</bdi></span>{extra}'
            f'</figcaption><blockquote>{escape(e["text"])}</blockquote></figure>')

def render_absa_details(result):
    a=result.get("absa")
    if not a:return False
    meta=result.get("meta",{})
    context=a.get("contextual")
    mode="اولویت‌بندی معتبر مدل زبانی" if a["summary_method"]=="validated_llm_prioritization" else "تحلیل محلی"
    if context:
        mode="تحلیل زمینه‌محور با Transformer" if context.get("transformer_available") else "مسیر محلی بدون مدل آموزش‌دیده"
        if context.get("llm_reviewed_units"):mode+=" · استخراج بازبینی‌شده با LLM"
    if meta.get("model") and (a["summary_method"]=="validated_llm_prioritization" or (context and context.get("llm_reviewed_units"))):
        mode+=" · "+str(meta["model"])
    if meta.get("cached") or meta.get("aspect_cache_hit"):mode+=" · کش معتبر"
    st.caption(f"ABSA · {a['category_label']} · {mode}")
    st.caption(f"{a['scanned_review_count']:,} نظر یکتا بررسی شد؛ {a['text_review_count']:,} نظر متنی، "
               f"{a['identified_review_count']:,} نظر با ویژگی شناسایی‌شده و {a['polarized_review_count']:,} نظر با احساس قابل تشخیص.")
    if context:
        st.caption(f"تحلیل مدل محلی: {context.get('transformer_evaluated',0):,} واحد ویژگی/متن؛ "
                   f"حذف ارجاع به هدف دیگر: {context.get('excluded_other_target',0):,} واحد؛ "
                   f"موارد حل‌نشده: {context.get('unresolved_units',0):,}؛ "
                   f"واحدهای بررسی‌شده با LLM: {context.get('llm_reviewed_units',0):,}؛ "
                   f"شواهد اضافه‌شده با LLM: {context.get('llm_counted_mentions',0):,}.")
        if context.get('remote_status') in ('fallback','group_key_unavailable','budget_exhausted'):
            st.caption('بازبینی بیرونی انجام نشد یا معتبر نبود؛ آمار محلی نمایش داده می‌شود.')
        if not context.get("transformer_available"):
            st.warning("مدل زمینه‌محور در دسترس نیست؛ فقط کنترل هدف و قواعد محلی اجرا شدند.")
        if context.get("unresolved_units"):
            st.caption("مدل محلی کوچک و آموزش محدود دارد. موارد مبهم ممکن است حل نشده باشند؛ بررسی LLM فقط نمونهٔ محدود است، نه همهٔ نظرها.")
        if a.get("overall_comparisons") or a.get("excluded_other_target_examples"):
            with st.expander("مقایسه‌های کلی و ارجاع به محصولات دیگر · خارج از آمار ویژگی",expanded=False):
                for e in a.get("overall_comparisons",[]):
                    st.text(f"نظر {e['comment_id']} · ارزیابی کلی {_SIGN[e['polarity']]}")
                    st.text(e["quote"])
                for e in a.get("excluded_other_target_examples",[]):
                    st.text(f"نظر {e['comment_id']} · حذف انتساب به محصول منتخب")
                    st.text(e["quote"])
    if not a["complete_for_product"]:
        st.info("این تحلیل فقط دربارهٔ نمونهٔ بارگذاری‌شده است، نه همهٔ نظرات محصول.")
    rows=_ordered(a)
    if rows and result.get("answer"):
        st.markdown("**فراوانی ویژگی‌ها در نظرات**")
        table=[{"ویژگی":r["label"],"مثبت":r["positive_count"],"منفی":r["negative_count"],
                "هر دو":r["mixed_count"],"نامشخص":r["unknown_count"],"کل اشاره":r["mentioned_count"]} for r in rows]
        st.dataframe(pd.DataFrame(table),hide_index=True,width="stretch")
        st.caption("هر ستون مثبت/منفی تعداد نظرهای یکتا برای همان ویژگی است؛ نظر دوگانه در هر دو ستون یک‌بار حساب می‌شود. "
                   "این شمارش فقط نشانه‌های شناسایی‌شده را پوشش می‌دهد؛ نبود شاهد به معنی نبود مشکل نیست.")
        # All displayed counts have their own verified sample, independent of
        # the top-k list in the backward-compatible QA reply.
        cards=[]
        for r in rows:
            for sign in ("positive","negative","unknown"):
                if a["polarity_filter"] and sign!=a["polarity_filter"] and r[a["polarity_filter"]+"_count"]:
                    continue
                if sign=="unknown" and (r["positive_count"] or r["negative_count"]):
                    continue
                for e in r["evidence"][sign][:2]:
                    if str(e["product_id"])==str(result["product_id"]):
                        cards.append(_card(e,r["label"],sign))
        if cards:
            with st.expander(f"شواهد نظرات · {len(cards)} نمونه به تفکیک ویژگی",expanded=False,icon=":material/format_quote:"):
                st.html('<div lang="fa" dir="rtl">'+"".join(cards)+'</div>')
    if a.get("uncertain_model_observations"):
        with st.expander("برداشت‌های احتمالی مدل · خارج از شمارش",expanded=False):
            st.caption("این موارد تفسیر معنایی مدل از اشاره‌های مبهم‌اند و در آمار مثبت/منفی وارد نشده‌اند.")
            for e in a["uncertain_model_observations"]:
                if str(e["product_id"])!=str(result["product_id"]):continue
                st.text(f"{e['label']} · برداشت {_SIGN[e['suggested_polarity']]} · نظر {e['comment_id']}")
                st.text(e["quote"])
    return True
