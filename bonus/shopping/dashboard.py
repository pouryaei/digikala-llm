"""Persian Streamlit panel for the Shopping Companion; inherits existing theme."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import streamlit as st

from bonus.observability import ROOT
from src.task2_review_store import DIGITS, identifier
from .checkout import CheckoutError
from .evaluation import REPORT_PATH
from .harness import ShoppingCompanion, GRAPH_STEPS
from .schemas import FACETS, ShoppingRequest
from .query_understanding import TYPE_QUESTION, AMBIGUOUS_QUESTION
from .tools import tool_inventory

TAB_NAME = "همراه خرید هوشمند"
SESSION_FLOW = "shopping_companion"
SESSION_RESULT = "shopping_result"
STATUS = {
    "recommended": "پیشنهاد معتبر", "insufficient_evidence": "شواهد ناکافی",
    "no_match": "بدون گزینه منطبق", "clarify": "نیاز به توضیح", "error": "مسدود / خطا",
}
MODES = {"cache": "Cache", "rule": "Rule-Based", "local": "Local Model",
         "local_validate": "Local + Validation", "llm": "LLM", "human": "Human Approval"}
REASONS = {
    "outside_selected_ids": "خارج از شناسه‌های انتخاب‌شده",
    "category_mismatch": "دسته متفاوت", "brand_mismatch": "برند متفاوت",
    "weak_product_anchor": "تطابق ناکافی نوع کالا",
    "conflicting_price": "قیمت متناقض", "price_or_unit_unknown": "قیمت یا واحد نامشخص",
    "below_budget_range": "کمتر از بازه بودجه", "over_budget": "بیش از بودجه",
    "too_few_distinct_witnesses": "کمتر از دو نظر مرتبط مستقل",
    "review_source_unavailable": "منبع نظرها در دسترس نبود",
}
POLARITY = {"positive": "مثبت", "negative": "منفی", "mixed": "ترکیبی", "unknown": "نامشخص"}


def _reason(reason):
    if reason.startswith("uncovered_priority:"):
        return "شاهد ناکافی برای " + reason.split(":", 1)[1]
    return REASONS.get(reason, reason)


def _flow():
    if SESSION_FLOW not in st.session_state:
        st.session_state[SESSION_FLOW] = ShoppingCompanion()
    return st.session_state[SESSION_FLOW]


def _preset(query, ids=""):
    st.session_state.update(shop_query=query, shop_product_ids=ids, shop_search_text="", shop_brand="",
                            shop_category="", shop_min="", shop_max="")
    for i in range(3):
        st.session_state[f"shop_priority_{i}"] = "—"
        st.session_state[f"shop_weight_{i}"] = 3
    st.session_state.pop(SESSION_RESULT, None)
    st.session_state.pop("shop_last_request", None)
    if SESSION_FLOW in st.session_state:
        st.session_state[SESSION_FLOW].checkout.reset()


def _amount(raw):
    raw = raw.strip().translate(DIGITS).replace(",", "").replace("٬", "").replace("٫", ".")
    if not raw:
        return None
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", raw):
        raise ValueError("مبلغ باید یک عدد مثبت باشد.")
    return float(raw)


def _price(c):
    if c.get("price_conflict"):
        return "قیمت متناقض"
    if c.get("price_toman") is not None and c["price_toman"] > 0:
        return f"{c['price_toman']:,.0f} تومان ثبت‌شده"
    if c.get("price_recorded") is not None and c["price_recorded"] > 0:
        return f"{c['price_recorded']:,.0f} · واحد ثبت‌شده"
    return "نامشخص"


def _request_panel():
    st.caption("درخواست را طبیعی یا محاوره‌ای بنویسید؛ عامل درک درخواست غلط‌های قابل تشخیص و ترتیب کلمات را اصلاح می‌کند و در صورت ابهام سؤال می‌پرسد. محدودیت‌های قطعی بدون تغییر می‌مانند.")
    cols = st.columns(4)
    cols[0].button("جست‌وجوی ساده هدفون", key="shop_example_simple", on_click=_preset, args=("هدفون",), width="stretch")
    cols[1].button("مقایسهٔ دو کفش واقعی", key="shop_example_complex", on_click=_preset,
                   args=("مقایسه کفش از نظر کیفیت، راحتی و اندازه", "1696173, 2896502"), width="stretch")
    cols[2].button("کوله با بودجه", key="shop_example_budget", on_click=_preset,
                   args=("کوله پشتی بودجه ۲ میلیون",), width="stretch")
    cols[3].button("درخواست نامرتب", key="shop_example_noisy", on_click=_preset,
                   args=("راحتی و کیفیت برای پیاده روی کفش میخوام",), width="stretch")
    with st.container(border=True):
        with st.form("shopping_request_form", border=False):
            st.session_state.setdefault("shop_query", "کفش پیاده روی، اولویت راحتی و کیفیت")
            query = st.text_area("درخواست خرید", key="shop_query",
                                 height=110, max_chars=1000)
            with st.expander("محدودیت‌های قطعی و انتخاب محصول", expanded=False):
                search_text = st.text_input("نوع یا نام دقیق کالا (اختیاری)", key="shop_search_text", max_chars=200)
                raw_ids = st.text_input("شناسهٔ محصولات مشخص (اختیاری؛ با کاما جدا کنید)", key="shop_product_ids",
                                        help="در صورت انتخاب شناسه، جست‌وجوی نام کالا جایگزین می‌شود؛ سایر شرط‌ها همچنان کنترل می‌شوند.")
                col1, col2 = st.columns(2)
                category = col1.text_input("دستهٔ دقیق کاتالوگ (اختیاری)", key="shop_category", max_chars=160)
                brand = col2.text_input("برند دقیق (اختیاری)", key="shop_brand", max_chars=160)
                col1, col2 = st.columns(2)
                low = col1.text_input("حداقل قیمت (اختیاری)", key="shop_min")
                high = col2.text_input("حداکثر قیمت (اختیاری)", key="shop_max")
                unit = st.radio("واحد مبلغ فیلدها", ("recorded", "toman"), format_func=lambda x: "واحد ثبت‌شده در داده" if x == "recorded" else "تومان تأییدشده",
                                key="shop_unit", horizontal=True)
                st.caption("منبع دادهٔ همراه نسخه واحد پول قطعی ندارد. مبلغ تومانی فقط با واحد منبع تأییدشده اعمال می‌شود؛ قیمت‌ها تاریخی‌اند.")
            with st.expander("اولویت‌های شواهد (حداکثر سه موضوع)", expanded=False):
                st.caption("وزن ۱ تا ۵، میزان اهمیت آن معیار در امتیاز است. موضوع‌های قابل تشخیص در درخواست نیز با وزن پیش‌فرض ۳ لحاظ می‌شوند.")
                priorities = {}
                chosen = []
                for i in range(3):
                    col1, col2 = st.columns((3, 2))
                    theme = col1.selectbox(f"موضوع {i+1}", ("—", *FACETS), key=f"shop_priority_{i}")
                    st.session_state.setdefault(f"shop_weight_{i}", 3)
                    weight = col2.slider(f"وزن {i+1}", 1, 5, key=f"shop_weight_{i}")
                    if theme != "—":
                        chosen.append(theme)
                        priorities[theme] = weight
            c1, c2, c3 = st.columns((1, 2, 2), vertical_alignment="center")
            limit = c1.selectbox("سقف گزینه‌ها", (1, 2, 3, 4, 5, 6), index=4, key="shop_limit")
            use_cache = c2.checkbox("استفاده از Cache معتبر", value=True, key="shop_cache")
            allow_llm = c3.checkbox("اجازهٔ اختیاری استفاده از LLM", value=False, key="shop_allow_llm",
                                    help="در صورت نیاز، فقط درخواست و حداکثر شواهد منتخب برای Gateway ارسال می‌شود. ممکن است هزینه داشته باشد.")
            st.caption("حالت Professional همیشه کنترل‌های محلی را اجرا می‌کند. اجازهٔ LLM به معنای الزام استفاده از آن نیست.")
            submit = st.form_submit_button("اجرای همراه خرید", type="primary", icon=":material/auto_awesome:", width="stretch")
    if submit:
        st.session_state.pop(SESSION_RESULT, None)
        flow = _flow()
        flow.checkout.reset()
        try:
            if len(set(chosen)) != len(chosen):
                raise ValueError("موضوع‌های اولویت را تکراری انتخاب نکنید.")
            ids = [identifier(x) for x in re.split(r"[,،;؛\s]+", raw_ids.strip()) if x]
            req = ShoppingRequest(query=query, search_text=search_text, product_ids=ids, category=category,
                                  brand=brand, min_price=_amount(low), max_price=_amount(high), price_unit=unit,
                                  priorities=priorities, limit=limit, allow_llm=allow_llm, use_cache=use_cache)
        except (ValueError, TypeError):
            st.error("ورودی معتبر نیست؛ نوع کالا، حداکثر سه اولویت متفاوت، مقدار و واحد بودجه و تعداد شناسه‌ها را بررسی کنید.")
            return
        st.session_state["shop_last_request"] = req.model_dump(mode="json")
        with st.spinner("عامل‌ها در حال درک درخواست، بازیابی و بررسی شواهد هستند…"):
            st.session_state[SESSION_RESULT] = flow.run(req)


def _continue_clarification(answer=None, answer_key=None):
    """Answer a type question with the last submitted constraints intact."""
    value = (answer if answer is not None else st.session_state.get(answer_key, "")).strip()
    prior = st.session_state.get("shop_last_request")
    if not value or not prior:
        return
    req = ShoppingRequest.model_validate({**prior, "search_text":value})
    st.session_state["shop_search_text"] = value
    st.session_state["shop_last_request"] = req.model_dump(mode="json")
    st.session_state[SESSION_RESULT] = _flow().run(req)


def _understanding_panel(out):
    understanding = out["state"].get("query_understanding")
    if not understanding:
        return
    status = understanding["status"]
    st.subheader("درک درخواست و اصلاح ورودی")
    c1, c2 = st.columns(2)
    c1.metric("وضعیت درک", {"clear":"روشن", "corrected":"اصلاح شد", "clarify":"نیاز به توضیح", "ambiguous":"مبهم"}[status])
    c2.metric("اطمینان تقریبی", f"{understanding['confidence']:.0%}")
    if understanding["original_search"]:
        st.caption("عبارت اولیهٔ جست‌وجو")
        st.text(understanding["original_search"])
    if understanding["interpreted_search"]:
        st.caption("عبارت استفاده‌شده برای بازیابی" if status != "clarify" else "عبارت اولیه؛ هنوز اجرا نشده")
        st.text(understanding["interpreted_search"])
    if understanding["edits"]:
        for item in understanding["edits"]:
            st.text(item)
    st.caption("روش: " + ("LLM (انتخاب از گزینه‌های محلی)" if understanding["source"]=="llm" else "Local / Catalogue Lexicon")
               + " · محدودیت‌های قطعی تغییر نکرده‌اند.")
    if status != "clarify":
        return
    question = understanding.get("question")
    if question:
        st.warning(question)
    prior = st.session_state.get("shop_last_request")
    if prior and question in {TYPE_QUESTION, AMBIGUOUS_QUESTION}:
        sid = out["trace"]["trace_id"]
        st.caption("با پاسخ به این سؤال، همان بودجه، برند، دسته و اولویت‌های آخرین درخواست حفظ می‌شوند.")
        for i, suggestion in enumerate(understanding["suggestions"]):
            st.button("انتخاب: "+suggestion, key=f"shop_suggest_{sid}_{i}",
                      on_click=_continue_clarification, kwargs={"answer":suggestion})
        key = f"shop_clarification_answer_{sid}"
        answer = st.text_input("پاسخ شما به سؤال تکمیلی", max_chars=200, key=key)
        st.button("ادامه با همین محدودیت‌ها", key=f"shop_clarify_continue_{sid}",
                  disabled=not bool(answer.strip()), on_click=_continue_clarification,
                  kwargs={"answer_key":key}, type="primary")
    else:
        st.caption("اصلاح درخواست یا فیلدهای محدودیت را در فرم بالا انجام دهید و دوباره اجرا کنید.")


def _evidence_panel(state):
    decision = state["decision"]
    sources = {c["source_id"]: c for p in state["evidence"] for c in p["citations"]}
    if decision["highlight_ids"]:
        st.subheader("شواهد منتخب تصمیم")
        st.caption("هر نقل‌قول عین متن یک نظر ثبت‌شده است؛ این نمونه‌ها تضمین کیفیت یا تعمیم همه تجربه‌ها نیستند.")
        for sid in decision["highlight_ids"]:
            c = sources.get(sid)
            if not c:
                continue
            with st.container(border=True):
                st.caption(f"محصول {c['product_id']} · نظر {c['comment_id']} · {POLARITY[c['polarity']]}")
                st.text(c["text"])
                st.caption("موضوع: " + ("، ".join(c["themes"]) or "نظر عمومی"))
    for pack in state["evidence"]:
        with st.expander(f"شواهد و آمار محصول {pack['product_id']} · {len(pack['citations'])} شاهد"):
            c1, c2, c3 = st.columns(3)
            c1.metric("کل نظرهای موجود", f"{pack['total_reviews']:,}")
            c2.metric("نظر مرتبط", f"{pack['relevant_reviews']:,}")
            rate = f"{pack['recommended']/pack['valid_labels']:.1%}" if pack['valid_labels'] else "نامشخص"
            c3.metric("نرخ پیشنهاد ثبت‌شده", rate)
            st.caption(f"{pack['recommended']:,} پیشنهاد از {pack['valid_labels']:,} نظر دارای برچسب معتبر؛ "
                       f"{pack['not_recommended']:,} عدم پیشنهاد و {pack['no_idea']:,} بدون نظر مشخص. "
                       + ("تمام نظرات این محصول در منبع بارگذاری‌شده." if pack["complete_for_product"] else "دامنهٔ نظرات محدود است."))
            if pack["facets"]:
                st.dataframe([{"موضوع": f["theme"], "نظر مرتبط": f["matched_reviews"], "نشانهٔ مثبت با شاهد": f["positive"],
                               "نشانهٔ منفی با شاهد": f["negative"], "شاهد منتخب": len(f["evidence_ids"])}
                              for f in pack["facets"]], hide_index=True, width="stretch")
                st.caption("شمارش موضوعی قاعده‌محور و محدود به نشانه‌های صریح دارای شاهد است؛ صفر به معنای نبود قطعی مشکل نیست.")
            if not pack["citations"]:
                st.info(pack["reason"] or "شاهد قابل استناد کافی پیدا نشد.")
            for e in pack["citations"]:
                st.caption(f"{e['source_id']} · {POLARITY[e['polarity']]} · {e['source']}")
                st.text(e["text"])


def _checkout_panel(flow, out):
    st.subheader("خرید با تأیید انسانی")
    st.info("فقط شبیه‌سازی محلی است. هیچ پرداختی انجام نمی‌شود، موجودی یا قیمت روز بررسی نشده و هیچ سفارش واقعی ارسال نمی‌شود.")
    s, trace = out["state"], out["trace"]
    if s["checkout"]["status"] == "blocked":
        st.warning("قیمت تاریخی قابل استفاده برای پیش‌نمایش در دسترس نیست." if s["checkout"].get("reason") == "price_unavailable"
                   else "تا زمانی که توصیهٔ معتبر و کنترل مستقل وجود نداشته باشد، خرید آزمایشی مسدود است.")
        return
    session = flow.checkout
    if session.order:
        order = session.order
        st.success("رسید آزمایشی پس از تأیید شما ایجاد شد.")
        st.code(order["mock_order_id"], language=None)
        st.text(order["title"])
        st.caption(f"مبلغ تاریخی: {order['amount']:,.0f} · {order['price_unit']} · تعداد: ۱")
        st.caption("پرداخت: انجام نشده | تراکنش خارجی: ندارد")
        return
    eligible = session.eligible_products()
    if not eligible:
        st.warning("هیچ گزینهٔ تأییدشده با قیمت قابل نمایش باقی نمانده یا اعتبار اجرای قبلی منقضی شده است.")
        return
    products = {c["product_id"]: c for c in eligible}
    pids = ([s["decision"]["product_id"]] if s["decision"]["product_id"] in products else []) + [
        pid for pid in products if pid != s["decision"]["product_id"]]
    # Stable widget keys scoped to this run and its exact draft.
    selected = st.selectbox("گزینهٔ تأییدشده برای پیش‌نمایش", pids,
                           format_func=lambda pid: f"{products[pid]['title']} | {_price(products[pid])}",
                           key=f"shop_checkout_choice_{trace['trace_id']}")
    if st.button("ساخت پیش‌نمایش آزمایشی", key="shop_prepare_checkout", type="secondary"):
        try:
            flow.prepare_checkout(selected)
        except (CheckoutError, OSError, ValueError):
            st.error("پیش‌نمایش قابل ایجاد نیست؛ اجرای همراه خرید و داده را بررسی کنید.")
    draft = session.draft
    if draft and draft["status"] == "pending_human":
        with st.container(border=True):
            st.markdown("**پیش‌نمایش در انتظار تصمیم شما**")
            st.text(draft["title"])
            st.caption(f"شناسهٔ محصول: {draft['product_id']} · تعداد: ۱ · مبلغ تاریخی: {draft['amount']:,.0f} · {draft['price_unit']}")
            st.code(draft["draft_id"], language=None)
            same = selected == draft["product_id"]
            if not same:
                st.warning("گزینه تغییر کرده است؛ برای آن پیش‌نمایش جدید بسازید.")
            confirmed = st.checkbox("تأیید می‌کنم که همین کالا و مبلغ را دیده‌ام و فقط رسید آزمایشی می‌خواهم.",
                                    key=f"shop_confirm_{draft['draft_id']}")
            c1, c2 = st.columns(2)
            approve = c1.button("تأیید انسانی و ثبت رسید", key="shop_approve_checkout", disabled=not (same and confirmed),
                                type="primary", width="stretch")
            reject = c2.button("رد و لغو پیش‌نمایش", key="shop_cancel_checkout", width="stretch")
            if approve:
                try:
                    flow.approve_checkout(draft["draft_id"], confirmed=confirmed)
                    st.rerun()
                except (CheckoutError, OSError, ValueError):
                    st.error("اعتبار پیش‌نمایش یا داده تغییر کرده است؛ دوباره اجرا کنید.")
            if reject:
                flow.cancel_checkout(draft["draft_id"])
                st.rerun()
    elif draft and draft["status"] == "cancelled":
        st.warning("پیش‌نمایش رد شد؛ هیچ رسیدی ساخته نشد.")
    elif draft and draft["status"] == "expired":
        st.warning("پیش‌نمایش منقضی شده است؛ اجرای جدید لازم است.")


def _result_panel(out, open_review):
    state, trace = out["state"], out["trace"]
    decision, val = state["decision"], state["validation"]
    st.divider()
    st.caption("نتیجهٔ آخرین اجرای ثبت‌شده؛ با اجرای درخواست جدید پیش‌نمایش قبلی باطل می‌شود.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("نتیجه", STATUS[decision["status"]], border=True)
    c2.metric("شاهد معتبر", trace["evidence_count"], border=True)
    c3.metric("تلاش Gateway", trace["api_attempts"], border=True)
    c4.metric("زمان اجرا", f"{trace['elapsed_ms']/1000:.2f} s", border=True)
    if trace["cached"]:
        st.success("پاسخ از Cache معتبر همین درخواست و نسخهٔ داده بازیابی شد؛ فراخوانی تازهٔ Gateway صفر است.")
    if val["passed"]:
        st.success("Critic: بررسی ساختاری محدودیت‌ها، منابع، رتبه و ارجاع‌ها موفق بود.")
    else:
        st.error("Critic: نتیجهٔ تأییدشده در دسترس نیست.")
    by_id = {c["product_id"]: c for c in state["candidates"]}
    scores = {r["product_id"]: r for r in state["scores"]}
    if decision["status"] == "recommended":
        pid = decision["product_id"]
        c = by_id[pid]
        with st.container(border=True):
            st.markdown("**پیشنهاد برتر بر اساس شواهد موجود**")
            st.text(c["title"])
            st.caption(f"شناسهٔ {pid} · {c['brand'] or 'برند نامشخص'} · {c['category'] or 'دسته نامشخص'}")
            left, right = st.columns(2)
            left.metric("امتیاز تصمیم", f"{scores[pid]['score']*100:.1f} / 100")
            right.metric("قیمت تاریخی", _price(c))
            if open_review:
                st.button("پرسش بیشتر از نظرات این کالا", key="shop_open_review", on_click=open_review, args=(pid, c["title"]))
        if decision["alternatives"]:
            st.caption("گزینه‌های جایگزینِ دارای شواهد کافی نیز در جدول رتبه‌بندی دیده می‌شوند.")
    else:
        st.warning(STATUS[decision["status"]])
    _understanding_panel(out)
    for note in decision["notes"] + state.get("notes", []):
        st.text(note)
    if state["user_profile"]:
        profile = state["user_profile"]
        with st.expander("درک درخواست و شرط‌ها"):
            st.text(profile["search_text"] or "جست‌وجو با شناسه‌های مشخص")
            st.json(profile["constraints"])
            if profile["priorities"]:
                st.dataframe([{"اولویت": k, "وزن": v} for k, v in profile["priorities"].items()], hide_index=True)
    if state["scores"]:
        st.subheader("رتبه‌بندی و علت امتیاز")
        st.caption("امتیاز = ۲۵٪ تطابق کالا + ۳۰٪ رضایت ثبت‌شده با هموارسازی + ۳۰٪ سیگنال اولویت وزنی + ۱۵٪ پشتیبانی شواهد. گزینهٔ بدون شواهد کافی وارد توصیه نمی‌شود.")
        st.dataframe([{"کالا": by_id[r["product_id"]]["title"], "شناسه": str(r["product_id"]),
                       "قیمت تاریخی": _price(by_id[r["product_id"]]), "امتیاز": round(r["score"]*100, 1),
                       "تطابق": round(r["relevance"], 3), "رضایت": round(r["satisfaction"], 3),
                       "اولویت": round(r["priority_score"], 3), "پشتیبانی": round(r["support"], 3),
                       "وضعیت": "واجد شرایط" if r["eligible"] else "؛ ".join(_reason(i) for i in r["reasons"])}
                      for r in state["scores"]], hide_index=True, width="stretch")
    if state["rejected"]:
        st.warning("گزینه‌های ردشده تحت محدودیت قطعی؛ هیچ‌کدام وارد توصیه نمی‌شوند.")
        st.dataframe([{"شناسه": str(r["product_id"]), "علت": "؛ ".join(_reason(x) for x in r["reasons"])}
                      for r in state["rejected"]], hide_index=True, width="stretch")
    _evidence_panel(state)
    _checkout_panel(_flow(), out)


def _policy_description():
    st.markdown("**مسیریابی امتیازی**")
    st.latex(r"S=0.35(1-C)+0.25Q+0.30V-0.10K")
    st.caption("C: اطمینان تقریبی نتیجه محلی · Q: پیچیدگی · V: ارزش افزودن مدل · K: جریمهٔ نسبی هزینه (نه دلار).")
    st.dataframe([{"بازه": "S < 0.25", "مسیر": "Local / Rule-Based"},
                  {"بازه": "0.25 ≤ S ≤ 0.45", "مسیر": "Local + Validation"},
                  {"بازه": "S > 0.45", "مسیر": "در مرحلهٔ مجاز، بررسی LLM با اجازه و شواهد کافی"}],
                 hide_index=True, width="stretch")
    st.caption("درک درخواست ابتدا محلی است؛ در ابهام دارای زمینه، LLM فقط از گزینه‌های محلی انتخاب می‌کند یا توضیح می‌خواهد. کنترل قطعی، محاسبهٔ آمار و تأیید خرید حتی با امتیاز بالا به LLM سپرده نمی‌شود. "
               "Cache بر اساس درخواست، داده، مدل و سیاست اعتبارسنجی می‌شود.")


def _trace_panel(out):
    _policy_description()
    st.subheader("مسیر عامل‌ها")
    if not out:
        st.info("ابتدا یک درخواست خرید اجرا کنید تا مسیر واقعی عامل‌ها در این قسمت نمایان شود.")
    else:
        t, s = out["trace"], out["state"]
        st.caption(f"Engine: {t['engine']} · Trace: {t['trace_id']}")
        visited = {e.get("node") for e in t["events"] if e.get("kind") == "agent" and e.get("status") == "success"}
        labels = {"requirements": "Parse hard requirements", "query_understanding":"Query Understanding Agent", "discovery": "Discovery: Search",
                  "constraints": "Constraint check", "evidence": "Evidence Agent",
                  "ranking": "Recommendation: Rank", "recommendation": "Adaptive Highlights",
                  "critic": "Critic Agent", "checkout_gate": "Human gate"}
        lines = ['digraph G { rankdir=TB; graph [bgcolor="transparent"]; node [shape=box,style="rounded,filled",fontname="Arial"];']
        for name, label in labels.items():
            color = "#d9ebff" if name in visited else "#f6edf3"
            lines.append(f'{name} [label="{label}",fillcolor="{color}",color="#6a81b8"];')
        lines.extend(["requirements -> query_understanding; query_understanding -> discovery; discovery -> constraints; constraints -> evidence;",
                      'query_understanding -> ranking [style=dashed,label="ask / clarify"];',
                      'constraints -> ranking [style=dashed,label="no match"];',
                      "evidence -> ranking; ranking -> recommendation; recommendation -> critic; critic -> checkout_gate;",
                      'checkout_gate -> human [label="valid only"]; human [label="Explicit confirmation",fillcolor="#fceaf4"];',
                      'human -> receipt [label="approve"]; human -> cancelled [label="reject"];',
                      'receipt [label="Mock receipt",fillcolor="#e4f4ec"]; cancelled [label="Cancelled",fillcolor="#fceaf4"]; }'])
        st.graphviz_chart("\n".join(lines), width="stretch")
        if t["cached"]:
            st.info("در این اجرا فقط مسیر Cache طی شد؛ نمودار مراحل ممکن را نشان می‌دهد.")
        st.dataframe([{"مرحله": d["stage"], "مسیر": MODES.get(d["mode"], d["mode"]),
                       "C": d.get("confidence"), "Q": d.get("complexity"), "V": d.get("value"),
                       "K": d.get("cost_penalty"), "S": d.get("score"), "مدل": d.get("model") or "—",
                       "علت": d["reason"]} for d in t["decisions"]], hide_index=True, width="stretch")
        st.subheader("ردیابی اجرای ابزارها")
        events = t["events"] + (_flow().checkout.events if SESSION_FLOW in st.session_state else [])
        st.dataframe([{"نوع": e["kind"], "عامل": e["agent"], "عملیات": e.get("tool", e.get("node", "")),
                       "وضعیت": e["status"], "ms": e["elapsed_ms"]} for e in events], hide_index=True, width="stretch")
        c1,c2,c3 = st.columns(3)
        c1.metric("تلاش / سقف Gateway", f"{t['api_attempts']} / {t['attempt_limit']}")
        c2.metric("Cache", "Hit" if t["cached"] else "Miss")
        cost = t["estimated_cost_usd"]
        c3.metric("هزینهٔ برآوردی USD", f"{cost:.6f}" if cost is not None else "نامشخص")
        st.caption(f"Token usage: {t['prompt_tokens']} input / {t['completion_tokens']} output"
                   if t["usage_known"] else "میزان توکن یا هزینهٔ واقعی برای همهٔ فراخوانی‌ها معلوم نیست.")
        st.caption("Langfuse: " + t["langfuse_status"] + " · رهگیری محلی فقط فرادادهٔ اجرا را ذخیره می‌کند.")
        st.subheader("نتیجهٔ کنترل مستقل")
        st.dataframe([{"کنترل": k, "نتیجه": "موفق" if v else "ناموفق"} for k,v in s["validation"].items()
                      if type(v) is bool], hide_index=True, width="stretch")
    with st.expander("قرارداد ابزارها و مجوز عامل‌ها"):
        st.dataframe(tool_inventory(), hide_index=True, width="stretch")


def _evaluation_panel():
    st.subheader("Evaluation Harness")
    st.info("مقایسهٔ Local-Only، LLM-First و Adaptive روی کاتالوگ واقعی بسته؛ پاسخ مدل در ارزیابی کنترل‌شده است. "
            "این آزمایش کیفیت مدل زبانی زنده، هزینهٔ واقعی یا توکن مصرفی واقعی را اندازه‌گیری نمی‌کند.")
    if st.button("اجرای دوبارهٔ ارزیابی بدون API", key="shop_evaluate", type="primary"):
        with st.spinner("ده سناریو در سه راهبرد به شکل آزمون کنترل‌شده اجرا می‌شود…"):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    output = Path(tmp)/"report.json"
                    env = {**os.environ, "QBC13_API_KEY": "", "FOROUHAR_LANGFUSE_ENABLED": "0",
                           "PYTHONIOENCODING": "utf-8"}
                    subprocess.run([sys.executable, "-m", "bonus.shopping.evaluation", "--output", str(output)],
                                   cwd=ROOT, env=env, capture_output=True, timeout=180, check=False)
                    st.session_state["shop_eval_result"] = json.loads(output.read_text(encoding="utf8"))
            except (OSError, ValueError, subprocess.SubprocessError):
                st.error("ارزیابی دوباره کامل نشد؛ فایل داده و وابستگی LangGraph را بررسی کنید.")
    report = st.session_state.get("shop_eval_result")
    if report is None:
        try:
            report = json.loads(REPORT_PATH.read_text(encoding="utf8"))
        except (OSError, ValueError):
            st.info("هنوز گزارش ذخیره‌شده موجود نیست؛ ارزیابی را اجرا کنید.")
            return
    if report["all_passed"]:
        st.success(f"همهٔ {report['total_runs']} اجرای سناریو و راهبرد معیارهای تعریف‌شده را گذراندند.")
    else:
        st.warning("برخی سناریوها ناموفق بودند؛ نتیجهٔ تفصیلی را بررسی کنید.")
    reduction = report["adaptive_attempt_reduction_vs_llm_first"]
    c1,c2,c3 = st.columns(3)
    c1.metric("سناریوهای واقعی داده", report["total_cases"])
    c2.metric("کاهش تلاش شبیه‌سازی‌شده", f"{reduction:.0%}" if reduction is not None else "—")
    c3.metric("فراخوانی واقعی Gateway", report["real_gateway_attempts"])
    st.dataframe([{"راهبرد": name, "پاس‌شده": f"{row['passed']}/{row['cases']}",
                   "کنترل محدودیت": f"{row['constraint_pass_rate']:.0%}",
                   "کنترل شواهد": f"{row['grounding_pass_rate']:.0%}",
                   "تلاش شبیه‌سازی": row["simulated_attempts"], "Cache Hit": row["warm_cache_hits"],
                   "میانه زمان محلی (ms)": row["median_elapsed_ms"],
                   "خرید آزمایشی": f"{row['checkout_passes']}/{row['checkout_exercises']}"}
                  for name, row in report["summary"].items()], hide_index=True, width="stretch")
    with st.expander("نتیجهٔ تک‌تک سناریوها"):
        st.dataframe(report["cases"], hide_index=True, width="stretch")
    st.download_button("دریافت گزارش JSON", json.dumps(report, ensure_ascii=False, indent=2),
                       "shopping_evaluation.json", "application/json")
    st.divider()
    st.subheader("ارزیابی ورودی‌های غلط و نامرتب")
    path = ROOT/"reports/bonus/query_understanding_evaluation.json"
    if path.is_file():
        u = json.loads(path.read_text(encoding="utf8"))
        st.metric("سناریوهای موفق درک درخواست", f"{u['passed']}/{u['total']}")
        st.caption("سناریوهای کنترل‌شده روی دادهٔ واقعی بسته؛ همهٔ نتایج این جدول با مسیر محلی و بدون API هستند.")
        st.dataframe([{"درخواست":x["query"],"عبارت اصلاح‌شده":x["interpreted_search"],
                       "وضعیت":x["actual"], "نتیجه":"موفق" if x["pass"] else "ناموفق"}
                      for x in u["cases"]], hide_index=True, width="stretch")
        st.download_button("گزارش درک درخواست", json.dumps(u,ensure_ascii=False,indent=2),
                           "query_understanding_evaluation.json", "application/json")


def render_shopping(open_review=None):
    st.header("همراه خرید هوشمند فروهر")
    st.caption("Professional · Multi-Agent Shopping Companion")
    tabs = st.tabs(("درخواست، پیشنهاد و خرید", "عامل‌ها، سیاست و ردیابی", "ارزیابی"), key="shopping_tabs", on_change="rerun")
    if tabs[0].open:
        with tabs[0]:
            _request_panel()
            if SESSION_RESULT in st.session_state:
                _result_panel(st.session_state[SESSION_RESULT], open_review)
    if tabs[1].open:
        with tabs[1]:
            _trace_panel(st.session_state.get(SESSION_RESULT))
    if tabs[2].open:
        with tabs[2]:
            _evaluation_panel()
