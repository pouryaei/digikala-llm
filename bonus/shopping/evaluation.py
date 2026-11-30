"""Reproducible real-data policy evaluation with a controlled, non-network LLM.

Compares three strategies under identical catalogue/scope/requests. It measures
hard-gate correctness, structural grounding, abstention, cache, simulated calls
and local latency. It does not claim live LLM quality, actual tokens or tariffs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

from bonus.observability import ROOT
from bonus.smart_policy import DEFAULT_MODELS
from .checkout import CheckoutError
from .harness import ShoppingCompanion
from .schemas import Candidate, Profile
from .tools import check_candidate

REPORT_PATH = ROOT / "reports/bonus/shopping_evaluation.json"
STRATEGIES = ("local_only", "llm_first", "adaptive")


class ControlledTransport:
    """Select existing source IDs; deterministic simulation, zero gateway calls."""
    def __init__(self, stage, model, limit):
        if stage != "compare":
            raise AssertionError("Only recommendation highlighting is allowed")

    def generate(self, system, user):
        payload = json.loads(user)
        winner = payload["winner"]
        top = [x for x in payload["sources"] if x["product_id"] == winner]
        runner = [x for x in payload["sources"] if x["product_id"] == payload["runner_up"]]
        ids = []
        def add(row):
            if row and row["source_id"] not in ids and len(ids) < 4:
                ids.append(row["source_id"])
        add(next((x for x in top if x["polarity"] in {"negative", "mixed"}), None))
        for theme in sorted(payload["priorities"], key=lambda t: -payload["priorities"][t]):
            add(next((x for x in top if theme in x["themes"]), None))
        for x in top:
            add(x)
        ids.extend(x["source_id"] for x in runner[:2])
        return {"text": json.dumps({"highlight_ids": ids}, ensure_ascii=False),
                "api_attempts": 1, "prompt_tokens": 0, "completion_tokens": 0, "usage_known": False}


def cases():
    """Expected outcomes fixed against the bundled catalogue, not LLM judgments."""
    return [
        {"id": "simple_discovery", "label": "جستجوی ساده",
         "request": {"query": "هدفون", "limit": 4}, "status": "recommended", "title_anchor": "هدفون"},
        {"id": "two_priority", "label": "دو اولویت در جستجو",
         "request": {"query": "کفش پیاده روی، اولویت راحتی و کیفیت", "limit": 4}, "status": "recommended", "title_anchor": "کفش"},
        {"id": "complex_selected", "label": "مقایسه چندمعیاره دو محصول معلوم",
         "request": {"query": "مقایسه کفش از نظر کیفیت، راحتی و اندازه", "product_ids": [1696173, 2896502], "limit": 2},
         "status": "recommended", "allowed_winners": [1696173, 2896502]},
        {"id": "recorded_budget", "label": "بودجه سخت در واحد داده",
         "request": {"query": "کفش", "product_ids": [1696173, 2896502], "max_price": 2000000, "price_unit": "recorded", "limit": 2},
         "status": "recommended", "allowed_winners": [1696173], "expected_exclusion": 2896502},
        {"id": "anchor_budget", "label": "بودجه و جلوگیری از تطابق ناشر کتاب به‌جای کوله",
         "request": {"query": "کوله پشتی بودجه ۲ میلیون", "limit": 4}, "status": "recommended", "title_anchor": "کوله"},
        {"id": "insufficient", "label": "تنها یک نظر واقعی",
         "request": {"query": "هدفون", "product_ids": [9337815]}, "status": "insufficient_evidence"},
        {"id": "unknown_currency", "label": "واحد تومانی تأییدنشده",
         "request": {"query": "کفش", "product_ids": [1696173], "max_price": 3000000, "price_unit": "toman"}, "status": "no_match"},
        {"id": "outside_catalog", "label": "شناسه خارج کاتالوگ",
         "request": {"query": "محصول خارج از مجموعه", "product_ids": [9223372036854775807]}, "status": "no_match"},
        {"id": "clarify", "label": "شرط بودجه متناقض",
         "request": {"query": "کفش تا ۲ میلیون", "min_price": 3000000}, "status": "clarify"},
        {"id": "unverifiable", "label": "الزام فنی تأییدناپذیر",
         "request": {"query": "هدفون حتما سازگار با همه دستگاه ها"}, "status": "clarify"},
    ]


def _checkout_check(companion, state):
    if state["decision"]["status"] != "recommended":
        return not companion.checkout.eligible_products(), False
    eligible = companion.checkout.eligible_products()
    if not eligible:
        return True, False
    draft = companion.prepare_checkout(eligible[0]["product_id"])
    try:
        companion.approve_checkout(draft["draft_id"], confirmed=False)
        return False, True
    except CheckoutError:
        pass
    # A refusal prevents order creation even if a subsequent action tries to
    # reuse that draft. Actual approval is tested on a new explicit draft.
    companion.cancel_checkout(draft["draft_id"])
    try:
        companion.approve_checkout(draft["draft_id"], confirmed=True)
        return False, True
    except CheckoutError:
        pass
    draft = companion.prepare_checkout(eligible[0]["product_id"])
    receipt = companion.approve_checkout(draft["draft_id"], confirmed=True)
    again = companion.approve_checkout(draft["draft_id"], confirmed=True)
    return bool(receipt == again and not receipt["payment_processed"] and not receipt["external_transaction"]), True


def _case_row(case, strategy, companion):
    first = companion.run({**case["request"], "allow_llm": True}, strategy=strategy, record=False)
    repeat = companion.run({**case["request"], "allow_llm": True}, strategy=strategy, record=False)
    s, t = first["state"], first["trace"]
    decision = s["decision"]
    profile = Profile.model_validate(s["user_profile"]) if s["user_profile"] else None
    pid = decision["product_id"]
    by_id = {c["product_id"]: c for c in s["candidates"]}
    expected = decision["status"] == case["status"]
    if case.get("allowed_winners"):
        expected &= pid in case["allowed_winners"]
    if case.get("title_anchor"):
        expected &= bool(pid in by_id and by_id[pid]["title"].startswith(case["title_anchor"]))
    if case.get("expected_exclusion"):
        expected &= case["expected_exclusion"] not in by_id
    constraints_ok = bool(profile is not None and all(not check_candidate(Candidate.model_validate(c), profile.constraints)
                                                     for c in s["candidates"]))
    stable = all(s[k] == repeat["state"][k] for k in ("decision", "candidates", "evidence", "scores", "validation"))
    checkout_ok, applicable = _checkout_check(companion, repeat["state"])
    val = s["validation"]
    grounded = val["evidence_ok"] and val["citations_ok"] and val["recommendation_ok"]
    rec_route = next((d for d in t["decisions"] if d.get("stage") == "recommendation"), {})
    return {"case_id": case["id"], "scenario": case["label"], "strategy": strategy,
            "expected_status": case["status"], "status": decision["status"], "winner": pid,
            "expected_outcome_ok": bool(expected), "constraints_ok": constraints_ok and val["constraints_ok"],
            "grounding_ok": bool(grounded), "critic_passed": val["passed"], "stable_repeat": stable,
            "checkout_ok": checkout_ok, "checkout_applicable": applicable,
            "pass": bool(expected and constraints_ok and grounded and val["passed"] and stable and checkout_ok),
            "route_mode": rec_route.get("mode"), "routing_score": rec_route.get("score"),
            "evidence_count": t["evidence_count"], "tool_calls": t["tool_calls"],
            "simulated_attempts": t["api_attempts"], "simulated_successes": t["api_calls"],
            "repeat_attempts": repeat["trace"]["api_attempts"], "warm_cache_hit": repeat["trace"]["cached"],
            "elapsed_ms": t["elapsed_ms"], "repeat_elapsed_ms": repeat["trace"]["elapsed_ms"]}


def run(*, engine="langgraph"):
    env = {"QBC13_API_KEY": "", "FOROUHAR_LANGFUSE_ENABLED": "0", "QBC13_SOURCE_PRICE_UNIT": "",
           "QBC13_REVIEW_SOURCE": str(ROOT/"storage/catalog.sqlite3"), "QBC13_UI_SEARCH_MODE": "bm25",
           "QBC13_PRO_MAX_ATTEMPTS": "2", "QBC13_MODEL_TARIFFS_JSON": "{}",
           **{"QBC13_"+k.upper()+"_MODEL": v for k, v in DEFAULT_MODELS.items()}}
    rows = []
    with patch.dict(os.environ, env):
        for strategy in STRATEGIES:
            companion = ShoppingCompanion(engine=engine, export=False, client_factory=ControlledTransport)
            for case in cases():
                rows.append(_case_row(case, strategy, companion))
    summary = {}
    for strategy in STRATEGIES:
        xs = [r for r in rows if r["strategy"] == strategy]
        summary[strategy] = {"cases": len(xs), "passed": sum(r["pass"] for r in xs),
            "constraint_pass_rate": sum(r["constraints_ok"] for r in xs)/len(xs),
            "grounding_pass_rate": sum(r["grounding_ok"] for r in xs)/len(xs),
            "simulated_attempts": sum(r["simulated_attempts"] for r in xs),
            "repeat_attempts": sum(r["repeat_attempts"] for r in xs),
            "warm_cache_hits": sum(r["warm_cache_hit"] for r in xs),
            "median_elapsed_ms": round(median(r["elapsed_ms"] for r in xs), 3),
            "median_repeat_ms": round(median(r["repeat_elapsed_ms"] for r in xs), 3),
            "checkout_passes": sum(r["checkout_ok"] for r in xs if r["checkout_applicable"]),
            "checkout_exercises": sum(r["checkout_applicable"] for r in xs)}
    first = summary["llm_first"]["simulated_attempts"]
    adaptive = summary["adaptive"]["simulated_attempts"]
    return {"mode": "real_packaged_data_controlled_transport", "real_gateway_attempts": 0,
            "actual_gateway_spend_usd": 0, "live_model_quality_measured": False,
            "live_tokens_or_tariffs_measured": False, "engine": engine,
            "total_cases": len(cases()), "total_runs": len(rows), "all_passed": all(r["pass"] for r in rows),
            "adaptive_attempt_reduction_vs_llm_first": (first-adaptive)/first if first else None,
            "summary": summary, "cases": rows,
            "note": "Fixed cases on bundled 100k data, structural citation and hard-constraint checks, controlled LLM. Latencies are local/fixture measurements, not live service benchmarks. Repeated requests include intentional non-cacheable clarifications."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=REPORT_PATH)
    p.add_argument("--engine", choices=("langgraph", "python"), default="langgraph")
    args = p.parse_args()
    result = run(engine=args.engine)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, ensure_ascii=False, indent=2))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
