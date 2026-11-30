"""Controlled noisy-query regression on the actual packaged catalogue, no live API."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

from bonus.observability import ROOT
from .harness import ShoppingCompanion
from .schemas import ShoppingRequest
from .tools import parse_requirements

REPORT_PATH = ROOT/"reports/bonus/query_understanding_evaluation.json"

# Expectations are statements about the bundled snapshot; no universal typo
# accuracy or live provider quality is claimed by this fixed regression set.
def cases():
    return [
        ("clean", "هدفون", "recommended", "هدفون", {}),
        ("colloquial", "کفش پیاده روی که راحتی و کیفیت خوب داشته باشه", "recommended", "کفش پیاده روی", {}),
        ("reorder", "راحتی و کیفیت برای پیاده روی کفش میخوام", "recommended", "کفش پیاده روی", {}),
        ("typo_repeat", "هدفنن", "recommended", "هدفون", {}),
        ("typo_transpose", "هدوفن", "recommended", "هدفون", {}),
        ("typo_context", "کفس پیاده روی", "recommended", "کفش پیاده روی", {}),
        ("ambiguous_in_context", "کلوه پشتی", "recommended", "کوله پشتی", {}),
        ("ambiguous_no_context", "کلوه", "clarify", None, {}),
        ("ambiguous_short", "کفک", "clarify", None, {}),
        ("vague", "میخوام یه چیز خوب بخرم", "clarify", None, {}),
        ("vague_use", "میخوام یه وسیله واسه ورزش", "clarify", None, {}),
        ("garbage", "asdfghjkl 123xyz", "clarify", None, {}),
        ("missing_budget_unit", "هدفون تا 500000", "clarify", None, {}),
        ("contradictory_budget", "هدفون بین ۳ میلیون و ۲ میلیون", "clarify", None, {}),
        ("noisy_budget", "کفش بودجهه ۲ میلییون", "clarify", None, {}),
        ("explicit_id_budget_guard", "کفش بودجهه ۲ میلییون", "clarify", None, {"product_ids":[1696173]}),
        ("priority_typos", "کفش پیاده روی که راحطی و کیفت مهمه", "recommended", "کفش پیاده روی", {}),
        ("model_code_preserved", "کفش مدل 01", "recommended", "کفش مدل 01", {}),
        ("budget_kept_after_followup", "میخوام یه چیز خوب بخرم بودجه ۲ میلیون", "recommended", "کوله پشتی", {"search_text":"کوله پشتی"}),
        ("explicit_id_preserved", "کفش", "recommended", None, {"product_ids":[1696173],"max_price":2000000.}),
    ]


def run():
    rows = []
    env={"QBC13_API_KEY":"", "OPENAI_API_KEY":"", "FOROUHAR_LANGFUSE_ENABLED":"0",
         "QBC13_SOURCE_PRICE_UNIT":"", "QBC13_REVIEW_SOURCE":str(ROOT/"storage/catalog.sqlite3"),
         "QBC13_UI_SEARCH_MODE":"bm25"}
    with patch.dict(os.environ,env):
        flow = ShoppingCompanion(engine="langgraph",export=False)
        for case,query,status,phrase,extra in cases():
            req = ShoppingRequest.model_validate({"query":query,"limit":4,"allow_llm":False,**extra})
            initial = parse_requirements(req)
            result = flow.run(req,record=False)
            s,t=result["state"],result["trace"]
            u=s.get("query_understanding",{})
            actual=s["decision"]["status"]
            nodes=[e.get("node") for e in t["events"] if e.get("kind")=="agent"]
            unchanged=s["constraints"]==initial.constraints.model_dump(mode="json")
            priorities=all(s["user_profile"].get("priorities",{}).get(k)==v for k,v in initial.priorities.items())
            protected=(case!="priority_typos" or {"راحتی و وزن","کیفیت و جنس"}<=set(u.get("priorities",{})))
            gate_ok=(status!="clarify" or (not s["candidates"] and not s["decision"]["product_id"]
                      and s["checkout"]["status"]=="blocked" and "discovery" not in nodes and bool(u.get("question"))))
            recommendation_ok=(status!="recommended" or bool(s["decision"]["product_id"]))
            ordering="query_understanding" in nodes and ("discovery" not in nodes or nodes.index("query_understanding")<nodes.index("discovery"))
            passed=(actual==status and (phrase is None or u.get("interpreted_search")==phrase)
                    and unchanged and priorities and protected and gate_ok and recommendation_ok and ordering
                    and s["validation"]["passed"] and t["api_attempts"]==0)
            rows.append({"case":case,"query":query,"expected":status,"actual":actual,
                         "interpreted_search":u.get("interpreted_search"),"understanding_status":u.get("status"),
                         "questions":u.get("question"),"suggestions":u.get("suggestions",[]),
                         "priorities":u.get("priorities",{}),"constraints_preserved":unchanged,
                         "winner":s["decision"]["product_id"],"validation_passed":s["validation"]["passed"],
                         "api_attempts":t["api_attempts"],"pass":bool(passed)})
    return {"mode":"controlled_real_catalog_local_only","total":len(rows),"passed":sum(r["pass"] for r in rows),
            "all_passed":all(r["pass"] for r in rows),"real_gateway_attempts":0,"cases":rows,
            "note":"Fixed regression cases on bundled 100k data; no live semantic model quality/production accuracy measured."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=REPORT_PATH)
    a=p.parse_args()
    report=run()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(f"Query understanding: {report['passed']}/{report['total']} passed; real gateway calls: 0")
    return 0 if report["all_passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
