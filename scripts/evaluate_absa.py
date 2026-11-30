"""Offline ABSA evaluation on real, manually annotated development statements.

Run: python -X utf8 scripts/evaluate_absa.py
Precision/recall/F1 concern exact (fine-grained aspect, polarity) pairs in
the annotated span, not the global sentiment or purchase recommendation.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src.absa import ABSA_VERSION
from src.absa.extractor import extract_mentions
from src.absa.taxonomy import category_for,BY_ID
from src.rag import run_rag_pipeline
from src.catalog import open_catalog
from src.task2_review_store import SQLiteReviewStore
from src.config import Config


def evaluate_set(filename):
    cases=json.loads((ROOT/"evaluation/absa"/filename).read_text(encoding="utf8"))["cases"]
    store=SQLiteReviewStore(Config.CATALOG_PATH)
    ids=sorted({r["product_id"] for r in cases})
    products=open_catalog().get_products(ids)
    batches={pid:{r["comment_id"]:r for r in store.get(pid).reviews} for pid in ids}
    totals=Counter();categories={};results=[]
    for c in cases:
        row=batches[c["product_id"]][c["comment_id"]]
        if c["quote"] not in (row.get(c["field"]) or ""):
            raise ValueError("Annotation not an exact source span: "+c["case_id"])
        category=category_for(products[c["product_id"]])
        span={"comment_id":c["comment_id"],"product_id":c["product_id"],c["field"]:c["quote"]}
        mentions=list(extract_mentions(span,category))
        if any(m.quote not in c["quote"] for m in mentions):
            raise ValueError("Nonverbatim extraction: "+c["case_id"])
        expected={tuple(x) for x in c["gold"]}
        predicted={(m.aspect_id,m.polarity) for m in mentions if m.polarity!="unknown"}
        if any(a not in BY_ID for a,_ in expected):raise ValueError("Unknown gold aspect")
        counts=Counter(tp=len(predicted&expected),fp=len(predicted-expected),fn=len(expected-predicted),
                       cases=1,exact=int(predicted==expected))
        totals.update(counts);categories.setdefault(category,Counter()).update(counts)
        results.append({"case_id":c["case_id"],"product_id":c["product_id"],"comment_id":c["comment_id"],
                        "expected":sorted(expected),"predicted":sorted(predicted),"exact":predicted==expected})
    def scores(t):
        p=t["tp"]/max(t["tp"]+t["fp"],1);r=t["tp"]/max(t["tp"]+t["fn"],1)
        return {**t,"precision":round(p,4),"recall":round(r,4),"f1":round(2*p*r/max(p+r,1e-12),4)}
    return {"product_count":len(ids),"overall":scores(totals),
            "categories":{k:scores(t) for k,t in categories.items()},"cases":results}

def evaluate():
    dev=evaluate_set("annotated_statements.json")
    audit=evaluate_set("random_review_audit.json")
    verification=evaluate_set("random_review_verification.json")
    # Reproduce the reported RAG issue on the exact original example.
    demo=[]
    for q in ("خریداران بیشتر از کدام ویژگی‌ها راضی بوده‌اند؟","ایرادهای پرتکرار این محصول چیست؟",
              "خریداران دربارهٔ کیفیت ساخت این محصول چه گفته‌اند؟","ویژگی‌های خوب و بد پرتکرار این محصول چیست؟",
              "زیره کفش چطوره؟"):
        row={"query":q}
        for mode in ("legacy","absa"):
            t=perf_counter()
            r=run_rag_pipeline(q,3056743,generation_mode="extractive",analysis_mode=mode,use_cache=False)
            row[mode]={"summary":r.get("answer"),"text_reviews":r["stats"]["text_review_count"],
                       "review_count":r["stats"]["total_reviews"],"main_witnesses":len(r["evidence"]),
                       "latency_ms":round((perf_counter()-t)*1000,3),"api_attempts":r["meta"].get("api_attempts",0)}
            if mode=="absa":
                row[mode]["positive_aspects"]=r["absa"]["positive_aspects"]
                row[mode]["negative_aspects"]=r["absa"]["negative_aspects"]
        demo.append(row)
    return {"version":ABSA_VERSION,"benchmark_type":"targeted development set and diagnostic iteration; separate small random verification set",
            **dev,"random_body_audit":audit,"random_body_verification":verification,
            "demo_original_product":demo,"live_api_calls":0,
            "limitations":"No trained ABSA model or representative independent semantic gold set; exact spans validate provenance, not interpretation."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"reports/absa/evaluation.json")
    args=p.parse_args()
    result=evaluate();args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({"overall":result["overall"],"diagnostic":result["random_body_audit"]["overall"],
                      "verification":result["random_body_verification"]["overall"],"output":str(args.output)},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
