"""Real review-span evaluation and comparison regressions, no network."""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src.config import Config
from src.catalog import open_catalog
from src.absa.context_model import load_model
from src.absa.contextual import _candidate_scan,_local_decision,_predict,prepare_work
from src.absa.extractor import extract_mentions
from src.absa.taxonomy import category_for
from src.absa.aggregator import aggregate
from src.task2_review_store import SQLiteReviewStore

def metrics(c):
    c=dict(c);p=c.get("tp",0)/max(1,c.get("tp",0)+c.get("fp",0));r=c.get("tp",0)/max(1,c.get("tp",0)+c.get("fn",0))
    return {**c,"precision":round(p,4),"recall":round(r,4),"f1":round(2*p*r/max(1e-12,p+r),4)}

def evaluate_set(filename):
    model=load_model();assert model is not None
    store=SQLiteReviewStore(Config.CATALOG_PATH)
    cases=json.loads((ROOT/"evaluation/absa"/filename).read_text(encoding="utf8"))["cases"]
    ids={c["product_id"] for c in cases};products=open_catalog().get_products(ids)
    rows={pid:{r["comment_id"]:r for r in store.get(pid).reviews} for pid in ids}
    total={"previous":Counter(),"contextual":Counter()};details=[];methods=Counter()
    for c in cases:
        actual=rows[c["product_id"]][c["comment_id"]]
        if c["quote"] not in (actual.get(c["field"]) or ""):raise ValueError("Lost literal source")
        product=products[c["product_id"]];category=category_for(product)
        row={"product_id":c["product_id"],"comment_id":c["comment_id"],c["field"]:c["quote"]}
        expected={tuple(x) for x in c["gold"]}
        old={(m.aspect_id,m.polarity) for m in extract_mentions(row,category) if m.polarity!="unknown"}
        units,*_=_candidate_scan({row["comment_id"]:row},category,product)
        new=set()
        for u,pr in zip(units,_predict(model,units)):
            signs,method,why=_local_decision(u,pr,model)
            new.update((u.aspect_id,sign) for sign in signs if sign!="unknown")
            if method:methods[method]+=1
        for k,ps in (("previous",old),("contextual",new)):
            total[k].update(tp=len(expected&ps),fp=len(ps-expected),fn=len(expected-ps),cases=1,exact=int(ps==expected))
        details.append({"id":c["case_id"],"expected":sorted(expected),"previous":sorted(old),"contextual":sorted(new)})
    return {**{k:metrics(v) for k,v in total.items()},"methods":dict(methods),"cases":details}

def evaluate():
    pid=763293;batch=SQLiteReviewStore(Config.CATALOG_PATH).get(pid);p=open_catalog().get_products([pid])[pid]
    started=perf_counter();result,w=prepare_work(batch,"ویژگی‌های خوب و بد پرتکرار این محصول چیست؟",product=p,use_cache=False)
    index=aggregate(w.rows,w.mentions,pid,w.denominator,w.category);price=index["price"]
    quality=index["quality"];auth=index["authenticity"]
    checks={"comparative_reference_not_negative":2133055 not in price["negative_ids"],
      "comparative_reference_not_price":2133055 not in price["mentioned_ids"],
      "actual_lower_price_positive":13166033 in price["positive_ids"] and 13166033 not in price["negative_ids"],
      "previous_brand_fake_not_ascribed":13166033 not in auth["negative_ids"],
      "negated_fault_positive":6885596 in quality["positive_ids"] and 6885596 not in quality["negative_ids"],
      "overall_praise_preserved":any(x["comment_id"]==2133055 and x["polarity"]=="positive" for x in w.overall)}
    # Exact real examples reported by the user, not independent test data.
    report={"model":load_model().meta,"existing_dev":evaluate_set("annotated_statements.json"),
            "existing_diagnostic":evaluate_set("random_review_audit.json"),
            "old_verification_reused":evaluate_set("random_review_verification.json"),
            "new_small_verification":evaluate_set("contextual_verification.json"),
            "user_reported_example":{"product_id":pid,"reviews":len(w.rows),"checks":checks,"seconds":round(perf_counter()-started,3),
                                      "contextual":result["absa"]["contextual"]},"live_api_calls":0}
    return report
if __name__=="__main__":
    data=evaluate()
    outfile=ROOT/"reports/absa/contextual_evaluation.json"
    outfile.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:{x:data[k][x] for x in ("previous","contextual")} for k in ("existing_dev","existing_diagnostic","old_verification_reused","new_small_verification")},ensure_ascii=False,indent=2))
    print(data["user_reported_example"]["checks"])
    assert all(data["user_reported_example"]["checks"].values())
