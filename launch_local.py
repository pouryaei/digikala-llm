"""Launch the complete Forouhar Professional release, with an optional readiness check."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REQUIRED = (
    "app.py", "absa_ui.py", "src/absa/service.py", "phase4_llm/absa_service.py",
    "src/review_context.py",
    "src/absa/contextual.py", "phase4_llm/contextual_absa_service.py",
    "bonus_artifacts/contextual_absa/weights.npz", "bonus_artifacts/contextual_absa/manifest.json",
    "storage/catalog.sqlite3", "storage/catalog_manifest.json",
    "storage/bm25_index.pkl", "storage/id_mapping.json",
    "data/analytics_100000/products.parquet", "data/analytics_100000/reviews.parquet",
    "bonus_artifacts/retrieval/manifest.json", "bonus_artifacts/retrieval/matrix.npz",
    "bonus_artifacts/retrieval/vectorizer.joblib", "bonus_artifacts/retrieval/ids.npy",
    "bonus_artifacts/adapted_head.npz", "m2_outputs/active_model.json",
    "m2_outputs/best_model.joblib", "m2_outputs/xgboost/model.ubj",
    "m2_outputs/xgboost/preprocessor.joblib", "m2_outputs/xgboost/report.json",
)


def check_files():
    missing = [n for n in REQUIRED if not (ROOT/n).is_file() or (ROOT/n).stat().st_size == 0]
    if missing:
        print("Missing release files:", *missing, sep="\n  ")
        return False
    return True


def readiness():
    try:
        import duckdb, streamlit, xgboost, sklearn
        from langgraph.graph import StateGraph
        from analytics_service import bundled_catalog_scope
        from src.catalog import open_catalog
        from recommendation_ml.model_registry import load_candidate
        from ml_service import predict_model
        from bonus.shopping.harness import ShoppingCompanion
        from bonus.shopping.schemas import ShoppingRequest
        scope = bundled_catalog_scope()
        if not scope or scope["product_count"] != 100000 or scope["review_rows"] != 1874457:
            raise ValueError("Packaged scope mismatch")
        if len(open_catalog().get_products([1696173, 2896502])) != 2:
            raise ValueError("Read-only catalogue unavailable")
        # Exercise both historical candidate and selected model, not just imports.
        for model in ("lr_adapted", "xgboost"):
            load_candidate(model)
            answer = predict_model(model, "کیفیت خوب بود و خرید را پیشنهاد میکنم")
            if not answer.get("valid"):
                raise ValueError("Local prediction failed")
        from src.review_context import interpret_review
        context = interpret_review("مداد خوبی بود ولی رنگش خیلی تنوع نداره، با این حال به قیمتش می‌ارزه")
        facets = {r["aspect_id"]: r["sentiment"] for r in context["aspects"]}
        if (context["profile"] != "positive_with_caveat" or context["recommendation_intent"] != "not_expressed"
                or facets != {"color_diversity": "negative", "price": "positive"}):
            raise ValueError("Mixed review context readiness failed")
        workflow = ShoppingCompanion(engine="langgraph", export=False)
        out = workflow.run(ShoppingRequest(query="کفش", product_ids=[1696173], allow_llm=False), record=False)
        if not out["state"]["validation"]["passed"] or out["state"]["decision"]["status"] != "recommended":
            raise ValueError("Shopping Companion readiness failed")
        noisy = workflow.run(ShoppingRequest(query="هدفنن", limit=4, allow_llm=False), record=False)["state"]
        if (noisy.get("query_understanding",{}).get("interpreted_search") != "هدفون"
                or noisy["decision"]["status"] != "recommended" or not noisy["validation"]["passed"]):
            raise ValueError("Query Understanding readiness failed")
        from src.rag import run_rag_pipeline
        analysis=run_rag_pipeline("ویژگی‌های خوب و بد پرتکرار این محصول چیست؟",3056743,
                                  source=ROOT/"storage/catalog.sqlite3",analysis_mode="contextual",generation_mode="extractive")
        if (analysis.get("status")!="answered" or analysis.get("meta",{}).get("api_attempts")!=0
                or analysis["absa"]["scanned_review_count"]!=199
                or not analysis["absa"]["positive_aspects"] or not analysis["absa"]["negative_aspects"]
                or not analysis["absa"]["contextual"]["transformer_available"] or not analysis["absa"]["contextual"]["transformer_evaluated"]):
            raise ValueError("ABSA readiness failed")
        from src.absa.contextual import prepare_work
        from src.absa.aggregator import aggregate
        from src.task2_review_store import SQLiteReviewStore
        actual=SQLiteReviewStore(ROOT/"storage/catalog.sqlite3").get(763293)
        _,work=prepare_work(actual,"ایرادهای پرتکرار این محصول چیست؟",product=open_catalog().get_products([763293])[763293])
        index=aggregate(work.rows,work.mentions,763293,work.denominator,work.category)
        if (2133055 in index["price"]["negative_ids"] or 13166033 in index["price"]["negative_ids"]
                or 13166033 not in index["price"]["positive_ids"] or 6885596 in index["quality"]["negative_ids"]):
            raise ValueError("Contextual referent readiness failed")
        print(f"PASS | {scope['product_count']:,} products | {scope['review_rows']:,} reviews | "
              f"Python {sys.version.split()[0]} | XGBoost {xgboost.__version__} | LangGraph | Contextual ABSA Transformer | Streamlit {streamlit.__version__}")
        return True
    except Exception as exc:
        print(f"FAIL | {type(exc).__name__}: check requirements, data release and model compatibility.")
        print("Install: python -m pip install -r requirements.txt")
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify bundled data, local models, shopping graph and ABSA; no API")
    parser.add_argument("--model", choices=("default","xgboost"), default="default",
                        help="Keep the selected Professional model or explicitly use XGBoost for existing prediction views")
    parser.add_argument("--port", type=int, default=8505)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    if sys.version_info < (3,11):
        parser.error("Use Python 3.11 or 3.12. Python 3.9 is not compatible with this release.")
    os.chdir(ROOT)
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT/".env", override=False)
    except ImportError:
        pass
    # Defaults only: preserve explicitly configured local data and Professional settings.
    os.environ.setdefault("QBC13_REVIEW_SOURCE", str(ROOT/"storage/catalog.sqlite3"))
    os.environ.setdefault("QBC13_ANALYTICS_DIR", str(ROOT/"data/analytics_100000"))
    os.environ.setdefault("QBC13_UI_SEARCH_MODE", "bm25")
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    if args.model == "xgboost":
        os.environ["DIGIKALA_MODEL_PATH"] = str(ROOT/"m2_outputs/xgboost/report.json")
    if not check_files():
        return 1
    if args.check:
        # A readiness check must not contact any gateway or tracing backend.
        os.environ["QBC13_API_KEY"] = ""
        os.environ["FOROUHAR_LANGFUSE_ENABLED"] = "0"
        return 0 if readiness() else 1
    print(f"Forouhar Professional: http://localhost:{args.port}")
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT/"app.py"),
                            "--server.address", "127.0.0.1", "--server.port", str(args.port),
                            "--server.headless", "true"], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
