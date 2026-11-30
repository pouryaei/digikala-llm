# چه چیزهایی را در GitHub قرار دهیم؟

پیشنهاد: مخزن Git برای کد و مستندات باشد؛ دادهٔ اجرایی و بستهٔ کامل را در مخزن عادی commit نکنید. برای اعضای مجاز تیم، بستهٔ کامل را جدا از Git history نگه دارید. انتشار عمومی داده، نمونه‌های واقعی و وزن‌ها تنها در صورت داشتن مجوز بازنشر و رعایت حریم خصوصی مناسب است؛ انتشار این موارد در بستهٔ محلی، به معنی مجوز انتشار عمومی نیست.

| دسته | چه کار کنیم؟ |
| --- | --- |
| کد محصول | `app.py`، `absa_ui.py`، `ui_services.py`، `ml_service.py`، `src/`، `bonus/`، `recommendation_ml/`، `phase4_llm/`، ماژول‌های مقایسه/جست‌وجو/تحلیل، ورودی‌های API و اسکریپت‌های اجرا را بعد از بازبینی تنظیمات منتشر کنید. |
| ساخت و بازتولید | `requirements*.txt`، `launch_local.py`، `RUN_FOROUHAR_*.bat`، `scripts/`، `tests/`، `README.md`، `START_HERE_FA.md`، `.gitignore` و `.streamlit/config.toml` را بگذارید. مستندات، نمونهٔ مصنوعی و معیارهای تجمیعیِ بدون دادهٔ شخصی را بگذارید. |
| مدل‌ها | برای اجرای کامل بدون آموزش، نسخه‌های هماهنگ مدل و گزارش/manifest مربوط را در بستهٔ مجاز جداگانه نگه دارید: `m2_outputs/active_model.json`، `m2_outputs/best_model.joblib`، `bonus_artifacts/adapted_head.npz`، `bonus_artifacts/contextual_absa/`، `m2_outputs/xgboost/` و مدل تنظیم‌شدهٔ `reports/bonus/hyperparameter_search/tuned_candidate.joblib`. فایل‌های کوچک و مجاز را می‌توانید آگاهانه در Git بگذارید، ولی وزن/گزارش و hashها را از نسخه‌های مختلف مخلوط نکنید. |
| داده و شاخص | `storage/`، `data/analytics_100000/`، `processed_repo_based/`، دادهٔ خام، دیتابیس‌ها/Parquetها و `bonus_artifacts/retrieval/` را در Git معمولی نگذارید؛ خارج از مخزن و با مجوز کافی توزیع کنید. |
| گزارش‌های واقعی | قبل از انتشار `reports/`، `evaluation/` و notebookها، متن نظر، نقل‌قول، شناسه‌ها و خروجی سلول‌ها را بررسی کنید. `qa_evidence.csv`، `human_reviews.csv`، `human_review_template.csv`، `ml_replay.csv` و `test_predictions.csv` را یکجا بدون بازبینی عمومی نکنید. نمودار/جدول تجمیعی بی‌نام مناسب‌تر است. |
| تنظیمات و رازها | `.env`، `.streamlit/secrets.toml`، کلید API/رمز، گواهی خصوصی، فایل‌های آزمایشی شخصی مثل `check_api.py`، توکن و لاگ مصرف را **هیچ‌جا عمومی نکنید**. از `.env.example` فقط نمونهٔ بی‌کلید و بدون آدرس خصوصی منتشر کنید. |
| خروجی محلی | `bonus_state/`، cache، دادهٔ داوری، لاگ، محیط مجازی، `__pycache__/`، `.pytest_cache/` و ZIP کامل یا اصلاحیه را commit نکنید. |

در بستهٔ اجرایی، مسیر پیش‌فرض درگاه تیم برای سازگاری دست‌نخورده است. اگر URL درگاه برای انتشار عمومی مجاز نیست، پیش از stage عمومی، نشانی تیم را در `.env.example`، `phase4_llm/llm_client.py`، `qbc13_day1/probe.py` و مستندات/مشخصات پروژه با یک نمونهٔ عمومی امن یا placeholder جایگزین کنید و URL واقعی را فقط در تنظیمات محلی قرار دهید. این کار با حذف کلید متفاوت است؛ هیچ کلید واقعی در نسخهٔ تحویلی نیست.

آرشیو کامل شامل دادهٔ ۱۰۰ هزار محصول، مدل و index است. GitHub فایل بالاتر از 100 MiB را در Git عادی نمی‌پذیرد. اگر **مجوز اشتراک همهٔ محتوای بسته** را دارید، آن را به‌عنوان asset یک GitHub Release (یا فضای دسترسی‌محدود تیم) بارگذاری کنید، نه با git add. حد هر asset در GitHub Release کمتر از 2 GiB است. در حالت مخزن فقط‌کد، clone بدون دیتابیس/مدل‌های مجاز اضافی جای بستهٔ اجرایی کامل را نمی‌گیرد.

## قبل از commit

از پوشهٔ ریشهٔ مخزن موجود، مسیرها را با درخت واقعی repo تطبیق دهید و به‌جای git add . ابتدا فقط فایل‌های بازبینی‌شده را stage کنید:

```powershell
git status --short
git branch --show-current
git remote -v
git check-ignore -v -- .env .streamlit/secrets.toml storage/catalog.sqlite3 data/analytics_100000/reviews.parquet
git ls-files -- .env .streamlit/secrets.toml check_api.py storage data bonus_state
git add -- app.py ui_services.py src/review_context.py launch_local.py tests/test_review_context_prediction.py .gitignore docs/REVIEW_CONTEXT_PREDICTION_FA.md docs/GITHUB_PUBLISHING_FA.md
git diff --cached --name-only
git diff --cached --stat
```

اگر نسخه‌های قبلیِ اصلاحیه‌ها را هنوز commit نکرده‌اید، تغییرات دیگر مانند `src/absa/`، `bonus/dashboard.py`، `absa_ui.py` و آزمون‌هایشان را نیز پس از مرور diff اضافه کنید. .gitignore فایل از قبل tracked را حذف یا از تاریخچه پاک نمی‌کند. اگر فایل فقط اشتباهی stage شده، آن مسیر را با `git restore --staged -- <file>` از stage خارج کنید. اگر کلید واقعی قبلاً افشا شده، ابتدا آن را غیرفعال/تعویض کنید؛ صرف حذف فایل یا افزودن به ignore کافی نیست. قبل از بازنویسی تاریخچه با تیم هماهنگ کنید.

منابع رسمی: [محدودیت فایل](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)، [Release](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)، [نادیده گرفتن فایل‌ها](https://docs.github.com/en/get-started/git-basics/ignoring-files)، [افشای راز](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository).
