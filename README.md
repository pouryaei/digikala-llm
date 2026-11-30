> **نسخهٔ یکپارچهٔ `Forouhar_Professional_ABSA_Final.zip`:** اصلاحات جست‌وجو، نفی، تحلیل زمینه‌محور، ارتباط ویژگی، جمع‌بندی نسبت شواهد و نمایش آزمایشگاه در کنار [برداشت زمینه‌محور از یک نظر](docs/REVIEW_CONTEXT_PREDICTION_FA.md) در یک بسته ارائه شده‌اند. برای اجرا [راهنمای شروع](START_HERE_FA.md) و برای انتشار [راهنمای GitHub](docs/GITHUB_PUBLISHING_FA.md) را ببینید.

> **Contextual ABSA update — applied to Forouhar_Professional_ABSA_Final:** locally trained aspect-conditioned Transformer + explicit target scope + optional validated LLM extraction. See [راهنمای معماری و نصب](docs/CONTEXTUAL_ABSA_FA.md). The ZIP updates an existing installation; it does not replace the 100K data or XGBoost artifacts. Earlier ABSA/search/negation fixes are included.

> **ABSA release (based on Forouhar_Professional_QueryUnderstanding_Final):** the product review chat now runs category-aware, full-product aspect/sentiment analysis by default. See [راهنمای معماری و ارزیابی ABSA](docs/ABSA_IMPLEMENTATION_FA.md). Run `python launch_local.py --check`, then `python launch_local.py --port 8506` if 8505 is in use. No API key or extra model download is required. The previous QA contracts remain available via `analysis_mode="legacy"`.

> **Forouhar Professional — Multi-Agent Shopping Companion:** See [راهنمای اجرای نسخه جدید](START_HERE_FA.md) and [معماری همراه خرید](docs/SHOPPING_COMPANION_FA.md). Launch: `python launch_local.py --check` then `python launch_local.py` (port 8505). Existing features and data remain intact. New: [Query Understanding Agent](docs/QUERY_UNDERSTANDING_FA.md) · [Git push guide](docs/GIT_PUSH_FA.md).

# فروهر | نسخه نهایی 100K و بهترین مدل + امکانات امتیازی

دستیار خرید و تحلیل دیجی‌کالا با جست‌وجوی فارسی، پاسخ مستند به نظرهای واقعی،
مقایسه محصولات، تحلیل مدیران و پیش‌بینی سه‌کلاسه پیشنهاد خرید. این نسخه
همان ظاهر صورتی‌ـ‌آبی، داده‌های ۱۰۰ هزار محصول، ماژول مقایسه، تحلیل مدیران
و نتایج تاریخی را حفظ می‌کند. مدل نهایی، Logistic Regression با Head Fine-tuning
و بردارساز Character TF-IDF ثابت است. مدل‌های LR اولیه، LR تنظیم‌شده و XGBoost
با وزن‌ها و گزارش‌های واقعی برای مقایسه حفظ شده‌اند. به‌روزرسانی گراف QA و
مانیتورینگ نیز در همین ZIP ادغام شده است؛ هیچ بسته Update دیگری لازم نیست.

## اجرای نسخه امتیازی (پیشنهادشده)

~~~powershell
python -m pip install -r requirements.txt
.\RUN_FOROUHAR_FINAL.bat
~~~

آدرس http://localhost:8505 را باز کنید و تب اصلی «آزمایشگاه شواهد و امتیازی» را انتخاب کنید.
راهنمای اجرا: START_HERE_FA.md. جزئیات: docs/BONUS_GUIDE.md و
docs/QA_GRAPH_MONITORING_FA.md. requirements.txt شامل SDKهای LangGraph و
Langfuse است. استفاده از سرور Langfuse و LLM بیرونی اختیاری است؛ حالت محلی
بدون API و بدون پرداخت اجرا می‌شود.

## ۱. اجرای نسخه نهایی در Windows / VS Code

از ریشه پروژه (پوشه دارای `app.py`) اجرا کنید؛ محیط Python 3.12 برای مدل
تحویلی توصیه می‌شود. نسخه‌های وابستگی در فایل‌های requirements ثبت شده‌اند.

```powershell
python -m pip install -r requirements.txt
```

- **بسته کامل 100K:** فایل‌های `storage/` و `data/analytics_100000/` همراه بسته‌اند.
  نیازی به دانلود دیتاست، آموزش دوباره مدل یا ساخت دوباره ایندکس نیست.
- **بسته سبک کد / GitHub:** داده و ایندکس عمداً وارد Git نمی‌شوند. اگر نسخه قبلی
  `Forouhar_100K_Final.zip` را دارید، با دستور زیر فقط داده‌های همسان را
  با کنترل SHA-256 بازیابی کنید (هیچ کد یا مدل قبلی روی نسخه جدید کپی نمی‌شود):

```powershell
python scripts/restore_100k_assets.py --archive "D:\path\to\Forouhar_100K_Final.zip"
```

اگر فایل قبلی را ندارید، مراحل بخش ۲ را برای بازسازی از داده اصلی دنبال کنید.

```powershell
.\RUN_FOROUHAR_100K.bat
```

در مرورگر: http://localhost:8503

اجرای مستقیم نیز امکان‌پذیر است:

```powershell
python -m streamlit run app.py --server.port 8503
```

در حالت پیش‌فرض هیچ درخواست پولی ارسال نمی‌شود. رابط دارای شش تب اصلی مستقل است: همراه خرید هوشمند، جست‌وجو و کشف محصول، مقایسهٔ محصولات، دستیار تحلیلی کالا (RAG)، داشبورد و پیش‌بینی رضایت، و آزمایشگاه شواهد و امتیازی. نقطه ورود
اصلی فقط `app.py` است؛ `qbc13_day1/` و نوت‌بوک‌های `day2/` آزمایش‌های
تاریخی‌اند، نه سرویس نهایی.

## ۲. بخش اول پروژه: داده و بازتولید پیش‌پردازش

منبع ثابت رسمی:
[دیتاست و revision اعلام‌شده پروژه](https://huggingface.co/datasets/RadeAI/Digikala_comments_products/tree/89c3133b169c8d3793db8834f56f32fee33d9db0).

| داده | خام | پس از پاک‌سازی |
|---|---:|---:|
| محصولات | 1,283,496 | 948,352 |
| نظرات | 6,156,289 | 6,151,303 |

این شمارش‌ها در خروجی اجراشده `docs/QBC13_EDA_and_Cleaning.ipynb`
ثبت شده‌اند. قواعد مقادیر گمشده، حذف تکرار، نرمال‌سازی متن فارسی، متن خام
برای استناد، قیمت پرت، برچسب‌های متناقض و تقسیم گروهی مدل در همان نوت‌بوک
توضیح داده شده‌اند. منطق پاک‌سازی عوض نشده است.

برای بازسازی از صفر، دو CSV رسمی را در `digikala/` یا `data/` قرار
دهید. نوت‌بوک بالا را در Jupyter/VS Code باز کنید؛ سلول نصب، وابستگی‌های
EDA را آماده می‌کند. اگر لازم است `DATA_DIR` و `OUTPUT_DIR` را برای
مسیر خود تنظیم کنید، سپس Run All بزنید. خروجی شامل این فایل‌هاست:

- `products_clean.parquet`، `comments_clean.parquet` و `preprocessing_report.json`
- `recommendation_train.parquet`، `recommendation_validation.parquet` و `recommendation_test.parquet`

```powershell
python build_100k.py --data-dir ".\digikala\processed_repo_based" --limit 100000
```

مسیر را با OUTPUT_DIR واقعی نوت‌بوک عوض کنید؛ اسکریپت مسیرهای رایج را
بدون `--data-dir` نیز تشخیص می‌دهد. فقط در صورت نیاز به ساخت دوباره داده
اجرا کنید. این نمونه با ترتیب قطعی هش شناسه محصول از میان محصولات دارای
نظر متنی انتخاب می‌شود و تمام نظرات تمیز محصولات منتخب را نگه می‌دارد:
**۱۰۰٬۰۰۰ محصول، ۱٬۸۷۴٬۴۵۷ نظر** در نسخه داده موجود. این نمونه نماینده
محصولات بدون نظر نیست. سازنده جدید گزارش پیش‌پردازش و هش فایل‌های ورودی
را ثبت می‌کند و revision نامعلوم را به‌عنوان تأییدشده معرفی نمی‌کند.

## ۳. بخش دوم پروژه: قابلیت‌های سیستم

| قابلیت | مسیر اصلی |
|---|---|
| جست‌وجو و کشف محصول | `src/search_qa.py`، `src/bm25_index.py`، `src/rag_query.py`، `src/product_preferences.py` |
| پاسخ مستند از نظرات | `src/rag.py`، `src/review_qa.py`، `src/task2_evidence_selector.py` |
| تولید زبانی اختیاری | `phase4_llm/` و `scripts/validate_live_qa.py` |
| مقایسه ۲ تا ۵ کالا | `src/rag.py` و `src/dashboard_rag.py` |
| تحلیل مدیران | `manager_analytics/`، `manager_dashboard.py`، `analytics_service.py` |
| نقطه ورود یکپارچه | `app.py`، `ui_services.py` |

### جست‌وجو: نمونه‌های رسمی

- «یک کیف برای استفاده‌ی روزمره می‌خوام که خیلی گرون نباشه و خریدارها هم ازش راضی باشن.»
- «چند وسیله‌ی کاربردی برای سفر معرفی کن که نظر کاربران درباره‌شون خوب باشه.»
- «هدفون با رضایت کاربران»
- «ساعت ضد آب تا ۵ میلیون»

جست‌وجوی معمولی همچنان BM25 است. فقط وقتی کاربر ترجیح قیمت/رضایت را بیان
می‌کند، تا ۱۰۰ گزینه مرتبط بازرتبه‌بندی می‌شوند. ابتدا شواهد مثبت
(حداقل ۵۰٪ پیشنهاد خرید در بین برچسب‌های معتبر، یا امتیاز دست‌کم ۷۰ از ۱۰۰
با دو رأی در نبود برچسب) در اولویت‌اند. امتیاز رضایت هموارشده
`(recommended + 2) / (valid_labels + 4)` از برتری افراطی یک نظر مثبت
جلوگیری می‌کند. در نبود برچسب از امتیاز محصول با وزن تعداد آرا استفاده
می‌شود. قیمت نسبی از جایگاه قیمت ثبت‌شده میان گزینه‌های مرتبط به دست
می‌آید. برای یک ترجیح، وزن ارتباط ۰٫۵۵ و ترجیح ۰٫۴۵؛ برای هر دو ترجیح،
وزن‌های ارتباط، رضایت و ارزان‌بودن به‌ترتیب ۰٫۵، ۰٫۳ و ۰٫۲ هستند.
فیلترهای صریح دسته، برند و قیمت قبل از رتبه‌بندی اعمال می‌شوند.

برای درخواست عمومی سفر از دسته‌های واقعی لوازم سفر/کمپینگ استفاده می‌شود؛
برای کیف روزمره، دامنه کیف‌های زنانه/مردانه است. اگر ویژگی کاربری در
عنوان‌ها قابل تأیید نیست، گزینه هم‌نوع فقط با توضیح محدودیت نمایش داده
می‌شود؛ مشخصات فیزیکی یا سازگاری با لپ‌تاپ حدس زده نمی‌شود.

**واحد قیمت:** ستون Price در منبع با واحد صریح مستند نشده است؛ مبلغ خام
حفظ شده و هیچ تبدیل حدسی انجام نمی‌شود. فیلترهای فرم به واحد ثبت‌شده‌اند.
اگر درخواست عددی واحد پول نداشته باشد و واحد منبع نامشخص باشد، فیلتر در
واحد ثبت‌شده با اعلان روشن اعمال می‌شود. مبلغ صریح تومان/ریال فقط بعد از
تأیید واحد منبع قابل تبدیل است. پس از تأیید، در فایل محلی `.env` مقدار
`QBC13_SOURCE_PRICE_UNIT` را `rial` یا `toman` بگذارید؛ در غیر این صورت
خالی بماند. قیمت‌ها تاریخی‌اند، نه قیمت روز.

### پاسخ‌گویی با شواهد، مقایسه و تحلیل

در جست‌وجو «کفش پیاده روی مردانه مدل adi-super رنگ طوسی» را پیدا کنید
(شناسه 1696173، ۲۰۰ نظر). روی پرسش از نظرات بزنید و بپرسید «ایرادهای
پرتکرار این محصول چیست؟». پاسخ و شناسه/متن شواهد فقط از همان محصول
نمایش داده می‌شوند. برای مقایسه شناسه دوم 2896502 را اضافه کنید.
در داشبورد، دسته «کفش مردانه» را انتخاب کنید؛ چهار نوع پرسش مدیران شامل
شکایت، ویژگی نامطلوب، محصولات پرنظر کم‌پیشنهاد و مقایسه برندهاست.

### دستیار حرفه‌ای و API انتخابی

فقط یک سیاست خودکار داریم: cache معتبر، مسیریاب محلی، سرویس محلی
و مدل زبانی صرفاً در صورت نیاز و رضایت همان درخواست. دکمه دستیار
حرفه‌ای در بالای Streamlit همان زیرتب مسیریاب و مانیتورینگ را باز
می‌کند. تب‌های تخصصی قبلی محلی‌اند. سقف مشترک router/generation/repair
دو تلاش است. requirements.txt شامل SDK موجود است. کلید گروه فقط
در QBC13_API_KEY محلی قرار می‌گیرد.

راهنمای کامل ساختار و ترتیب فایل‌ها: docs/PROFESSIONAL_IMPLEMENTATION_FA.md.
با دستور زیر منطق سیاست را بدون تماس پولی بازتولید کنید:

```powershell
python -X utf8 -m bonus.evaluate_professional
```

گزارش کنترل‌شده کیفیت یا هزینه مدل واقعی را اندازه نمی‌گیرد.

## ۴. بخش سوم پروژه: پیش‌بینی recommendation_status

### انتخاب بهترین مدل نهایی

چهار مدل ذخیره‌شده روی همان Validation و Test با منبع کامل M1 دوباره
اجرا شدند. اعداد قبلی دقیقاً بازتولید شدند. رتبه و انتخاب نهایی بر اساس
Validation Macro F1 است، نه Test. مدل منتخب با فایل وزن موجود اجرا می‌شود؛
آموزش مجدد در این نسخه انجام نشده است.

| مدل | Validation Macro F1 | Test Macro F1 | Test Accuracy |
|---|---:|---:|---:|
| LR + Head Fine-tuning (منتخب) | 70.52% | 69.23% | 81.63% |
| Logistic Regression اولیه | 68.66% | 67.91% | 78.31% |
| LR + Hyperparameter Search | 67.79% | 67.82% | 78.84% |
| XGBoost + Hyperparameter Search | 67.24% | 66.98% | 77.96% |

Train نمونهٔ قبلی: 53,716 نظر؛ Validation: 15,846؛ Test ثابت: 15,000.
هم‌پوشانی محصول، شناسه نظر و کلید متن بین نمونه splitها صفر است. همه مدل‌ها
روی همان Validation و Test مقایسه شده‌اند؛ حجم و متن آموزش تاریخی لزوماً
یکسان نیست. Test قبلاً مشاهده شده و آزمون کور جدید نیست.

مدل منتخب شامل m2_outputs/best_model.joblib برای بردارساز TF-IDF و
bonus_artifacts/adapted_head.npz برای وزن و bias است. فایل پیکربندی
m2_outputs/active_model.json مدل فعال را مشخص می‌کند. رابط پیش‌بینی
از همین مدل استفاده می‌کند. گزارش کامل در reports/final_model/report.json،
نتایج CSV و پیش‌بینی‌های آزمون کنار آن هستند.

اجرای دسته‌ای مدل منتخب روی همه 1,874,457 نظر همراه بسته:

~~~powershell
python -X utf8 -m recommendation_ml.predict_dataset
~~~

برای داده کامل خودتان:

~~~powershell
python -X utf8 -m recommendation_ml.predict_dataset --input "D:\path\to\comments_clean.parquet" --output results/all_comments_predictions.csv
~~~

CSV و Parquet پشتیبانی می‌شوند؛ داده به صورت دسته‌ای خوانده و پیش‌بینی
هر نظر با ID، برچسب، احتمال‌ها و علت رد ورودی در CSV ذخیره می‌شود. اگر
اسامی ستون متفاوت‌اند از --text-column و --title-column استفاده کنید.
این خروجی inference است، نه سنجش دقت روی داده دیده‌نشده. فایل ورودی و
خروجی قبلی بازنویسی نمی‌شوند. --limit 10000 برای اجرای آزمایشی اختیاری است.

برای بازتولید مقایسه چهار مدل روی منبع کامل M1 بدون بازآموزی:

~~~powershell
python -X utf8 -m recommendation_ml.select_final_model --source-archive "D:\path\to\Forouhar_M1_Complete.zip" --output-dir reports/final_model_rerun
~~~

برای آموزش دوباره XGBoost به عنوان آزمایش جداگانه:

~~~powershell
python -X utf8 -m recommendation_ml.train_xgboost --source-archive "D:\path\to\Forouhar_M1_Complete.zip" --output-dir m2_outputs/xgboost_rerun --threads 5
~~~

نتایج هشت ترکیب LR، هشت ترکیب XGBoost و آزمایش‌های Head تکمیلی همچنان
در جای اصلی خود موجودند.

### مدل Logistic Regression تاریخی (برای مقایسه)

مدل تحویلی تاریخی دست‌نخورده در `m2_outputs/best_model.joblib` باقی مانده است.
مدل تاریخی: Character TF-IDF (2–5 grams، حداکثر 200,000 ویژگی،
min_df=2، sublinear_tf=True) + Logistic Regression
(class_weight=balanced، max_iter=1000، C=1، lbfgs). متن ورودی فقط
`text_title_body` است؛ امتیاز، فروشنده، شناسه و برچسب به مدل داده نمی‌شوند.

| معیار آزمون ثبت‌شده | مقدار |
|---|---:|
| تعداد | 15,000 |
| Macro F1 | 0.679079 |
| Accuracy | 0.783133 |

تطبیق همه ۱۵٬۰۰۰ شناسه و برچسب با منبع کامل قبلی و اجرای دوباره همین
مدل بر اساس `text_title_body` انجام شده است: ۱۵٬۰۰۰ پیش‌بینی از ۱۵٬۰۰۰
دقیقاً یکسان. سرویس ورودی اکنون مانند EDA، عنوان و بدنه را نرمال، فیلد
کاملاً یکسان را حذف و با جداکننده ` . ` ترکیب می‌کند. چهار ورودی
نامعتبر طبق سیاست قبلی رد می‌شوند و ۱۴٬۹۹۶ ورودی معتبر با نتیجه ثبت‌شده
کاملاً تطابق دارند. شواهد: `reports/model_replay_complete.json`.

برای تکرار replay روی همه داده کامل قبلی (بدون آموزش):

```powershell
python -X utf8 -m recommendation_ml.replay_recorded --source-archive "D:\path\to\Forouhar_M1_Complete.zip"
```

برای آموزش جدید همان تنظیمات استخراج‌شده از مدل ذخیره‌شده، ابتدا سه فایل
ثابت خروجی EDA را داشته باشید. اسکریپت جدید قبل از آموزش عدم هم‌پوشانی
محصول، شناسه نظر و کلید متن را کنترل می‌کند و هر سه کلاس را بررسی می‌کند.

```powershell
python -m recommendation_ml.train_final --data-dir ".\digikala\processed_repo_based" --dry-run
python -m recommendation_ml.train_final --data-dir ".\digikala\processed_repo_based" --output-dir m2_outputs/retrained
```

آموزش روی train، مقایسه با Majority Baseline روی validation و ارزیابی
نهایی Macro F1 روی test انجام می‌شود. فایل مدل، پیش‌بینی‌ها، گزارش کلاس‌ها،
ماتریس خطا، هش ورودی‌ها و تنظیمات در پوشه جدا ثبت می‌شوند. این اسکریپت
تنظیمات مشاهده‌شده مدل را بازتولید می‌کند؛ اجرای کامل آموزش جدید روی
سه فایل اصلی در این اصلاح انجام نشده و مدل اصلی را بازنویسی نمی‌کند.
مجموعه ۱۰۰ هزار محصولی جایگزین سه split آموزش نیست.
`notebook/01_recommendation_classification_baseline.ipynb` آزمایش قدیمی
مدل واژه‌ای است و نباید برای جایگزینی مدل اصلی اجرا شود.

برای حفظ سازگاری استفاده از نسخه آموزشی گزارش‌شده scikit-learn=1.9.1
در محیط نهایی توصیه می‌شود؛ تست Replay در محیط بررسی با 1.8.0 نیز
پیش‌بینی‌های برابر داد (هشدار اختلاف نسخه وجود داشت).

## ۵. بررسی و ارزیابی

```powershell
python -X utf8 scripts/validate_sections_1_3.py
python -X utf8 scripts/check_rag.py
python -X utf8 evaluation/run_evaluation.py
```

فایل `reports/sections_1_3_validation.json` عمداً گزارش بازآزمایی
مستقل سطح سرویس روی همین داده ۱۰۰ هزار محصولی است. نتیجه دقیق، تفاوت
موارد ارزیابی جست‌وجو، صحت شواهد و وضعیت وابستگی‌ها در آن ثبت شده است.
بازآزمایی: ۴۷ از ۴۷ فهرست رتبه‌بندی قبلی بدون تغییر، ۲۹ از ۲۹ پاسخ قبلی منطبق، ۸۵ شاهد با انتساب صحیح به محصول، ۳ سناریوی مقایسه موفق. ۴۹ تست انتخاب‌شده آفلاین موفق و ۲ تست وابسته به DuckDB رد اجرا شدند. تست مرورگر Streamlit/تحلیل DuckDB در محیط بررسی به دلیل نبود وابستگی‌ها تکرار نشد؛ فایل‌های آن بخش و داده‌ها دست‌نخورده‌اند.

تست‌های جدید مستقل:
`tests/test_search_preferences.py` و `tests/test_train_final.py`.
فایل‌های `evaluation/results/final/` و PDFهای گزارش/ارائه خروجی ارزیابی
نسخه پیش از این اصلاح‌اند و عمداً بازنویسی نشده‌اند؛ برای نتایج جدید
ارزیابی کامل را اجرا کنید. پیش‌فرض ارزیاب آفلاین است و نتیجه جدید در
`evaluation/results/rerun/` ذخیره می‌شود. برای ارزیابی زنده و داوری انسانی
به مسیر opt-in و `evaluation/judge_rubric_fa.md` مراجعه کنید.

## ۶. نکات تحویل

- داده و ایندکس همراه بسته کامل از همان نسخه معتبر قبلی بازیابی و هش آن‌ها
  بررسی شده؛ در بسته سبک فقط کد/مدل/گزارش‌ها هستند.
- ظاهر، چیدمان، عکس‌ها و فونت رابط تغییر نکرده‌اند؛ فقط توضیح معیارهای
  اعمال‌شده در نتیجه جست‌وجو اضافه شده است.
- تحلیل مدیران و مقایسه بدون تغییر معماری باقی مانده‌اند.
- فایل .env واقعی یا کلید API را وارد Git نکنید. حالت آفلاین هیچ Token
  یا هزینه API ندارد.
- معماری Dense/Hybrid اختیاری است؛ نسخه 100K فعلی BM25 است و نمایه
  برداری ناقص به عنوان نسخه نهایی معرفی نمی‌شود.


## امکانات امتیازی

راهنما و نتایج واقعی: docs/BONUS_GUIDE.md، reports/bonus/defense_fa.md.
مدل اولیه و Head تکمیلی قبلی تغییر نکرده‌اند.

در نسخه نهایی، جدول رتبه‌بندی، نمودارهای چهار مدل، جزئیات عملکرد هر کلاس،
ماتریس خطا، جست‌وجوی تنظیمات LR و XGBoost و اجرای چهار پیش‌بینی روی یک
نظر تازه در زیرتب «مدل و آموزش تکمیلی» از تب «آزمایشگاه شواهد و امتیازی»
دیده می‌شوند. تب سوم نیز معیارهای مدل منتخب را نمایش می‌دهد.
گراف جدید QA و مانیتورینگ محلی در همین بسته قرار دارند. آزمون‌های واقعی
LangGraph انجام شده‌اند؛ اتصال به سرور زنده Langfuse و کیفیت LLM پولی
به تنظیم و آزمون کاربر نیاز دارند. گزارش‌های قبلی تاریخی هستند.
هیچ اسلاید جدیدی تولید نشده است.
