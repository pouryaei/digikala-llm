# معماری همراه خرید هوشمند فروهر

## هدف و دامنه

این قابلیت افزونهٔ مستقل معماری Professional است، نه جایگزین موتور قبلی. کاتالوگ SQLite به‌صورت read-only، BM25 و Character TF-IDF + RRF موجود، EvidenceSelector و RequestBudget/ResultCache/Langfuse موجود دوباره استفاده می‌شوند. مسیر Dense/FAISS اختیاری قدیمی حفظ شده ولی ادعای فعال بودن آن در بستهٔ ۱۰۰ هزار داده وجود ندارد.

## ۱. عامل‌ها، ابزارها و State

```mermaid
flowchart TD
 A["Parse hard requirements"] --> U["Query Understanding Agent"]
 U --> B{"Intent and requirements valid?"}
 B -->|yes| C["Discovery: search and hard constraints"]
 B -->|clarify| F["Recommendation: rank or abstain"]
 C --> D{"Candidates?"}
 D -->|yes| E["Evidence: scoped review retrieval"]
 D -->|no| F
 E --> F
 F --> G["Adaptive highlight selection"]
 G --> H["Critic: independent verification"]
 H --> I{"Valid recommendation and price?"}
 I -->|yes| J["Human: preview"]
 I -->|no| K["Blocked"]
 J -->|approve| L["Local mock receipt"]
 J -->|reject| M["Cancelled"]
```

| عامل | ابزار | مسئولیت |
|---|---|---|
| Discovery | parse_requirements | درک درخواست، شناسه، بودجه، فیلدهای قطعی و اولویت‌ها |
| Query Understanding | understand_query (optional bounded router choice) | اصلاح عبارت جست‌وجو و درخواست توضیح در ابهام؛ حفظ محدودیت‌ها |
| Discovery | search_products / check_constraints | بازیابی محدود، واکشی حقایق واقعی، حذف گزینه نامنطبق |
| Evidence | retrieve_review_evidence | بازیابی نظرهای همان محصول، شواهد عین متن، شناسه نظر، پوشش موضوع |
| Recommendation | compute_priority_stats / rank_candidates | شمارش و رتبه‌بندی محلی، تصمیم یا اعلام ناکافی بودن شواهد |
| Recommendation | bounded LLM (optional) | انتخاب ID شواهد برای برجسته‌سازی، بدون اختیار تغییر رتبه/قیمت |
| Critic | validate_recommendation | خواندن مجدد حقایق، کنترل نقل‌قول و محصول، رتبه و تصمیم |
| Human Checkout | create_mock_order | فقط پس از تأیید صریح پیش‌نمایش؛ هیچ فراخوانی خرید یا پرداختی وجود ندارد |

State شامل user_profile، query_understanding، constraints، candidates، rejected، evidence، scores، decision، validation، checkout و trace است. Agent Harness با LangGraph واقعی، شاخه‌های clarification/no-match و fallback هم‌ارز Python اجرا می‌شود. هر ابزار schema ورودی/خروجی Pydantic، allowlist عامل، سقف فراخوانی، رویداد زمان/وضعیت و دسترسی محدود دارد. مدل زبانی ابزار اجرایی در اختیار ندارد.

فایل‌ها:
- `bonus/shopping/schemas.py` — قراردادهای ورودی، ابزار و خروجی
- `bonus/shopping/tools.py` — اتصال به داده و منطق رتبه‌بندی/اعتبار
- `bonus/shopping/query_understanding.py` — واژگان واقعی کاتالوگ، اصلاح املایی، ابهام و پرسش تکمیلی
- `bonus/shopping/evaluate_query_understanding.py` — آزمون ۲۰ سناریوی ثابت ورودی نامرتب
- `bonus/shopping/policy.py` — تصمیم امتیازی و hard gates
- `bonus/shopping/harness.py` — عامل‌ها، LangGraph، Cache، budget، trace
- `bonus/shopping/checkout.py` — ماشین حالت خرید آزمایشی
- `bonus/shopping/evaluation.py` — مقایسه راهبردها با پاسخ کنترل‌شده
- `bonus/shopping/dashboard.py` — صفحهٔ جدید
- `tests/test_shopping_companion.py` — regression و failure-path

## ۲. Adaptive Model Routing / Policy Engine

فرمول تاییدشده:

```
S = 0.35 * (1 - C) + 0.25 * Q + 0.30 * V - 0.10 * K
```

همه ویژگی‌ها در [0,1] اند؛ C اطمینان تقریبی محلی (نه احتمال کالیبره‌شده)، Q پیچیدگی ناشی از تعداد موضوع‌ها/شرط‌ها، V ارزش افزودهٔ مدل، K جریمهٔ نسبی هزینه و تاخیر. K برای LLM برابر 0.65 است (تخمین نسبی، نه دلار). S می‌تواند در حالت‌های خاص منفی باشد. در هر مرحله mode، model، S، ویژگی‌ها و دلیل ثبت می‌شود. 

- S < 0.25: محلی یا Rule-Based.
- 0.25 ≤ S ≤ 0.45: محلی با کنترل تکمیلی؛ برای Discovery می‌تواند Hybrid محلی باشد.
- S > 0.45: بررسی LLM فقط در مرحله مجاز (انتخاب عبارت از گزینه‌های محلی در Query Understanding یا انتخاب شواهد)، با پشتوانه کافی، رضایت صریح، مدل مجاز و budget در دسترس.
- Cache معتبر پیش از اجرای عامل‌ها. هویت Cache شامل نسخه سیاست، داده/mtime، فیلتر، اولویت، مدل، strategy، اجازه و دسترسی Gateway است؛ TTL ده دقیقه، ۳۲ نتیجه در هر session.
- مبلغ، شناسه، hard constraint، آمار، رتبه و Critic/Checkout هرگز به LLM واگذار نمی‌شوند. RequestBudget مشترک Professional حداکثر دو تلاش (در هر مرحلهٔ مجاز حداکثر یک). BoundedClient یک تلاش مستقل؛ خطا یا JSON نامعتبر در انتخاب شواهد به مسیر محلی و در رفع ابهام متن به سؤال تکمیلی بازمی‌گردد. پاسخ شکست‌خورده Cache نمی‌شود.
- گزینه مدل Recommendation از مدل compare حرفه‌ای (پیش‌فرض openai/gpt-4.1-mini) استفاده می‌کند. تعرفه اختیاری از تنظیمات موجود؛ قیمت نامعلوم با «نامشخص» نشان داده می‌شود و صفر ساختگی گزارش نمی‌شود. 
- فقط فرادادهٔ اجرای ابزار و تصمیم ذخیره می‌شود؛ نه پرسش، متن نظر، prompt یا کلید. مسیر Langfuse فقط با تنظیمات اختیاری پروژه فعال می‌شود.

## ۳. Evidence-Based Recommendation

قیدهای برند، دسته، بازه بودجه و شناسه و تطابق نوع محصول از کاتالوگ کنترل می‌شوند. واحد قیمت تأییدنشده، تعارض واحد و قید فنی غیرقابل‌احراز سبب حذف یا clarification می‌شود. حداکثر شش گزینه، حداکثر هشت شاهد یکتا برای هر گزینه؛ هر موضوع درخواستی دست‌کم دو نظر مرتبط و حداقل یک شاهد لفظی لازم دارد. شاهد هرگز از محصول دیگری گرفته نمی‌شود. داده خام با متن شاهد تطبیق داده می‌شود؛ برای حفظ پوشش چند موضوع در نظر کوتاه، excerpt عین فیلد واقعی گسترش یافته و در صورت نیاز همان موضوع جداگانه بازیابی می‌شود. 

امتیاز محلی:

```
satisfaction = (recommended + 2) / (valid_labels + 4)
aspect_signal = (positive + 1) / (positive + negative + 2)
priority_score = weighted mean of aspect_signal
support = min(1, log(1 + relevant_reviews) / log(31))
score = 0.25 * relevance + 0.30 * satisfaction + 0.30 * priority_score + 0.15 * support
```

اگر موضوعی انتخاب نشده باشد priority_score از satisfaction استفاده می‌کند. وزن اولویت ۱ تا ۵ است. عدم وجود نشانه مثبت/منفی به‌معنی عدم وجود مشکل نیست؛ سیگنال پیش‌فرض ۰.۵ و کنترل پوشش جداگانه است. شمارش موضوعی قاعده‌محور و هر نظر در یک موضوع/قطب یک بار شمرده می‌شود. امتیاز احتمال خرید موفق نیست. توصیه تنها میان گزینه‌های بازیابی‌شده معتبر است، نه تضمین بهترین محصول در کل دیجی‌کالا. 
LLM در مرحلهٔ توصیه فقط ID نقل‌قول‌ها و در مرحلهٔ درک درخواست فقط شمارهٔ گزینهٔ محلی را برمی‌گرداند؛ مدل نمی‌تواند رتبه، قیمت، متن شاهد یا ID واقعی را بسازد. Critic هر خروجی را با منابع و محاسبه‌های محلی کنترل می‌کند. اعتبارسنجی ساختاری به معنی داوری کامل معنایی انسانی نیست.

## ۴. Human-in-the-Loop Checkout

گراف فقط آماده‌بودن برای پیش‌نمایش را مشخص می‌کند و پایان می‌یابد. یک session خصوصی، محصول تأیید‌شده، مبلغ تاریخی ثبت‌شده، run ID و snapshot داده را به draft ID واحد پیوند می‌دهد. حداکثر ده دقیقه اعتبار دارد. تأیید باید boolean واقعی و روی همان پیش‌نمایش باشد. رد، درخواست تازه، تغییر داده یا انقضا به ایجاد رسید منجر نمی‌شود. تأیید تکراری همان رسید را برمی‌گرداند؛ رسید دوم ایجاد نمی‌شود. اطلاعات کارت بانکی و API خرید وجود ندارند.

## ۵. Evaluation Harness

`python -m bonus.shopping.evaluation` تمام ده سناریو را برای Local-Only، LLM-First و Adaptive با کاتالوگ واقعی بسته و LLM کنترل‌شده اجرا می‌کند. LLM-First حتی در آن ارزیابی نیز نمی‌تواند از کنترل‌ها عبور کند. معیارها: وضعیت مورد انتظار، محدودیت، grounding ساختاری، ثبات پاسخ تکراری، cache، تلاش شبیه‌سازی‌شده، تاخیر محلی و کنترل خرید انسانی. گزارش تولیدشده در `reports/bonus/shopping_evaluation.json` قابل مشاهده/بارگیری در Streamlit است. اجرای کنترل‌شده به معنی اندازه‌گیری کیفیت زبانی، مصرف واقعی Gateway یا هزینه واقعی نیست.

## ۶. حفظ بخش‌های قبلی

بدون تغییر فایل‌های داده، مدل و شاخص‌ها. CSS، فونت و عکس‌های قبلی حفظ شده‌اند. همراه خرید، جست‌وجو و مقایسه اکنون سه تب مستقل از شش تب اصلی هستند؛ سه بخش دیگر و میانبر دستیار حرفه‌ای نیز حفظ شده‌اند؛ میانبر تکراری همراه خرید حذف شده و این بخش از تب اصلی باز می‌شود. پیش‌فرض مدل ML همان انتخاب گذشته است؛ از `python launch_local.py --model xgboost` برای اجرای XGBoost استفاده کنید.

## ۷. درک درخواست نامرتب

راهنمای کامل در `docs/QUERY_UNDERSTANDING_FA.md` و مسیر Git در `docs/GIT_PUSH_FA.md` آمده است.
