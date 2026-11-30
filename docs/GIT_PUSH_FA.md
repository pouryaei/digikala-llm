# Git — ثبت و ارسال توسعهٔ Query Understanding (PowerShell)

نسخهٔ کامل پروژه را در یک پوشهٔ مستقل استخراج کنید. ابتدا مشخص کنید ریشهٔ Git روی لپ‌تاپ کجاست و تغییرات محلی بررسی شده‌اند:

```powershell
cd D:\goal\programming\quera\boot_camp\project3
git status -sb
git rev-parse --show-toplevel
git remote -v
git switch work/pourya
```

اگر مسیر واقعی فرق دارد آن را جایگزین کنید. وقتی شاخهٔ `work/pourya` موجود است، نیازی به ساخت شاخهٔ جدید یا تغییر remote نیست. اگر remote اشتباه است و همین repository مقصد موردنظر شماست، نسخهٔ SSH:

```powershell
git remote set-url origin ssh://git@github.com/pouryaei/digikala-llm.git
```

## واردکردن تغییرات

اگر شاخهٔ شما نسخهٔ شش‌تبی همراه خرید را از قبل دارد، فایل `Forouhar_QueryUnderstanding_Update.zip` را **در ریشهٔ همین پروژه** (کنار `app.py` و `bonus\`) استخراج کنید. قبل از جایگزینی، مطمئن شوید تغییرات محلی همکاران یا خودتان روی این فایل‌ها از دست نمی‌رود. این بسته فقط تغییرات لازم برای عامل جدید و مستندات و گزارش‌ها را دارد.

اگر شاخهٔ Git قدیمی‌تر است، ابتدا کد نسخهٔ کامل را از پوشهٔ `Forouhar_Bonus` به ریشهٔ Git منتقل کنید؛ از روی ZIP جدید فایل‌های مربوط به شش تب و همهٔ ماژول‌های موردنیاز همراه خرید را قرار دهید. **فایل ZIP کامل را داخل repository استخراج نکنید به‌طوری که یک پروژهٔ تو‌در‌تو یا دادهٔ حجیم جدید وارد stage شود.** داده‌های محلی، ایندکس‌ها، artifactهای حجیم یا خصوصی و تنظیمات محرمانه را خارج از commit نگه دارید.

فایل `check_api.py` که کلید را به‌صورت hardcoded دارد، فایل `.env`، فایل `.streamlit/secrets.toml`، ZIPهای داده و فایل‌های حجیم را stage نکنید. کلید افشاشده را تعویض کنید. اگر از قبل stage شده‌اند، با `git restore --staged -- <path>` فقط فایل مربوط را از stage خارج کنید؛ این دستور فایل محلی را حذف نمی‌کند. از `git add .` و `git push --force` برای این تغییر استفاده نکنید.

## Test / Stage / Commit / Push

پس از انتقال فایل‌ها، از همان ریشهٔ Git:

```powershell
python launch_local.py --check
python -m pytest -q
python -m bonus.shopping.evaluate_query_understanding

git status --short
git add -- bonus/shopping/ tests/test_query_understanding.py launch_local.py
git add -- START_HERE_FA.md README.md docs/QUERY_UNDERSTANDING_FA.md docs/SHOPPING_COMPANION_FA.md docs/GIT_PUSH_FA.md
git add -- reports/bonus/query_understanding_evaluation.json reports/bonus/query_understanding_release_validation.json reports/bonus/shopping_evaluation.json
git diff --cached --stat
git diff --cached --name-only
git diff --cached
git commit -m "feat(shopping): add robust query understanding agent"
git push -u origin work/pourya
```

در صورت وجود تغییرات دیگری که از قبل stage شده‌اند، قبل از commit آن‌ها را مرور کنید یا جداگانه ثبت کنید. اگر نسخهٔ شش‌تبی قبلاً در Git نبوده است، علاوه بر فهرست بالا، فایل‌های کد و تست‌های مرتبط با تغییرات قبلی (مانند `app.py`، `bonus/dashboard.py`، `bonus/professional.py`، `bonus/smart_policy.py`، وابستگی‌ها و سایر فایل‌های لازم) را به‌صورت انتخابی stage کنید؛ این راهنما دادهٔ حجیم را در Git اضافه نمی‌کند. برای تغییرات تیمی و اختلاف شاخه ابتدا `git fetch origin` و بررسی وضعیت، بعد ادغام/بازپایه‌گذاری متناسب با گردش کار تیم؛ از force push خودداری کنید.

آزمون‌های تحویل روی داده همراه بسته انجام شده‌اند. اجرای این دستورات و push روی GitHub لپ‌تاپ شما باید با دسترسی SSH خودتان انجام شود.
