"""Versioned category-aware Persian aspect taxonomy.

Aliases identify the target of a sentiment, not a product fact. Evaluative
phrases are task-specific local signals, not review-level recommendation labels.
"""
from __future__ import annotations
from functools import lru_cache
import re
from .schemas import Aspect, Hit
from .aspect_relevance import freshness_hit_relevant
from src.task2_text_processing import normalize_persian_text


def norm(text):
    return (normalize_persian_text(text) or "").casefold()


def A(id, label, group, aliases, pos="", neg="", categories="all"):
    def parts(value):
        return tuple(x.strip() for x in value.split("|") if x.strip())
    return Aspect(id, label, group, parts(aliases), parts(pos), parts(neg), parts(categories))


ASPECTS = (
    A("quality", "کیفیت ساخت (کلی)", "quality", "کیفیت ساخت|ساخت|کیفیت|کیفیتش|جنس ساخت",
      "خوش ساخت|خوشساخت|با کیفیت|باکیفیت|خوب ساخته", "بی کیفیت|بیکیفیت|بد ساخت|بدساخت|کیفیت پایین|کیفیت نامناسب|کیفیت قبل رو نداشت|کیفیت قبلی را نداشت|کیفیت سابق رو نداشت"),
    A("material", "جنس و مواد", "quality", "جنس|متریال|مواد اولیه|پارچه|چرم|پلاستیک|فلز",
      "جنس مرغوب|جنس اعلا|جنس خوب", "جنس بد|جنس نامرغوب"),
    A("durability", "دوام و ماندگاری", "quality", "دوام|استحکام|مقاومت|ماندگاری|عمر مفید|طول عمر",
      "بادوام|با دوام|محکم|مستحکم|مقاوم", "بی دوام|کم دوام|شکننده|زود خراب|زود پاره|از هم پاشید|از کار افتاد|دوام ندارد|پاره شد|شکست"),
    A("price", "قیمت و ارزش خرید", "price", "قیمت|ارزش خرید|هزینه|تخفیف|قیمتش",
      "قیمت مناسب|قیمت خوب|اقتصادی|به قیمت میارزه|به قیمت می ارزه|میارزه|ارزان|ارزون|مقرون به صرفه|به صرفه|می ارزه|میرزه|ارزش خرید دارد", "گران|گرون|نمی ارزه|نمیرزه|قیمت بالا|نمی صرفه|ارزش خرید ندارد"),
    A("appearance", "زیبایی و طراحی", "appearance", "ظاهر|طراحی|طرح|قیافه|شکل ظاهری|استایل",
      "زیبا|زیباس|زیبایی|خوشگل|خوشکل|شیک|قشنگ|خوش ظاهر", "زشت|بدقواره|بد شکل|بدشکل"),
    A("color", "رنگ و تنوع", "appearance", "رنگ|رنگ بندی|رنگبندی|تنوع رنگ|تک رنگ|سفید",
      "خوش رنگ|خوشرنگ|رنگ زیبا", "رنگ متفاوت|رنگ پس داد|رنگ پس می دهد|رنگ پس میده|عدم تنوع رنگ|تک رنگ بودن|فقط سفید نیست|امکان انتخاب رنگ نیست"),
    A("color_stability", "ثبات رنگ و تغییر رنگ", "quality", "ثبات رنگ|تغییر رنگ|رنگش عوض|زرد شدن|رنگ پریدگی",
      "رنگ ثابت|رنگش نرفت|تغییر رنگ نداد", "زرد میشه|زرد می شود|زرد شد|تغییر رنگ میده|تغییر رنگ می دهد|تغییر رنگ داد|رنگش عوض میشه|رنگش عوض شد|رنگ پرید|رنگ پریده|کهنه میگیره", "shoes|wear|home|generic"),
    A("size", "اندازه و تناسب", "size", "سایز|اندازه|قالب|قواره|تن خور|تنخور|تناسب|ابعاد",
      "خوش قالب|خوشقالب|خوش سایز|سایز دقیق|اندازه درست|اندازه شد|اندازه بود|سایز استاندارد|قالب استاندارد",
      "قالب بزرگ|قالب کوچک|قالب کوچیک|قالب تنگ|خیلی کوچیک|خیلی کوچک|کوچیکتر از سایز|کوچکتر از سایز|بزرگ میزنه|کوچیک میزنه|کوچک میزنه|بزرگ تر می زنه|سایز بزرگ|سایز کوچک|سایز کوچیک|سایز نامناسب|سایز اشتباه|تنگ|گشاد|برام بزرگ|برام کوچیک|بهم بزرگ|بهم کوچیک|به پام بزرگ|به پام کوچک"),
    A("weight", "وزن و سبکی", "comfort", "وزن|سبکی|سبک|سنگینی|سنگین",
      "سبک|کم وزن|خوش وزن", "سنگین|پر وزن|وزن زیاد"),
    A("comfort", "راحتی استفاده", "comfort", "راحتی|راحت|پا درد|پادرد|خستگی|خسته|اذیت|درد پا|پاخور|پاخور",
      "راحت|خوش پا|خوشپا|خسته نمی کنه|خسته نمیکنه|بدون اذیت|پامو نمی زنه|پامو نمیزنه",
      "ناراحت|نا راحت|خسته میشه|خسته می شود|خسته می کنه|خسته میکنه|پادرد|پا درد|پا را اذیت|پام رو اذیت|پامو اذیت|پام رو داشت اذیت|اذیت می کنه|اذیت میکنه|اذیت کرد|اذیت میکرد|اذیت می کرد|تاول|پا را می زند|پامو می زنه|پامو میزنه|پا میزنه"),
    A("softness", "نرمی و انعطاف‌پذیری", "comfort", "نرمی|نرم|انعطاف|انعطاف پذیر|انعطافپذیر|خشکی|سفتی",
      "نرم|منعطف|انعطاف پذیر|انعطافپذیر|انعطاف پذیری", "سفت|صفته|خشک|خشکه|انعطاف ندارد|انعطاف نداره", "shoes|wear|home|generic"),
    A("performance", "کارایی و عملکرد", "performance", "کارایی|عملکرد|کارکرد|قدرت|کاربرد|اثرگذاری|تاثیر|اثربخشی",
      "کار راه انداز|کارراه انداز|مفید|کاربردی|کار می کند|کار میکنه|اثر داشت", "کار نمیکنه|کار نمی کند|بی اثر|اثر ندارد|جواب نداد|به درد نمی خورد|به درد نمیخوره"),
    A("packaging", "بسته‌بندی", "service", "بسته بندی|بستهبندی|بسه بندی|جعبه|کارتن|پلمپ",
      "بسته بندی سالم|پلمپ سالم", "جعبه آسیب دیده|جعبه پاره|بسته بندی خراب|بدون جعبه|بدون پلمپ"),
    A("delivery", "ارسال و تحویل", "service", "ارسال|تحویل|زمان تحویل|پست|تاخیر|دیرکرد|فرستادن|فرستادند",
      "به موقع رسید|به موقع رسیدن|زود رسید|سریع رسید|سالم رسید|سالم فرستادن|ارسال به موقع",
      "تاخیر|دیر رسید|دیرتر رسید|دیر ارسال|دیرتر از زمان|دیرتر از موعد|نرسید"),
    A("authenticity", "اصالت کالا", "service", "اصالت|اصل بودن|اصل|تقلبی|فیک",
      "اورجینال|اصلی|اصل بود", "فیک|تقلبی|غیر اصل|غیراصل"),
    A("warranty", "گارانتی و خدمات پس از فروش", "service", "گارانتی|ضمانت|خدمات پس از فروش",
      "گارانتی معتبر|ضمانت معتبر", "بدون گارانتی|گارانتی نامعتبر|گارانتی نداره", "all"),
    A("match", "مطابقت با توضیحات و تصویر", "service", "مطابقت|مشخصات|توضیحات|عکس|تصویر|سفارش|مغایرت",
      "مطابق عکس|مطابق تصویر|مثل عکس|همانند عکس|طبق توضیحات|طبق سفارش|همونی که سفارش|اندازه ی مورد نظر را فرستادند|اندازه ی مورد نطر را فرستادند|سایز مورد نظر را فرستادند", "مغایرت|متفاوت با عکس|فرق با عکس|مثل عکس نیست|اشتباه ارسال|کالای دیگری"),
    A("cleaning", "نظافت و تمیزشوندگی", "quality", "تمیز کردن|تمیزکاری|پاک کردن|پاکش کرد|پاکش کنم|کثیف|چرک|لک|لکه|شستشو|شستن",
      "راحت تمیز|راحت پاک|دیر کثیف|قابل شستشو", "زود کثیف|سریع کثیف|زود چرک|تمیز کردنش سخته|تمیز کردن سخته|تمیز کردنش سخت|نمیتونید تمیز|نمی تونید تمیز|تمیزش نمیشه|تمیزش نمی شه|سخت تمیز|سخت پاک|سخت میشه پاک|سخت می شود پاک|لک می مونه|لکه می ماند|پاک نمیشه|تمیز نمیشه|چرک مرده", "shoes|wear|home|generic"),
    A("stitching", "دوخت و درزها", "quality", "دوخت|دوختشم|دوختش|دور دوزی|دوردوزی|درز|نخ کش|نخکش|دوزندگی|دوزی",
      "خوش دوخت|خوشدوخت|دوخت تمیز|دوزی شده", "بد دوخت|بددوخت|دور دوزی نشده|دوردوزی نشده|دوخت باز|نخ کش شده|نخ کش هست|نخکش بود|نخ کش بود|نخ کشید|نخ بیرون|دوخت در رفته|درز باز|نخ ها بیرون|دوخت نداره", "shoes|wear|home"),
    A("glue", "چسب‌کاری و اتصال", "quality", "چسب|چسب کاری|چسبکاری|چسبش|جسب|چسل|چسباندن|اتصال",
      "چسب محکم|چسب کاری تمیز|بدون هیچگونه چسب کاری|بدون چسب اضافی|بدون چسب کاری",
      "چسب اضافی|چسب های اضافه|چسب زیاد|چسب ریخته|چسبش کنده میشه|چسبش زود وامیره|چسبش باز شد|چسب باز|چسب کنده|جدا شد|وا رفته|وارفته|وامیره|وا میره", "shoes|wear|home"),
    A("outsole", "زیره و لژ کفش", "quality", "زیره|لژ|لج کفش|کف خارجی|زیر کفش|کف کفش",
      "زیره مقاوم|زیره محکم", "زیره ضعیف|زیره نازک|لژ ضعیف|زیره جدا|لژ جدا|زیره شکسته|لژ شکسته|زیره جدا میشه", "shoes"),
    A("insole", "کفی و داخل کفش", "comfort", "کفی|کف داخلی|داخل کفش|کف پا",
      "کفی طبی|کفی نرم|کفی راحت", "کفی سفت|کفی نازک|کفی ندارد|کفی نداره|بدون کفی|کفی نامناسب|کفی جالبی نداشت", "shoes"),
    A("cushion", "ضربه‌گیری و پشتیبانی پا", "comfort", "ضربه گیری|ضربه گیر|جذب ضربه|ضربه زمین|قوس پا|پشتیبانی پا",
      "جذب ضربه|ضربه را جذب|ضربه رو جذب|ضربه زمین رو خیلی خوب جذب|ضربه گیری خوب", "ضربه گیری ضعیف|ضربه گیر نیست", "shoes"),
    A("grip", "اصطکاک و لیز نخوردن", "performance", "اصطکاک|چسبندگی|لیز|لغزش|سرخوردن|سر خوردن|سر میخوره|سر می خوره",
      "لیز نمی خوره|لیز نمیخوره|لیز نخورد|سر نمیخوره|سر نمی خوره|ضد لغزش",
      "لیز می خوره|لیز میخوره|سر میخوره|سر می خوره|لیز خورد|سر خورد", "shoes"),
    A("laces", "بند و زبانه", "quality", "بند کفش|بند|زبانه|بندها|بند ها", categories="shoes"),
    A("breathability", "تهویه و تعریق پا", "comfort", "تهویه|تنفس|هواخور|هوا خور|تعریق|عرق|گرم شدن پا|خنکی پا|خنک",
      "خنک|هواخور|هوا خور|تنفس پذیر|عرق نمی کنه|عرق نمیکنه|پام عرق نکرد",
      "عرق می کنه|عرق میکنه|عرق کرد|پا گرم|پام گرم|دم می کنه|دم میکنه", "shoes|wear"),
    A("capacity", "فضا و گنجایش", "size", "گنجایش|ظرفیت|فضا|جیب|جادار|جا دار",
      "جادار|جا دار|جیب زیاد|فضای کافی", "جا کم|جای کم|جای کمی|کم جا|جیب کم|فضای کم|جا نمیشه", "wear|home|generic"),
    A("strap", "بند و دستهٔ کیف", "quality", "بند کیف|بند دوشی|بند|دسته کیف",
      "بند محکم|بند راحت", "بند کوتاه|بند ضعیف|بند دوشی غیر استاندارد|بند کنده", "wear"),
    A("warmth", "گرما و حفظ دما", "comfort", "گرما|گرم بودن|گرم نگه|عایق|پشمی",
      "گرمه|گرم نگه میداره|گرم نگه می دارد|سرما نمیره|گرم", "گرم نیست|سرما میره|نازک برای زمستون", "wear"),
    A("print_design", "کیفیت چاپ روی پارچه", "quality", "چاپ پارچه|چاپ روی|چاپ|طرح چاپی",
      "چاپ واضح|چاپ تمیز", "چاپش کمرنگ|چاپش کم رنگ|چاپ کم رنگ|چاپ کمرنگ|چاپ پاک", "wear"),
    A("zipper", "زیپ و بست", "quality", "زیپ|سگک|قفل|دکمه",
      "زیپ روان|زیپ محکم", "زیپ گیر|زیپ خراب|زیپ گیر می کند|زیپ گیر میکنه|دکمه کنده", "wear|home"),
    A("battery", "باتری و شارژدهی", "performance", "باتری|شارژ|شارژدهی|شارژ دهی|شارژر|باطری",
      "شارژدهی بالا|باتری قوی|دیر خالی|خوب شارژ نگه", "زود خالی|زود شارژ تموم|شارژ نگه نمیداره|شارژ نمی شود|باتری ضعیف", "electronics"),
    A("sound", "کیفیت صدا", "performance", "صدا|بیس|نویز|میکروفون|بلندی صدا",
      "صدای واضح|صدای شفاف|بیس قوی|بدون نویز", "نویز|خش خش|صدای ضعیف|صدا قطع", "electronics|home"),
    A("speed", "سرعت و پاسخ‌گویی", "performance", "سرعت|کندی|لگ|هنگ",
      "سریع|روان|بدون لگ|بدون هنگ", "کند|لگ|هنگ میکند|هنگ میکنه", "electronics"),
    A("display", "صفحه‌نمایش و تصویر", "performance", "نمایشگر|صفحه نمایش|رزولوشن|وضوح تصویر|پیکسل|تصویر صفحه",
      "تصویر شفاف|وضوح بالا", "پیکسل سوخته|تصویر تار|صفحه تار", "electronics"),
    A("connection", "اتصال و سازگاری", "performance", "بلوتوث|اتصال|وای فای|سازگاری|وصل شدن|کابل|سیم",
      "اتصال پایدار|وصل میشه|سازگار", "قطع و وصل|وصل نمیشه|وصل نمی شه|ناسازگار", "electronics"),
    A("effect", "اثربخشی محصول", "performance", "اثر|تاثیر|اثربخشی|نتیجه|اثر گذاری|کارایی",
      "اثرگذار|موثر|مؤثر|جواب داد|نتیجه گرفتم", "بی اثر|اثر نداشت|تاثیر نداشت|جواب نداد", "beauty"),
    A("texture", "بافت، حس روی پوست و جذب", "performance", "بافت|غلظت|جذب|چسبندگی پوست|احساس سبکی|حس چربی",
      "حس سبک|احساس سبکی|زود جذب|خوب جذب|غلظت مناسب", "دیر جذب|حس سنگینی|حس چسبندگی|چرب می مونه", "beauty"),
    A("hydration", "رطوبت‌رسانی و نرمی پوست یا مو", "performance", "رطوبت|مرطوب|آبرسان|ابرسان|نرم کننده|خشکی پوست|خشکی مو|نرم کنندگی",
      "نرم می کند|نرم میکنه|نرم می کنه|نرم کرد|مرطوب می کند|خشک نمی کند|خشک نمیکنه", "خشک کرد|خشک می کند|خشک میکنه|خشکی بیشتر", "beauty"),
    A("skin_type", "سازگاری با نوع پوست و مو", "performance", "پوست چرب|پوست خشک|پوست حساس|نوع پوست|موی چرب|نوع مو",
      "مناسب پوست چرب|مناسب پوست خشک|مناسب پوست حساس", "مناسب پوست من نیست|با پوستم سازگار نیست", "beauty"),
    A("oil_control", "کنترل چربی و پاک‌کنندگی", "performance", "چربی پوست|پاک کننده|پاک کنندگی|کنترل چربی|منافذ|چربی",
      "بستن منافذ|چربی رو کم|چربی کمتر|خوب پاک", "چربی بیشتر|خوب پاک نمیکنه|پاک نمی کنه", "beauty"),
    A("irritation", "تحریک و حساسیت", "performance", "حساسیت|خارش|سوزش|جوش|التهاب|قرمزی",
      "حساسیت نداد|حساسیت ایجاد نکرد|جوش نزدم|سوزش نداشت", "حساسیت داد|خارش گرفت|جوش زدم|سوزش داشت|التهاب ایجاد", "beauty"),
    A("scent", "بو و رایحه", "appearance", "بو|رایحه|عطر|بوی",
      "خوشبو|خوش بو|خوش عطر|خوشعطر|بوی خوب|بوی مطبوع|رایحه دلنشین", "بدبو|بد بو|بوی نفت|بوی بد|بوی نامطبوع|بوی تند", "beauty|food|home|generic|shoes|wear"),
    A("taste", "طعم و مزه", "performance", "مزه|طعم|خوشمزه|بدمزه",
      "خوشمزه|خوش مزه|طعم خوب|طعم دلپذیر", "بدمزه|بد مزه|شور|ترشیده|طعم بد", "food"),
    A("food_texture", "بافت و شکل خوراکی", "quality", "بافت|تردی|پودر شدن|پودر شده|دانه",
      "ترد|بافت خوب", "له شده|بافت نامناسب", "food"),
    A("freshness", "تازگی و تاریخ مصرف", "quality", "تازگی|تازه|تاریخ مصرف|تاریخ|انقضا",
      "تازه|تاریخ مصرفش نگذشته|تاریخ مصرف نگذشته|تاریخش نگذشته|تاریخ انقضاش نگذشته|منقضی نشده",
      "کهنه|مانده|تاریخ گذشته|منقضی|تاریخ مصرفش گذشته|تاریخ مصرف گذشته|تاریخش گذشته|تاریخ انقضاش گذشته|تاریخ انقضاش تموم شده|تاریخ مصرفش تموم شده", "food|beauty"),
    A("content", "محتوا و ارزش خواندن", "performance", "محتوا|داستان|مطلب|متن کتاب|موضوع کتاب",
      "خواندنی|جذاب|اموزنده|آموزنده|محتوای مفید", "خسته کننده|کسل کننده|سطحی|تکراری", "books"),
    A("translation", "ترجمه و نگارش", "performance", "ترجمه|نگارش|ویراستاری|مترجم|غلط املایی",
      "ترجمه روان|روان و قابل فهم|خوب نوشته بود|خوب نوشته شده|خوش نوشته", "ترجمه بد|ترجمه ضعیف|غلط املایی|غلط ترجمه", "books"),
    A("print", "چاپ، کاغذ و صحافی", "quality", "چاپ|کاغذ|صحافی|جلد|صفحه کتاب|فونت",
      "چاپ خوانا|چاپ واضح|صحافی محکم", "چاپ ریز|چاپ تار|کاغذ نازک|صفحه افتاد|صحافی خراب", "books"),
)
BY_ID = {a.id: a for a in ASPECTS}
CATEGORY_LABEL = {
    "shoes": "کفش", "wear":"پوشاک و اکسسوری", "beauty":"آرایشی و بهداشتی",
    "books":"کتاب و نوشت‌افزار", "electronics":"کالای دیجیتال و برقی",
    "food":"مواد غذایی", "home":"خانه و ابزار", "generic":"عمومی",
}
# Terms in real catalogue titles/categories. Prefer metadata over title;
# unknown classes keep general aspects instead of guessing technical properties.
_CATEGORY_PATTERNS = (
    ("shoes", r"کفش|کتانی|صندل|دمپایی|بوت|نیم بوت|اسنیکر"),
    ("books", r"کتاب|نوشت افزار|دفتر|کاغذ|stationary"),
    ("beauty", r"ارایش|بهداشت|شامپو|مراقبت پوست|مراقبت مو|ادکلن|عطر|کرم|ماسک مو|زیبایی"),
    ("food", r"مواد غذایی|خوراکی|نوشیدنی|قهوه|چای|شکلات|food"),
    ("electronics", r"دیجیتال|الکترونیک|لپ تاپ|موبایل|گوشی|تبلت|هدفون|هندزفری|شارژر|اسپیکر|کامپیوتر|پاوربانک|لوازم برقی|جاروبرقی|electric|mobile"),
    ("wear", r"پوشاک|لباس|اکسسوری|کیف|کوله|شلوار|پیراهن|روسری|مانتو|هودی|سویشرت|پسرانه|دخترانه|clothe"),
    ("home", r"خانه|اشپزخانه|کمپینگ|ابزار|ظروف|مبلمان|فرش|تجهیزات|home"),
)


def category_for(product=None, title=None):
    product = product or {}
    for text in (norm(" ".join(str(product.get(k) or "") for k in ("category1", "category2"))),
                 norm(product.get("sub_category")) if norm(product.get("sub_category")) in {"clothe","beauty","travel"} else "",
                 norm(title or product.get("title_fa")), norm(product.get("sub_category"))):
        for category, pattern in _CATEGORY_PATTERNS:
            if re.search(pattern, text):
                return category
    return "generic"


@lru_cache(maxsize=32)
def active_aspects(category):
    return tuple(a for a in ASPECTS if "all" in a.categories or category in a.categories)


_SUFFIX = r"(?:ها(?:ی|یش|یشان|یت|یم)?|هایی|شان|مون|تان|مان|ش|م|ت|ه(?:ست)?|ی|تر(?:ین)?|ست|است)?"

@lru_cache(maxsize=2048)
def pattern(terms):
    aliases = sorted({norm(t) for t in terms if norm(t)}, key=lambda x: (-len(x), x))
    if not aliases:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in aliases) + ")" + _SUFFIX + r"(?!\w)")


def matches(text, terms):
    p = pattern(tuple(terms))
    return list(p.finditer(text)) if p else []


def aspect_hits(text, category, *, query=False, all_categories=False):
    """Find targets with spans in normalized clauses. More specific overlapping
    hits supersede generic matches; field-level sentiment is handled separately.
    """
    hits = []
    aspects = ASPECTS if all_categories else active_aspects(category)
    for a in aspects:
        for polarity, terms in (("unknown", a.aliases), ("positive", a.positive), ("negative", a.negative)):
            # A query may contain a specific evaluative synonym («سبک»),
            # but generic negative terms must not introduce a spurious facet.
            if query and polarity != "unknown" and a.id not in ("appearance","weight","comfort","softness","size","price"):
                continue
            for m in matches(text, terms):
                if a.id == "weight" and re.search(r"(?:راه رفتن|پیاده روی|تمرین|ورزش|کار|استفاده)(?: های| ها| ی)?\s*$", text[max(0,m.start()-32):m.start()]):
                    continue
                if a.id=="weight" and category=="beauty" and re.search(r"(?:احساس|حس)\s*$",text[max(0,m.start()-16):m.start()]):
                    continue
                if a.id in {"laces","strap"} and (m.group() in {"بنده","بندی"} or
                        re.search(r"(?:بسته|بسه)\s*$",text[max(0,m.start()-12):m.start()])):
                    continue
                # Advice/negated need to size up is not an observed fit fault.
                if a.id == "size" and polarity=="negative" and re.search(
                        r"(?:نیازی نیست|لازم نیست|نیاز نیست).{0,24}$",text[max(0,m.start()-48):m.start()]):
                    continue
                # Polysemous words must be genuine facet evidence before
                # sentiment assignment; question routing still sees aliases.
                if a.id=="freshness" and not query and not freshness_hit_relevant(text,m.start(),m.end()):
                    continue
                hits.append(Hit(a.id,m.start(),m.end(),polarity))
    if category=="food" and not query:
        for m in matches(text,("بو که نداشت","بو نداشت","بویی نداشت","بی عطر","بی بو")):
            hits.append(Hit("scent",m.start(),m.end(),"negative"))
    # For the same aspect/span prefer a specific phrase over plain target.
    ranked = sorted(set(hits), key=lambda h: (-(h.end-h.start), h.polarity=="unknown", h.start, h.aspect_id))
    kept = []
    for hit in ranked:
        if any(old.aspect_id == hit.aspect_id and old.start <= hit.start and hit.end <= old.end for old in kept):
            continue
        kept.append(hit)
    # Generic "کیفیت زیره" is a modifier, not a second general quality fact.
    if not query:
        children = [h for h in kept if BY_ID[h.aspect_id].group=="quality" and h.aspect_id not in {"quality","material","durability","cleaning","color_stability"}]
        def modifier(h,c):
            gap=max(0,max(h.start,c.start)-min(h.end,c.end))
            middle=text[min(h.end,c.end):max(h.start,c.start)]
            return gap<=26 and not re.search(r"(?<!\w)(?:و|یا)(?!\w)",middle)
        kept = [h for h in kept if not (h.aspect_id in {"quality","material"} and
                                         any(modifier(h,c) for c in children))]
        # Do not treat «جنس و کیفیت» as modifiers of one another.
        # «کفی نرم» is softness plus a specific insole; keep the specific
        # assertion and softness as separate useful facets.
    return sorted(kept,key=lambda h:(h.start,h.end,h.aspect_id))


def expand(aspects, category):
    """Parent queries ('کیفیت ساخت') include more specific quality children.
    Named fine-grained targets never expand to unrelated siblings.
    """
    result = set(aspects)
    for key in aspects:
        if key in {"quality", "performance"}:
            result.update(a.id for a in active_aspects(category) if a.group==key)
    return result
