"""Train a small target-conditioned Persian Transformer and export NumPy weights.

Training uses contrastive generated examples and *weak* aspect-level labels
from real reviews outside the existing evaluation products. No live API or
pretrained language model. Run from the project root with CPU PyTorch.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src.absa.context_model import (ARTIFACT,LABELS,VOCAB,LENGTH,WIDTH,HEADS,LAYERS,
                                  MODEL_SCHEMA,encode,numpy_logits)
from src.absa.taxonomy import ASPECTS,category_for,active_aspects,norm
from src.absa.extractor import extract_mentions
from src.task2_review_store import FIELDS

# Attribute-specific adjectives, not overall recommendation/rating labels.
EVALS={
 "price":(("ارزون تره","قیمت مناسب داره","کم هزینه است","خیلی به صرفه است","پایین تره"),("گرونه","گران تره","بالاست","به صرفه نیست","قیمت بالایی داره")),
 "quality":(("خوبه","عالیه","مرغوبه","بدی نداره","با کیفیت است"),("بده","ضعیفه","خوبی نداره","نامرغوبه","بی کیفیت است")),
 "authenticity":(("اصله","فیک نیست","اورجیناله"),("فیکه","تقلبیه","اصل نیست")),
 "irritation":(("حساسیت نداد","قرمزی نداره","خارش ایجاد نکرد"),("حساسیت داد","خارش ایجاد کرد","پوست قرمز شد")),
 "durability":(("محکمه","با دوامه","ماندگاری خوبی داره","خراب نشد"),("زود شکست","شکننده است","ماندگاری نداره","دوام خوبی نداره")),
 "comfort":(("راحت است","اذیت نمی کنه","پاخور خوبه"),("راحت نیست","اذیت می کنه","خسته کننده است")),
 "color":(("خوش رنگه","زیباست","رنگ خوبی داره"),("رنگش بده","متفاوت با سفارشه","رنگ خوبی نداره")),
 "weight":(("سبکه","سنگین نیست","کم وزنه"),("سنگینه","خیلی سنگین بود")),
 "size":(("اندازه درست است","سایز دقیق بود","اندازه بود"),("کوچیکه","سایز نامناسب است","بزرگه")),
 "delivery":(("به موقع رسید","سریع رسید","تاخیر نداشت"),("دیر رسید","تاخیر داشت","نرسید")),
 "battery":(("دیر خالی میشه","خوب شارژ نگه میداره","شارژدهی خوبی داره"),("زود خالی میشه","شارژ نگه نمیداره","باتری ضعیفه")),
}
# Target examples vary across aspect, competitor name, polarity, order,
# conjunction and morphology. Validation/test template variants are separate.
def generated(seed,split,n):
    rng=random.Random(seed)
    brands={"train":["برند الف","برند ب","مارک قبلی","محصول دیگه","برند خارجی","مارک های دیگری","برند گران","مارک دیگری","برند ایرانی"],
            "validation":["برند قبلیم","مارک های دیگر","مدل قبلی"],
            "test":["برندهای رقیب","کالای قبلی","مارک خارجی"]}[split]
    pos_default=("خوبه","عالی بود","مناسبه","بدی نداره","قابل قبول است","خوبی داره")
    neg_default=("بده","ضعیف است","خوب نیست","نامناسبه","خوبی نداره","بد بود")
    out=[]
    for i in range(n):
        aspect=rng.choice(ASPECTS)
        aid=aspect.id
        noun=rng.choice(aspect.aliases[:min(len(aspect.aliases),4)])
        pos,neg=EVALS.get(aid,(pos_default,neg_default))
        positive,negative=rng.choice(pos),rng.choice(neg)
        label=LABELS[i%len(LABELS)]
        brand=rng.choice(brands)
        mention=lambda sign:f"{noun} "+(positive if sign=="positive" else negative)
        other_aspect=rng.choice([x for x in ASPECTS if x.id!=aid and not set(x.aliases)&set(aspect.aliases)])
        other=f"{other_aspect.aliases[0]} "+rng.choice(pos_default+neg_default)
        before=after=""
        if split=="train" and rng.random()<.66:
            forms={
              "positive":[f"این محصول {mention('positive')}",f"{noun} این یکی {positive}",f"قبلا {brand} {mention('negative')} ولی این محصول {mention('positive')}",f"{mention('positive')} اما {other}",f"{other} و {mention('positive')}"],
              "negative":[f"این محصول {mention('negative')}",f"{noun} این یکی {negative}",f"قبلا {brand} {mention('positive')} ولی این محصول {mention('negative')}",f"{mention('negative')} اما {other}",f"{other} و {mention('negative')}"],
              "mixed":[f"{noun} اول {positive} ولی بعدا {negative}",f"برای من {mention('positive')} ولی از یه جهت {mention('negative')}"],
              "unknown":[f"هنوز درباره {noun} مطمئن نیستم",f"{noun} معمولیه",f"نمی دونم {noun} چطوره",f"شاید {mention('negative')}"],
              "other":[f"قبلا {brand} {mention('negative')} بود",f"از {brand} که {mention('negative')} هم بهتر بود",f"از مارک هایی با {mention('positive')} بهتره",f"قبلا {brand} {mention('positive')} اما حالا از این استفاده می کنم"],
              "absent":[f"این محصول {other}",f"در کل عالیه و خریدش رو پیشنهاد می کنم",f"{other} ولی از برندای دیگه بهتر بود"],
            }
        else:
            forms={
              "positive":[f"برای این یکی میگم {mention('positive')}",f"پیش از این {brand} {mention('negative')} اما این دفعه {mention('positive')}",f"{other} ، در مورد این کالا {mention('positive')}"],
              "negative":[f"در مورد کالای فعلی {mention('negative')}",f"از {brand} که {mention('positive')} داشتم گذشتم و این یکی {mention('negative')}",f"{other} ، متاسفانه {mention('negative')}"],
              "mixed":[f"گاهی {mention('positive')} و گاهی {mention('negative')}",f"در ابتدا {mention('positive')} اما بعد {mention('negative')}"],
              "unknown":[f"برای {noun} هنوز نظری ندارم",f"{noun} نه عالیه نه بده",f"شاید {mention('positive')}"],
              "other":[f"از {brand} که {mention('negative')} داشت بهتره",f"من قبلا {brand} داشتم و {mention('negative')} بود؛ حالا این را گرفتم"],
              "absent":[f"در مجموع خوب بود، {other}",f"من از خریدش راضیم ولی {other}"],
            }
        focus=rng.choice(forms[label])
        # Focus-specific prior/current scope, across sentence boundaries.
        if label=="other" and rng.random()<.33:
            before=f"قبلا از {brand} استفاده می کردم"
            focus=mention(rng.choice(("positive","negative")))
            after="این یکی را تازه گرفتم و ازش راضیم"
        if label in ("positive","negative") and i%7==0:
            before=f"قبلا از {brand} استفاده می کردم اما الان این یکی را گرفتم"
            focus=mention(label)
        if aid=="price" and rng.random()<.55:
            if label=="other":
                focus=rng.choice([f"از معروف ترین و گرون ترین {brand} هم بهتره",f"از برندهای گرون تر بهتر بود",f"{brand} خیلی گرون بود ولی این بهتره"])
            elif label=="positive":
                focus=rng.choice(["قیمتش از برندای دیگه کمتره","قیمتشم پایین تره","از مارک های گرون ارزون تره","قیمتش نسبت به کیفیتش خوبه","قیمت گرونی نداره"])
            elif label=="negative":focus=rng.choice(["قیمتش خیلی گرونه","از مدل قبلیم گرون تره","قیمت خوبی نداره"])
        # Vary surrounding filler independently of the label to prevent
        # template-specific shortcuts.
        if rng.random()<.6:
            focus=rng.choice(["","به نظرم ","برای من ","واقعا ","راستش ","من فکر می کنم ","از نظر من "])+focus
        if rng.random()<.5:
            focus+=rng.choice([""," بود"," هست"," خیلی مهم بود"," در مجموع"," برای استفاده روزمره"])
        if rng.random()<.12:focus=focus.replace("ی","ي").replace("ک","ك")
        out.append((aid,focus,before,after,"body_raw",label,"generated"))
    return out

def weak_real(path,excluded,limit=3500):
    """Use only explicit, single-aspect, non-comparative local labels.
    Real labels are noisy weak supervision, not manually annotated ground truth.
    """
    import re
    db=sqlite3.connect(f"file:{path.resolve()}?mode=ro",uri=True)
    db.row_factory=sqlite3.Row
    sql="""SELECT r.*,p.title_fa,p.category1,p.category2,p.sub_category
           FROM reviews r JOIN products p USING (product_id)
           WHERE r.comment_id % 257=17
           AND (r.title_raw IS NOT NULL OR r.advantages_raw IS NOT NULL OR r.disadvantages_raw IS NOT NULL)
           ORDER BY r.comment_id LIMIT 9000"""
    rng=random.Random(717);out=[];per=Counter();products=set()
    for raw in db.execute(sql):
        row=dict(raw)
        if row["product_id"] in excluded:continue
        category=category_for(row)
        mentions=list(extract_mentions(row,category))
        for m in mentions:
            if m.method!="clause_context" or m.polarity=="unknown" or not 5<=len(m.quote)<=120:continue
            if m.field not in FIELDS:continue
            if m.field=="body_raw" and len(row.get("body_raw") or "")>130:continue
            if m.field=="advantages_raw" and m.polarity!="positive" or m.field=="disadvantages_raw" and m.polarity!="negative":continue
            if re.search(r"قبلا|مارک|برند|نسبت به|بهتر|بدتر|اما|ولی|شاید",norm(m.quote)):continue
            if len({x.aspect_id for x in mentions if x.field==m.field and x.quote==m.quote})!=1:continue
            if per[(m.aspect_id,m.polarity)]>=90:continue
            per[(m.aspect_id,m.polarity)]+=1
            out.append((m.aspect_id,m.quote,"","",m.field,m.polarity,"real_weak"))
            products.add(row["product_id"])
            if len(out)%3==0:
                absent=[a.id for a in active_aspects(category) if a.id not in {x.aspect_id for x in mentions}]
                if absent:out.append((rng.choice(absent),m.quote,"","",m.field,"absent","real_weak"))
            if len(out)>=limit:break
        if len(out)>=limit:break
    db.close()
    return out,products

def main():
    import torch
    from torch import nn
    from torch.utils.data import DataLoader,TensorDataset
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--synthetic",type=int,default=12000)
    p.add_argument("--weak",type=int,default=3500)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output",type=Path,default=ARTIFACT)
    args=p.parse_args()
    torch.set_num_threads(args.threads);torch.manual_seed(2701);rng=np.random.default_rng(2701)
    ignored={3056743,763293,1696173,2896502}
    for path in (ROOT/"evaluation/absa").glob("*.json"):
        for item in json.loads(path.read_text(encoding="utf8")).get("cases",[]):ignored.add(item["product_id"])
    train=generated(2701,"train",args.synthetic)
    weak,products=weak_real(ROOT/"storage/catalog.sqlite3",ignored,args.weak)
    train+=weak
    seen={tuple(r[:5]) for r in train}
    def distinct(rows):
        out=[]
        for r in rows:
            if tuple(r[:5]) not in seen:
                seen.add(tuple(r[:5]));out.append(r)
        return out
    val=distinct(generated(3981,"validation",2600))
    test=distinct(generated(4832,"test",2600))
    print("Train",len(train),"weak",len(weak),"weak products",len(products),"validation",len(val),"test",len(test),flush=True)
    def data(rows):
        ids=np.stack([encode(*r[:5]) for r in rows])
        y=np.asarray([LABELS.index(r[5]) for r in rows],dtype=np.int64)
        return torch.from_numpy(ids).long(),torch.from_numpy(y)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv=nn.Linear(WIDTH,3*WIDTH);self.out=nn.Linear(WIDTH,WIDTH)
            self.ln1=nn.LayerNorm(WIDTH);self.ln2=nn.LayerNorm(WIDTH)
            self.ff1=nn.Linear(WIDTH,WIDTH*2);self.ff2=nn.Linear(WIDTH*2,WIDTH)
        def forward(self,x,mask):
            n,t,d=x.shape
            def heads(a):return a.reshape(n,t,HEADS,d//HEADS).transpose(1,2)
            q,k,v=[heads(a) for a in self.qkv(x).chunk(3,dim=-1)]
            scores=(q@k.transpose(-1,-2))/(d//HEADS)**.5
            scores=scores.masked_fill(~mask[:,None,None,:],-1e4)
            att=(scores.softmax(-1)@v).transpose(1,2).reshape(n,t,d)
            x=self.ln1(x+self.out(att))
            return self.ln2(x+self.ff2(torch.relu(self.ff1(x))))
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=nn.Embedding(VOCAB,WIDTH,padding_idx=0)
            self.position=nn.Parameter(torch.randn(LENGTH,WIDTH)*.04)
            self.blocks=nn.ModuleList([Block() for _ in range(LAYERS)])
            self.classifier=nn.Linear(WIDTH,len(LABELS))
        def forward(self,ids):
            valid=ids[:,:,0]!=0
            x=self.embedding(ids).mean(2)+self.position[:ids.shape[1]][None]
            for block in self.blocks:x=block(x,valid)
            return self.classifier(x[:,0])
    net=Network()
    tx,ty=data(train);vx,vy=data(val);ex,ey=data(test)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    ce=nn.CrossEntropyLoss()
    def trim(x):return x[:,:int((x[:,:,0]!=0).sum(1).max())]
    def inference(x):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(trim(chunk)) for chunk in x.split(128)])
    best=None;best_score=(-1.0,float("-inf"));history=[]
    for epoch in range(args.epochs):
        net.train();losses=[]
        for xb,yb in DataLoader(TensorDataset(tx,ty),batch_size=128,shuffle=True,
                                generator=torch.Generator().manual_seed(2701+epoch)):
            opt.zero_grad(set_to_none=True);logits=net(trim(xb))
            loss=ce(logits,yb);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
            losses.append(float(loss.detach()))
        logits=inference(vx);vl=float(ce(logits,vy));acc=float((logits.argmax(1)==vy).float().mean())
        row={"epoch":epoch+1,"train_loss":round(float(np.mean(losses)),5),"validation_loss":round(vl,5),"validation_accuracy":round(acc,5)}
        print(row,flush=True);history.append(row)
        balanced=float(np.mean([float(((logits.argmax(1)==vy)[vy==i]).float().mean()) for i in range(len(LABELS))]))
        score=(balanced,-vl)
        if score>best_score:
            best_score=score;best={k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(best)
    logits=inference(vx)
    temp=min([.65,.8,1.,1.2,1.5,1.8,2.2],key=lambda t:float(ce(logits/t,vy)))
    prob=(logits/temp).softmax(1);conf,pred=prob.max(1)
    # This calibration is on generated validation only. Policy deliberately
    # retains a conservative minimum and abstains when local evidence conflicts.
    threshold=1.0
    for x in [.90,.93,.95,.97,.98]:
        mask=conf>=x
        if int(mask.sum())>=50 and float((pred[mask]==vy[mask]).float().mean())>=.94:
            threshold=max(.9,x);break
    def metrics(logits,y):
        p=(logits/temp).softmax(1);c,idx=p.max(1);ok=idx==y;accepted=c>=threshold
        return {"count":len(y),"accuracy":float(ok.float().mean()),"coverage_above_threshold":float(accepted.float().mean()),
                "accuracy_above_threshold":float(ok[accepted].float().mean()) if int(accepted.sum()) else None,
                "per_class":{label:{"count":int((y==i).sum()),"recall":float(ok[y==i].float().mean())} for i,label in enumerate(LABELS)}}
    weights={k:v.detach().cpu().numpy().astype("float32") for k,v in net.state_dict().items()}
    # Actual inference parity on held-out inputs; runtime needs no torch.
    with torch.no_grad():expected=net(ex[:8]).numpy()
    diff=float(np.max(np.abs(numpy_logits(ex[:8].numpy(),weights)-expected)))
    if diff>2e-4:raise RuntimeError(f"NumPy inference parity failed: {diff}")
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/"weights.npz";np.savez_compressed(path,**weights)
    with path.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
    meta={"schema":MODEL_SCHEMA,"labels":list(LABELS),"weights_sha256":digest,
          "model_kind":"trained_from_scratch_aspect_conditioned_transformer",
          "architecture":{"layers":LAYERS,"heads":HEADS,"width":WIDTH,"length":LENGTH,"vocab":VOCAB,
                          "parameter_count":sum(v.numel() for v in net.parameters())},
          "seed":2701,"temperature":temp,"automatic_threshold":threshold,
          "train_count":len(train),"train_generated":args.synthetic,"train_weak_real":len(weak),
          "weak_product_count":len(products),"excluded_evaluation_product_ids":sorted(ignored),
          "train_labels":dict(Counter(r[5] for r in train)),"history":history,
          "validation_generated":metrics(logits,vy),"test_generated":metrics(inference(ex),ey),
          "numpy_max_abs_logit_difference":diff,
          "limitations":"Generated test templates; real training labels are weak not human gold. No pretrained model. Confidence not calibrated on representative Persian real data."}
    (args.output/"manifest.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:meta[k] for k in ("train_count","train_weak_real","validation_generated","test_generated","numpy_max_abs_logit_difference")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
