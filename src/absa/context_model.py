"""Small trained aspect-conditioned Transformer; NumPy-only inference.

A candidate's target aspect and its surrounding review context are encoded
together. This is a learned classifier, not a pretrained Persian language
model. Weights are exported from the reproducible PyTorch training script.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import zlib
try:
    import numpy as np
except ImportError:  # standard-library-only CLI remains supported
    np=None
from .taxonomy import norm,BY_ID,pattern

ROOT=Path(__file__).resolve().parents[2]
ARTIFACT=ROOT/"bonus_artifacts"/"contextual_absa"
LABELS=("positive","negative","mixed","unknown","other","absent")
FEATURES=5
VOCAB=8192
LENGTH=56
WIDTH=48
HEADS=4
LAYERS=2
MODEL_SCHEMA="target-transformer-numpy-v2"
_TOKEN=re.compile(r"[^\W_]+|[،؛.!؟?]",re.UNICODE)

@dataclass(frozen=True)
class ContextPrediction:
    label:str
    confidence:float
    margin:float
    probabilities:tuple[float,...]

@lru_cache(maxsize=50000)
def _features(token):
    parts=(f"w:{token}",f"p:{token[:3]}",f"s:{token[-3:]}",f"t:{token[:5]}")
    return tuple(1+zlib.crc32(x.encode("utf8"))%(VOCAB-1) for x in parts)

def tokenize(text):return _TOKEN.findall(norm(text))

@lru_cache(maxsize=4096)
def _target_pattern(aspect):
    a=BY_ID.get(aspect)
    return pattern(a.aliases + a.positive + a.negative) if a else None

def _marked_tokens(text,aspect):
    text=norm(text)
    p=_target_pattern(aspect)
    spans=[(m.start(),m.end()) for m in p.finditer(text)] if p else []
    return [(m.group(), any(a<m.end() and m.start()<b for a,b in spans)) for m in _TOKEN.finditer(text)]

def encode(aspect,focus,before="",after="",field="body_raw"):
    """Target query + source location + focal words + neighbouring context."""
    f=_marked_tokens(focus,aspect); b=_marked_tokens(before,aspect); a=_marked_tokens(after,aspect)
    label=BY_ID[aspect].aliases[0] if aspect in BY_ID else ""
    prefix=[("[CLS]",False),(f"[ASPECT:{aspect}]",False),(f"[FIELD:{field}]",False)]
    prefix+=[(t,True) for t in tokenize(label)[:3]]+[("[BEFORE]",False)]
    remaining=LENGTH-len(prefix)-2
    if len(f)>remaining:
        half=remaining//2
        f=f[:half]+f[-(remaining-half):]
    rest=remaining-len(f)
    left=min(len(b),rest//2+(rest%2));right=min(len(a),rest-left)
    left=min(len(b),rest-right)
    tokens=prefix+(b[-left:] if left else [])+[("[FOCUS]",False)]+f+[("[AFTER]",False)]+a[:right]
    arr=np.zeros((LENGTH,FEATURES),dtype=np.int32)
    for i,(t,marked) in enumerate(tokens):
        arr[i]=(*_features(t),_features("[TARGET]" if marked else "[CONTEXT]")[0])
    return arr

def _softmax(x,axis=-1):
    x=x-np.max(x,axis=axis,keepdims=True)
    e=np.exp(x);return e/e.sum(axis=axis,keepdims=True)

def _layernorm(x,w,b):
    centered=x-x.mean(axis=-1,keepdims=True)
    return centered/np.sqrt((centered*centered).mean(axis=-1,keepdims=True)+1e-5)*w+b

def _lin(x,w,b):return x@w.T+b

def numpy_logits(ids,weights):
    """Reference implementation matches the training network in eval mode."""
    valid=ids[:,:,0]!=0
    x=weights["embedding.weight"][ids].mean(axis=2)+weights["position"][None,:,:]
    n,t,d=x.shape
    for i in range(LAYERS):
        k=f"blocks.{i}."
        q,k1,v=np.split(_lin(x,weights[k+"qkv.weight"],weights[k+"qkv.bias"]),3,axis=-1)
        def heads(a):return a.reshape(n,t,HEADS,d//HEADS).transpose(0,2,1,3)
        q,k1,v=heads(q),heads(k1),heads(v)
        scores=(q@k1.transpose(0,1,3,2))/np.sqrt(d//HEADS)
        scores=np.where(valid[:,None,None,:],scores,-1e4)
        context=(_softmax(scores)@v).transpose(0,2,1,3).reshape(n,t,d)
        x=_layernorm(x+_lin(context,weights[k+"out.weight"],weights[k+"out.bias"]),
                     weights[k+"ln1.weight"],weights[k+"ln1.bias"])
        ff=np.maximum(_lin(x,weights[k+"ff1.weight"],weights[k+"ff1.bias"]),0)
        x=_layernorm(x+_lin(ff,weights[k+"ff2.weight"],weights[k+"ff2.bias"]),
                     weights[k+"ln2.weight"],weights[k+"ln2.bias"])
    return _lin(x[:,0],weights["classifier.weight"],weights["classifier.bias"])

class ContextTransformer:
    def __init__(self,directory=ARTIFACT):
        if np is None:raise ValueError("NumPy not installed")
        directory=Path(directory)
        self.meta=json.loads((directory/"manifest.json").read_text(encoding="utf8"))
        if self.meta.get("schema")!=MODEL_SCHEMA or tuple(self.meta.get("labels",[]))!=LABELS:
            raise ValueError("incompatible contextual model")
        path=directory/"weights.npz"
        with path.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
        if digest!=self.meta["weights_sha256"]:raise ValueError("contextual model integrity failure")
        self.digest=digest
        with np.load(path,allow_pickle=False) as archive:
            self.weights={k:archive[k].astype("float32",copy=False) for k in archive.files}
        shapes={"embedding.weight":(VOCAB,WIDTH),"position":(LENGTH,WIDTH),
                "classifier.weight":(len(LABELS),WIDTH),"classifier.bias":(len(LABELS),)}
        for i in range(LAYERS):
            k=f"blocks.{i}."
            shapes.update({k+"qkv.weight":(3*WIDTH,WIDTH),k+"qkv.bias":(3*WIDTH,),
                k+"out.weight":(WIDTH,WIDTH),k+"out.bias":(WIDTH,),
                k+"ff1.weight":(2*WIDTH,WIDTH),k+"ff1.bias":(2*WIDTH,),
                k+"ff2.weight":(WIDTH,2*WIDTH),k+"ff2.bias":(WIDTH,),
                **{k+f"ln{j}.{n}":(WIDTH,) for j in (1,2) for n in ("weight","bias")}})
        if any(k not in self.weights or self.weights[k].shape!=v for k,v in shapes.items()):
            raise ValueError("invalid model shapes")
        if not all(np.isfinite(w).all() for w in self.weights.values()):
            raise ValueError("invalid model parameters")
        self.temperature=float(self.meta["temperature"])
        if not 0.3<=self.temperature<=5:raise ValueError("bad calibration")
        self.threshold=float(self.meta["automatic_threshold"])
        if not .5<=self.threshold<=1:raise ValueError("bad threshold")

    def predict(self,pairs,batch_size=64):
        result=[]
        for i in range(0,len(pairs),batch_size):
            ids=np.stack([encode(*x) for x in pairs[i:i+batch_size]])
            # Remove trailing padding to reduce CPU attention work. Position
            # weights are sliced only for the current batch.
            t=int((ids[:,:,0]!=0).sum(axis=1).max())
            weights={**self.weights,"position":self.weights["position"][:t]}
            p=_softmax(numpy_logits(ids[:,:t],weights)/self.temperature)
            for row in p:
                idx=int(np.argmax(row));second=float(np.sort(row)[-2])
                result.append(ContextPrediction(LABELS[idx],float(row[idx]),float(row[idx])-second,tuple(map(float,row))))
        return result

@lru_cache(maxsize=2)
def _load(signature):
    return ContextTransformer()

def model_signature():
    try:
        # Include the stat signature so a missing or replaced model cannot
        # reuse results cached under a previously loaded artifact.
        m=ARTIFACT/"manifest.json";w=ARTIFACT/"weights.npz"
        stat=w.stat(); return (m.stat().st_mtime_ns,stat.st_mtime_ns,stat.st_size)
    except OSError:return None

def load_model():
    signature=model_signature()
    if np is None or signature is None:return None
    try:return _load(signature)
    except (OSError,TypeError,ValueError,KeyError):return None
