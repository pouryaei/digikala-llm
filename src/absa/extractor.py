"""Extract exact, product-scoped aspect mentions from all review text fields."""
from __future__ import annotations
import re
from .schemas import Mention
from .taxonomy import aspect_hits, norm
from .sentiment import generic_cues, resolve_polarities
from src.task2_review_store import FIELDS
from src.task2_evidence_selector import _list_segments, useful


_BOUNDARIES = re.compile(r"[،؛.!؟?؛\n\r]+|(?<!\w)(?:اما|ولی|ولیکن|با این حال|متاسفانه|متأسفانه|در عوض|هرچند)(?!\w)")
_AND = re.compile(r"\s+و\s+")


def _has_evaluation(text,hits):
    return any(h.polarity!="unknown" for h in hits) or bool(generic_cues(text))


def _split_and(raw,category):
    # Split only when both sides already contain an aspect and an evaluative
    # cue. «دوخت و جنس خوب» remains a coordinated phrase.
    start=0
    for m in _AND.finditer(raw):
        left=raw[start:m.start()].strip()
        right=raw[m.end():].strip()
        l,r=norm(left),norm(right)
        lh,rh=aspect_hits(l,category),aspect_hits(r,category)
        if lh and rh and _has_evaluation(l,lh) and (_has_evaluation(r,rh) or re.search(r"خواهد|احتمالا|ممکنه",r)):
            yield left
            start=m.end()
    yield raw[start:].strip()


def _windows(raw,max_chars=540):
    """Use overlapping *literal* word windows for unusual long clauses."""
    if len(raw)<=max_chars:
        yield raw
        return
    words=list(re.finditer(r"\S+",raw))
    i=0
    while i<len(words):
        j=i+1
        while j<len(words) and words[j].end()-words[i].start()<=max_chars:
            j+=1
        yield raw[words[i].start():words[j-1].end()]
        if j==len(words):break
        i=max(i+1,j-6)


def clauses(raw,field,category):
    if not useful(raw):
        return
    pieces=_list_segments(raw) if field in {"advantages_raw","disadvantages_raw"} else [raw]
    for piece in pieces:
        for segment in re.split(r"(?<!\w)(?=فقط\s)",piece):
            for segment in _BOUNDARIES.split(segment):
                if not useful(segment):
                    continue
                for part in _split_and(segment.strip(),category):
                    if useful(part):
                        yield from _windows(part)


def extract_mentions(row,category):
    pid,cid=row["product_id"],row["comment_id"]
    seen=set()
    for field in FIELDS:
        raw=row.get(field)
        for quote in clauses(raw,field,category):
            # Exact source span; never use normalized text as a quotation.
            text=norm(quote)
            hits=aspect_hits(text,category)
            for aid, polarities in resolve_polarities(text,hits,field).items():
                for polarity,method in polarities:
                    key=(field,quote,aid,polarity)
                    if key not in seen:
                        seen.add(key)
                        yield Mention(pid,cid,aid,polarity,field,quote,method)
