"""Aggregate unique review IDs by facet and sign, independent of top_k.

One review can contain different opinions or both signs for the same facet.
A mixed review is included once in each supported sign, with its own mixed
column. Unknowns are mentions without either explicit sign.
"""
from __future__ import annotations
from collections import defaultdict
from .taxonomy import BY_ID, expand
from .validator import valid_mention

def evidence_dict(m,row):
    a=BY_ID[m.aspect_id]
    return {"comment_id":m.comment_id,"product_id":m.product_id,"text":m.quote,
            "source":row.get("source_fields",{}).get(m.field,m.field),"field":m.field,
            "polarity":m.polarity,"aspect_id":a.id,"aspect_label":a.label,
            "themes":[a.label],"method":m.method,
            "target":m.target,"confidence":m.confidence,"model_label":m.model_label,
            "recommendation_status":row.get("recommendation_status"),"rating_5":row.get("rating_5")}


def _rank(m):
    # Prefer a direct contextual assertion, then readable real excerpts.
    return (m.method not in {"clause_context","transformer_confirmed","transformer_contextual","target_scope_comparison","llm_contextual_extraction"},m.field not in {"body_raw","advantages_raw","disadvantages_raw"},
            abs(min(len(m.quote),540)-75),m.comment_id,m.field,m.quote)

def aggregate(rows,mentions,product_id,denominator,category):
    index={}; by_aspect=defaultdict(lambda:defaultdict(dict))
    for m in mentions:
        if not valid_mention(m,rows,product_id):
            continue
        signs=by_aspect[m.aspect_id][m.comment_id]
        previous=signs.get(m.polarity)
        if previous is None or _rank(m)<_rank(previous):
            signs[m.polarity]=m
    for aid, by_id in by_aspect.items():
        # A bare field label is weaker than explicit aspect-level wording.
        # Contradictory explicit statements remain mixed; a noisy list hint
        # cannot create a false second polarity against a clear sentence.
        for signs in by_id.values():
            explicit={p for p in ("positive","negative") if p in signs and signs[p].method in {"clause_context","transformer_confirmed","transformer_contextual","target_scope_comparison","llm_contextual_extraction","lexical_context_fallback"}}
            if len(explicit)==1:
                opposite="negative" if "positive" in explicit else "positive"
                if opposite in signs and signs[opposite].method=="structured_field_hint":
                    del signs[opposite]
        pos={cid for cid, signs in by_id.items() if "positive" in signs}
        neg={cid for cid, signs in by_id.items() if "negative" in signs}
        unknown=set(by_id)-pos-neg
        samples={}
        for polarity, ids in (("positive",pos),("negative",neg),("unknown",unknown)):
            samples[polarity]=[by_id[cid][polarity] for cid in ids]
            samples[polarity].sort(key=_rank)
        a=BY_ID[aid]
        index[aid]={"aspect_id":aid,"label":a.label,"group":a.group,"denominator":denominator,
            "mentioned_count":len(by_id),"positive_count":len(pos),"negative_count":len(neg),
            "positive_only":len(pos-neg),"negative_only":len(neg-pos),"mixed_count":len(pos&neg),
            "unknown_count":len(unknown),"positive_ids":pos,"negative_ids":neg,"unknown_ids":unknown,
            "mentioned_ids":set(by_id),"samples":samples}
    return index


def select(index,spec,category):
    target=expand(spec.aspects,category) if spec.aspects else set(index)
    entries=[row for aid,row in index.items() if aid in target]
    relevant=set().union(*(r["mentioned_ids"] for r in entries)) if entries else set()
    positives=sorted((r for r in entries if r["positive_count"]),key=lambda r:(-r["positive_count"],r["aspect_id"]))
    negatives=sorted((r for r in entries if r["negative_count"]),key=lambda r:(-r["negative_count"],r["aspect_id"]))
    if spec.polarity=="positive":
        negatives=[]
    elif spec.polarity=="negative":
        positives=[]
    # Rank all requested aspects; UI can expose the full table without
    # allowing a limited witness count to change the result.
    if spec.polarity:
        relevant=set().union(*(r[spec.polarity+"_ids"] for r in entries)) if entries else set()
    return entries, positives, negatives, relevant


def serial_row(row,rows,*,samples_per_sign=2):
    excluded={"positive_ids","negative_ids","unknown_ids","mentioned_ids","samples"}
    data={k:v for k,v in row.items() if k not in excluded}
    data["evidence"]={pol:[evidence_dict(m,rows[m.comment_id]) for m in samples[:samples_per_sign]]
                      for pol,samples in row["samples"].items()}
    return data


def pick_evidence(entries,positives,negatives,rows,limit):
    """Balanced examples, unique comment_id for the legacy response contract."""
    queues=[r["samples"]["positive"] for r in positives[:5]]+[r["samples"]["negative"] for r in negatives[:5]]
    if not queues:
        queues=[r["samples"]["unknown"] for r in entries]
    chosen=[]; seen=set()
    for depth in range(max((len(q) for q in queues),default=0)):
        for q in queues:
            if depth<len(q) and q[depth].comment_id not in seen:
                m=q[depth];seen.add(m.comment_id);chosen.append(evidence_dict(m,rows[m.comment_id]))
                if len(chosen)>=limit:return chosen
    return chosen
