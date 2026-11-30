"""Source-level guard and constrained synthesis validation.

The exact-span check proves provenance, not semantic perfection; annotated
evaluation measures the local labels separately.
"""
from __future__ import annotations
from .taxonomy import BY_ID

def valid_mention(mention, rows, product_id):
    row=rows.get(mention.comment_id)
    return bool(row and mention.product_id==product_id==row["product_id"]
                and mention.aspect_id in BY_ID
                and getattr(mention,"target","selected")=="selected"
                and mention.polarity in {"positive","negative","unknown"}
                and isinstance(mention.quote,str) and mention.quote.strip()
                and mention.quote in (row.get(mention.field) or ""))


def validate_plan(plan, candidates, ambiguous):
    """Model selects IDs of existing facts; it cannot add facts/quantities.

    Uncertain labels must cite a supplied unknown-polarity source exactly.
    They remain uncounted and are clearly distinguished in the interface.
    """
    if not isinstance(plan,dict) or set(plan)!={"highlights","uncertain"}:
        raise ValueError("Invalid ABSA summary schema")
    selected=plan["highlights"]; unknown=plan["uncertain"]
    if not isinstance(selected,list) or len(selected)>4 or not isinstance(unknown,list) or len(unknown)>2:
        raise ValueError("Unbounded summary")
    if candidates and not selected:
        raise ValueError("Missing highlight")
    allowed={row["id"] for row in candidates}
    if any(not isinstance(x,str) or x not in allowed for x in selected) or len(set(selected))!=len(selected):
        raise ValueError("Unknown/duplicate fact")
    by_id={row["id"]:row for row in ambiguous}; seen=set(); verified=[]
    for entry in unknown:
        if not isinstance(entry,dict) or set(entry) not in ({"id","polarity","quote"},{"id","polarity","quote","aspect_id"}):
            raise ValueError("Invalid uncertain assertion")
        ref=entry["id"]
        if not isinstance(ref,str) or ref not in by_id or ref in seen or entry["polarity"] not in ("positive","negative"):
            raise ValueError("Unknown ambiguous witness")
        row=by_id[ref]
        if not isinstance(entry["quote"],str) or entry["quote"]!=row["quote"]:
            raise ValueError("Non-verbatim ambiguous witness")
        aid=entry.get("aspect_id",row["aspect_id"])
        if not isinstance(aid,str) or aid not in row["allowed_aspects"] or aid not in BY_ID:
            raise ValueError("Unknown or unrelated model aspect")
        seen.add(ref)
        verified.append({**{k:v for k,v in row.items() if k!="allowed_aspects"},
                         "aspect_id":aid,"label":BY_ID[aid].label,
                         "suggested_polarity":entry["polarity"],"counted":False})
    # Preserve contrast in a balanced question when both sides are available.
    signs={row["focus"] for row in candidates}
    chosen={row["focus"] for row in candidates if row["id"] in selected}
    if {"positive","negative"}<=signs and not {"positive","negative"}<=chosen:
        raise ValueError("Summary omitted a supported side")
    return list(selected),verified


def validate_contextual_plan(plan, candidates, rows, product_id, category):
    """Ground remote *extraction* in the exact candidate and original field.

    A structural validator cannot certify semantic accuracy. It restricts
    IDs, entity scope, taxonomy, span and label; no free-form counts.
    """
    from .target_scope import facet_scope
    if not isinstance(plan,dict) or set(plan)!={"decisions"}:
        raise ValueError("Invalid contextual extraction schema")
    decisions=plan["decisions"]
    if not isinstance(decisions,list) or len(decisions)!=len(candidates):
        raise ValueError("One decision per supplied unit is required")
    allowed={c["id"]:c for c in candidates};seen=set();result=[]
    for d in decisions:
        if not isinstance(d,dict) or set(d)!={"id","aspect_id","target","polarity","quote"}:
            raise ValueError("Invalid contextual decision")
        key=d["id"]
        if not isinstance(key,str) or key in seen or key not in allowed:
            raise ValueError("Unknown or duplicate source unit")
        seen.add(key); c=allowed[key];row=rows.get(c["comment_id"])
        if not row or row["product_id"]!=product_id or c["product_id"]!=product_id:
            raise ValueError("Cross-product evidence")
        if d["target"] not in ("selected","other","uncertain") or d["polarity"] not in ("positive","negative","unknown"):
            raise ValueError("Invalid target or polarity")
        aid=d["aspect_id"];quote=d["quote"]
        if aid is not None and (not isinstance(aid,str) or aid not in c["allowed_aspects"] or aid not in BY_ID):
            raise ValueError("Unauthorized aspect")
        if d["target"]!="selected" and d["polarity"]!="unknown":
            raise ValueError("Other/unknown target cannot carry selected-product sign")
        if quote is not None and (not isinstance(quote,str) or not 2<=len(quote)<=240 or
                 quote not in c["focus"] or quote not in (row.get(c["field"]) or "")):
            raise ValueError("Non-verbatim contextual evidence")
        if d["target"]=="selected" and (aid is not None or d["polarity"]!="unknown"):
            if aid is None or quote is None:raise ValueError("Counted signal must have facet and exact evidence")
            target,forced,_=facet_scope(c["focus"],category,aid,"selected")
            if target in ("other","absent") or (forced is not None and forced!=d["polarity"]):
                raise ValueError("Model conflicts with an explicit target-scope or aspect-presence guard")
            if aid=="freshness" and facet_scope(quote,category,aid,"selected")[0]=="absent":
                raise ValueError("Quoted span does not establish freshness or expiry")
        result.append((c,d))
    return result
