"""Typed, immutable internal contracts; public results remain JSON dictionaries."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

Polarity = Literal["positive", "negative", "unknown"]


@dataclass(frozen=True)
class Aspect:
    id: str
    label: str
    group: str
    aliases: tuple[str, ...]
    positive: tuple[str, ...] = ()
    negative: tuple[str, ...] = ()
    categories: tuple[str, ...] = ("all",)


@dataclass(frozen=True)
class Hit:
    aspect_id: str
    start: int
    end: int
    polarity: Polarity = "unknown"


@dataclass(frozen=True)
class Mention:
    product_id: int
    comment_id: int
    aspect_id: str
    polarity: Polarity
    field: str
    quote: str
    method: str
    target: Literal["selected", "other", "uncertain"] = "selected"
    confidence: float | None = None
    model_label: str | None = None


@dataclass(frozen=True)
class QueryIntent:
    kind: str
    aspects: tuple[str, ...] = ()
    polarity: str | None = None
    numeric: bool = False
    synthesis: bool = False

    @property
    def supported(self):
        return self.kind != "legacy"
