"""Situation Model schema and provenance types."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Optional
import json
import time


def _now() -> float:
    return time.time()


@dataclass
class Provenance:
    claim_id: str
    statement: str
    source_kind: str  # user_utterance|prior_turn|retrieved_card|engine_inference|unknown
    source_id: str
    span: Optional[list] = None
    confidence: float = 1.0

    def to_dict(self):
        return asdict(self)


@dataclass
class Extraction:
    kind: str  # mention|predicate_surface|constraint_cue|literal
    text: str
    span: Optional[list] = None
    type_hint: Optional[str] = None
    attrs: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class Entity:
    id: str
    type: str
    aliases: list
    mention_ids: list = field(default_factory=list)
    properties: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class Relation:
    head: str
    predicate: str
    tail: str
    attributes: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class Constraint:
    target: str
    polarity: str  # must|must_not|temporal
    note: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class Interpretation:
    id: str
    intent: str
    entities: list  # Entity dicts
    relations: list
    events: list = field(default_factory=list)
    constraints: list = field(default_factory=list)
    temporal: list = field(default_factory=list)
    known: list = field(default_factory=list)
    unknown: list = field(default_factory=list)
    false_or_denied: list = field(default_factory=list)
    rivals: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    confidence: float = 0.5
    status: str = "active"  # active|rejected|superseded
    status_reason: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class SituationModel:
    sm_id: str
    raw_input: str
    context_raw: list
    parent_sm_id: Optional[str] = None
    intents: list = field(default_factory=list)
    extractions: list = field(default_factory=list)
    interpretations: list = field(default_factory=list)
    retrieved: list = field(default_factory=list)
    ops: list = field(default_factory=list)
    validator_outcome: Optional[str] = None
    planner_act: Optional[str] = None
    planner_target: Optional[str] = None
    created_at: float = field(default_factory=_now)

    def to_dict(self):
        return asdict(self)

    def dumps(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


def new_sm_id(prefix: str = "sm") -> str:
    return f"{prefix}_{int(_now() * 1000)}"
