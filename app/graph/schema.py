"""Pydantic schema models for knowledge graph entities, relations, and provenance."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class EntityType(StrEnum):
    """Canonical entity types supported by GraphLens."""

    PERSON = "PERSON"
    ORG = "ORG"
    PROJECT = "PROJECT"
    TECHNOLOGY = "TECHNOLOGY"
    LOCATION = "LOCATION"
    DATE = "DATE"
    CONCEPT = "CONCEPT"
    OTHER = "OTHER"


ENTITY_TYPES: frozenset[str] = frozenset(t.value for t in EntityType)


def coerce_entity_type(raw: str | None) -> EntityType:
    """Normalize an entity type string into a valid EntityType enum member."""
    if not raw:
        return EntityType.OTHER
    cleaned = raw.strip().upper()
    aliases = {
        "ORGANIZATION": "ORG",
        "COMPANY": "ORG",
        "EMPLOYER": "ORG",
        "PRODUCT": "PROJECT",
        "APP": "PROJECT",
        "APPLICATION": "PROJECT",
        "SYSTEM": "PROJECT",
        "TECH": "TECHNOLOGY",
        "TOOL": "TECHNOLOGY",
        "LANGUAGE": "TECHNOLOGY",
        "FRAMEWORK": "TECHNOLOGY",
        "CLOUD": "TECHNOLOGY",
        "PLACE": "LOCATION",
        "CITY": "LOCATION",
        "COUNTRY": "LOCATION",
        "TIME": "DATE",
        "YEAR": "DATE",
        "TERM": "CONCEPT",
        "TOPIC": "CONCEPT",
        "IMAGE": "OTHER",
        "TABLE": "OTHER",
    }
    mapped = aliases.get(cleaned, cleaned)
    try:
        return EntityType(mapped)
    except ValueError:
        return EntityType.OTHER


class Provenance(BaseModel):
    """Source attribution for an extracted relationship edge."""

    filename: str
    page: int = 1
    page_label: str = "p.1"
    chunk_id: str = ""
    snippet: str = ""
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    source_kind: str = "text"


class Entity(BaseModel):
    """Canonical graph node with cross-document aliases and source tracking."""

    id: str
    name: str
    type: EntityType = EntityType.OTHER
    aliases: list[str] = Field(default_factory=list)
    documents: list[str] = Field(default_factory=list)


class Relation(BaseModel):
    """Directed graph edge with provenance list."""

    id: str
    source: str
    target: str
    predicate: str
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    provenance: list[Provenance] = Field(default_factory=list)


class ExtractedEntity(BaseModel):
    """Raw entity emitted by the LLM extractor."""

    name: str
    type: str = "OTHER"


class ExtractedRelation(BaseModel):
    """Raw triple emitted by the LLM extractor."""

    subject: str
    predicate: str
    object: str
    confidence: float = 0.85


class ExtractedGraph(BaseModel):
    """Strict JSON schema requested from the LLM per chunk."""

    entities: list[ExtractedEntity] = Field(default_factory=list)
    relations: list[ExtractedRelation] = Field(default_factory=list)


class ResolvedTriple(BaseModel):
    """Validated, normalized triple with source provenance ready for GraphStore insertion."""

    subject_name: str
    subject_type: EntityType
    predicate: str
    object_name: str
    object_type: EntityType
    provenance: Provenance
    metadata: dict[str, Any] = Field(default_factory=dict)
