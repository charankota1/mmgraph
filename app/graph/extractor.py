"""Knowledge graph triple extraction from text chunks via LLMClient."""

from __future__ import annotations

import logging
import re

from app.graph.schema import (
    EntityType,
    ExtractedGraph,
    Provenance,
    ResolvedTriple,
    coerce_entity_type,
)
from app.ingestion.chunking import TextChunk
from app.llm_client import LLMClient

logger = logging.getLogger(__name__)

_NON_WORD_RE = re.compile(r"[^a-z0-9]+")
_PRONOUNS = frozenset(
    {
        "it",
        "he",
        "she",
        "they",
        "them",
        "his",
        "her",
        "their",
        "this",
        "that",
        "these",
        "those",
        "we",
        "you",
        "i",
        "who",
        "which",
        "there",
        "here",
        "someone",
        "something",
    }
)
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
_ALPHA_RE = re.compile(r"[A-Za-z]{2,}")
_LOW_QUALITY_PREDICATES = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "has_a",
        "have",
        "has",
        "be",
        "thing",
        "related_to",
        "associated_with",
    }
)

# Safety-net typing for widely known tech/compliance terms when small local models emit OTHER.
_KNOWN_TECH_TERMS = frozenset(
    {
        "python", "java", "javascript", "typescript", "go", "scala", "rust", "c++",
        "fastapi", "spring boot", "react", "graphql", "pytorch", "tensorflow",
        "postgresql", "mysql", "mongodb", "redis", "sqlite", "faiss",
        "apache kafka", "kafka", "apache airflow", "airflow",
        "kubernetes", "docker", "terraform", "hashicorp vault",
        "aws", "amazon web services", "gcp", "google cloud", "google cloud platform", "azure",
        "ollama", "whisper", "claude code", "tls 1.3", "hl7 fhir",
    }
)
_KNOWN_CONCEPT_TERMS = frozenset(
    {"hipaa", "gdpr", "pci-dss", "iso-27001", "soc 2", "soc 2 type ii", "rbac", "role-based access control"}
)

EXTRACTION_SYSTEM_PROMPT = (
    "You extract factual knowledge graph triples strictly from the given text. "
    "No speculation, no pronouns, no outside facts. "
    "Preserve exact relation directionality and verb meaning: subject performs or holds the predicate toward object. "
    "For compound clauses like 'X left Y to join Z', emit separate triples (X, left, Y) and (X, joined, Z) — "
    "never combine them as (X, left, Z) or swap subject and object. "
    "Choose precise predicates matching the text's exact verb semantics (e.g., worked_at, left, joined, reports_to, "
    "built, adopted, partnered_with, uses, monitored_by, deployed_on, stores_in, requires, located_in, launched_in, holds). "
    "Never use vague or inverted predicates such as built_in when the text means uses, deployed_on, or monitored_by. "
    "Allowed types: PERSON, ORG, PROJECT, TECHNOLOGY, LOCATION, DATE, CONCEPT, OTHER. "
    "Predicates must be concise lowercase snake_case. Return ONLY one valid JSON object."
)


def normalize_predicate(raw: str) -> str:
    """Convert an arbitrary predicate phrase into lowercase snake_case."""
    cleaned = _NON_WORD_RE.sub("_", raw.strip().lower()).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned[:60]


def _clean_entity_name(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw.strip()).strip(".,;:()[]{}\"'")
    cleaned = _LEADING_ARTICLE_RE.sub("", cleaned).strip()
    return cleaned


def _refine_entity_type(name: str, detected: EntityType) -> EntityType:
    if detected != EntityType.OTHER:
        return detected
    low = name.strip().lower()
    if low in _KNOWN_TECH_TERMS:
        return EntityType.TECHNOLOGY
    if low in _KNOWN_CONCEPT_TERMS:
        return EntityType.CONCEPT
    if re.fullmatch(r"(19|20)\d{2}", low):
        return EntityType.DATE
    return detected


def _is_low_quality_entity(name: str) -> bool:
    stripped = name.strip()
    if len(stripped) < 2 or len(stripped) > 100:
        return True
    if stripped.lower() in _PRONOUNS:
        return True
    # Drop pure punctuation/slash fragments like "04 / 08" unless it's a 4-digit year.
    if not _ALPHA_RE.search(stripped) and not re.fullmatch(r"(19|20)\d{2}", stripped):
        return True
    return False


def build_extraction_prompt(text: str, max_triples: int = 15) -> str:
    """Build a compact few-shot extraction prompt tuned for directionality and predicate precision."""
    snippet = text.strip()[:3000]
    return (
        f"Extract up to {max_triples} explicit factual triples from TEXT.\n"
        "Rules:\n"
        "- Use exact entity names (no pronouns). Keep entity types accurate.\n"
        "- Keep exact directionality: for 'X left Y to join Z', emit (X, left, Y) and (X, joined, Z) — never (X, left, Z).\n"
        "- Match exact verb semantics (e.g. monitored_by, uses, deployed_on); do not emit vague/wrong predicates like built_in for tools or monitoring.\n"
        "- Do not emit duplicate (subject, predicate, object) triples.\n\n"
        "EXAMPLES:\n"
        'Text: "Asha works at NovaLabs in Pune. NovaLabs built PulseAPI using Python and AWS."\n'
        'JSON: {"entities":[{"name":"Asha","type":"PERSON"},{"name":"NovaLabs","type":"ORG"},'
        '{"name":"Pune","type":"LOCATION"},{"name":"PulseAPI","type":"PROJECT"},'
        '{"name":"Python","type":"TECHNOLOGY"},{"name":"AWS","type":"TECHNOLOGY"}],'
        '"relations":[{"subject":"Asha","predicate":"works_at","object":"NovaLabs"},'
        '{"subject":"Asha","predicate":"located_in","object":"Pune"},'
        '{"subject":"NovaLabs","predicate":"built","object":"PulseAPI"},'
        '{"subject":"PulseAPI","predicate":"uses","object":"Python"},'
        '{"subject":"PulseAPI","predicate":"uses","object":"AWS"}]}\n'
        'Text: "Maya left Acme to join Nimbus. Nimbus is monitored by Prometheus."\n'
        'JSON: {"entities":[{"name":"Maya","type":"PERSON"},{"name":"Acme","type":"ORG"},'
        '{"name":"Nimbus","type":"ORG"},{"name":"Prometheus","type":"TECHNOLOGY"}],'
        '"relations":[{"subject":"Maya","predicate":"left","object":"Acme"},'
        '{"subject":"Maya","predicate":"joined","object":"Nimbus"},'
        '{"subject":"Nimbus","predicate":"monitored_by","object":"Prometheus"}]}\n\n'
        f"TEXT:\n{snippet}\n\n"
        "JSON:"
    )


def deduplicate_triples(triples: list[ResolvedTriple]) -> list[ResolvedTriple]:
    """Deduplicate ResolvedTriples on canonical (subject, predicate, object), keeping highest confidence."""
    best_by_key: dict[tuple[str, str, str], ResolvedTriple] = {}
    for triple in triples:
        key = (
            triple.subject_name.strip().lower(),
            normalize_predicate(triple.predicate),
            triple.object_name.strip().lower(),
        )
        existing = best_by_key.get(key)
        if existing is None or triple.provenance.confidence > existing.provenance.confidence:
            best_by_key[key] = triple
    return list(best_by_key.values())


def filter_and_normalize_extracted(
    extracted: ExtractedGraph,
    chunk: TextChunk,
    max_triples: int = 15,
) -> list[ResolvedTriple]:
    """Validate extracted entities/relations, enforce types & snake_case, and drop noise."""
    type_lookup: dict[str, EntityType] = {}
    for ent in extracted.entities:
        clean_name = _clean_entity_name(ent.name)
        if _is_low_quality_entity(clean_name):
            continue
        etype = _refine_entity_type(clean_name, coerce_entity_type(ent.type))
        type_lookup[clean_name.lower()] = etype

    triples: list[ResolvedTriple] = []
    seen_keys: set[tuple[str, str, str]] = set()
    snippet = chunk.text.strip().replace("\n", " ")[:260]

    for rel in extracted.relations:
        subj = _clean_entity_name(rel.subject)
        obj = _clean_entity_name(rel.object)
        pred = normalize_predicate(rel.predicate)
        if not pred or pred in _LOW_QUALITY_PREDICATES:
            continue
        if _is_low_quality_entity(subj) or _is_low_quality_entity(obj):
            continue
        if subj.lower() == obj.lower():
            continue

        dedup_key = (subj.lower(), pred, obj.lower())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        subj_type = _refine_entity_type(subj, type_lookup.get(subj.lower(), EntityType.OTHER))
        obj_type = _refine_entity_type(obj, type_lookup.get(obj.lower(), EntityType.OTHER))
        conf = max(0.1, min(1.0, float(rel.confidence if rel.confidence is not None else 0.85)))

        triples.append(
            ResolvedTriple(
                subject_name=subj,
                subject_type=subj_type,
                predicate=pred,
                object_name=obj,
                object_type=obj_type,
                provenance=Provenance(
                    filename=chunk.filename,
                    page=chunk.page,
                    page_label=chunk.page_label,
                    chunk_id=chunk.chunk_id,
                    snippet=snippet,
                    confidence=conf,
                    source_kind=chunk.source_kind,
                ),
            )
        )
        if len(triples) >= max_triples:
            break

    return triples


async def extract_triples_from_chunk(
    llm_client: LLMClient,
    chunk: TextChunk,
    max_triples: int = 15,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> list[ResolvedTriple]:
    """Extract normalized triples from a single TextChunk using LLMClient."""
    if len(chunk.text.strip()) < 20 or len(_ALPHA_RE.findall(chunk.text)) < 3:
        return []
    prompt = build_extraction_prompt(chunk.text, max_triples=max_triples)
    extracted = await llm_client.generate_json(
        prompt=prompt,
        schema=ExtractedGraph,
        system=EXTRACTION_SYSTEM_PROMPT,
        provider=provider,
        model=model,
        api_key=api_key,
        max_json_retries=1,
        context_label=f"extract:{chunk.filename}:{chunk.chunk_id}",
    )
    if extracted is None:
        logger.warning(
            "Skipping graph extraction for chunk %s in '%s' after invalid/failed LLM output.",
            chunk.chunk_id,
            chunk.filename,
        )
        return []
    return filter_and_normalize_extracted(extracted, chunk, max_triples=max_triples)
