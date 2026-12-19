"""Phase 3 tests: triple extraction, entity resolution, and GraphStore consistency."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

from app.config import Settings
from app.graph.entity_resolution import EntityResolver, make_entity_id
from app.graph.extractor import (
    build_extraction_prompt,
    deduplicate_triples,
    extract_triples_from_chunk,
    filter_and_normalize_extracted,
    normalize_predicate,
)
from app.graph.schema import (
    Entity,
    EntityType,
    ExtractedEntity,
    ExtractedGraph,
    ExtractedRelation,
)
from app.graph.store import NetworkXGraphStore
from app.ingestion.chunking import TextChunk
from app.llm_client import LLMClient
from tests.conftest import DeterministicEmbedder


def _chunk(doc: str, text: str, cid: str) -> TextChunk:
    return TextChunk(
        chunk_id=cid,
        filename=doc,
        page=1,
        page_label="p.1",
        text=text,
        token_count=len(text.split()),
    )


def test_predicate_normalization_and_quality_filter() -> None:
    assert normalize_predicate("Worked At!") == "worked_at"
    assert normalize_predicate("  built--the ") == "built_the"

    raw = ExtractedGraph(
        entities=[
            ExtractedEntity(name="Ravi", type="PERSON"),
            ExtractedEntity(name="Infosys", type="COMPANY"),
            ExtractedEntity(name="it", type="OTHER"),
        ],
        relations=[
            ExtractedRelation(subject="Ravi", predicate="Worked At", object="Infosys"),
            ExtractedRelation(subject="it", predicate="uses", object="Infosys"),  # pronoun -> dropped
            ExtractedRelation(subject="Ravi", predicate="is", object="Infosys"),  # weak verb -> dropped
            ExtractedRelation(subject="Ravi", predicate="knows", object="Ravi"),  # self-loop -> dropped
            ExtractedRelation(subject="Ravi", predicate="worked_at", object="Infosys"),  # dup -> dropped
        ],
    )
    triples = filter_and_normalize_extracted(raw, _chunk("doc1.txt", "Ravi worked at Infosys.", "c1"))
    assert len(triples) == 1
    assert triples[0].subject_type == EntityType.PERSON
    assert triples[0].object_type == EntityType.ORG
    assert triples[0].predicate == "worked_at"


def test_extractor_skips_invalid_llm_output() -> None:
    llm = LLMClient(Settings())
    llm.generate_json = AsyncMock(return_value=None)
    triples = asyncio.run(extract_triples_from_chunk(llm, _chunk("bad.txt", "text", "c0")))
    assert triples == []


def test_entity_resolution_merges_same_type_and_blocks_cross_type() -> None:
    resolver = EntityResolver(embedder=DeterministicEmbedder(), fuzzy_threshold=85.0)
    existing = [
        Entity(id="org:infosys", name="Infosys", type=EntityType.ORG, aliases=["Infosys"], documents=["doc1.txt"]),
        Entity(id="technology:aws", name="AWS", type=EntityType.TECHNOLOGY, aliases=["AWS"], documents=["doc3.txt"]),
        Entity(id="project:apple", name="Apple", type=EntityType.PROJECT, aliases=["Apple"], documents=["d1.txt"]),
    ]

    # Suffix normalization merge
    eid, merged = asyncio.run(resolver.resolve("Infosys Ltd.", EntityType.ORG, existing))
    assert merged is True and eid == "org:infosys"

    # Alias table merge
    eid_aws, merged_aws = asyncio.run(resolver.resolve("Amazon Web Services", EntityType.TECHNOLOGY, existing))
    assert merged_aws is True and eid_aws == "technology:aws"

    # Fuzzy match merge
    eid_fuzz, merged_fuzz = asyncio.run(resolver.resolve("Infosyss", EntityType.ORG, existing))
    assert merged_fuzz is True and eid_fuzz == "org:infosys"

    # Never merge different types even with identical name
    eid_diff, merged_diff = asyncio.run(resolver.resolve("Apple", EntityType.ORG, existing))
    assert merged_diff is False and eid_diff == "org:apple"

    # OTHER can merge into a known type (prevents duplicate other:infosys + org:infosys nodes)
    eid_other, merged_other = asyncio.run(resolver.resolve("Infosys", EntityType.OTHER, existing))
    assert merged_other is True and eid_other == "org:infosys"


def test_known_tech_and_compliance_type_refinement() -> None:
    raw = ExtractedGraph(
        entities=[
            ExtractedEntity(name="the MedPulse platform", type="PROJECT"),
            ExtractedEntity(name="Python", type="OTHER"),
            ExtractedEntity(name="HIPAA", type="OTHER"),
            ExtractedEntity(name="04 / 08", type="OTHER"),
        ],
        relations=[
            ExtractedRelation(subject="the MedPulse platform", predicate="uses", object="Python"),
            ExtractedRelation(subject="the MedPulse platform", predicate="requires", object="HIPAA"),
            ExtractedRelation(subject="the MedPulse platform", predicate="built", object="04 / 08"),
        ],
    )
    triples = filter_and_normalize_extracted(raw, _chunk("doc.txt", "MedPulse uses Python and HIPAA.", "c9"))
    assert len(triples) == 2
    assert triples[0].subject_name == "MedPulse platform"
    assert triples[0].object_type == EntityType.TECHNOLOGY
    assert triples[1].object_type == EntityType.CONCEPT


def test_directionality_prompt_and_triple_deduplication() -> None:
    prompt = build_extraction_prompt("Maya left Acme to join Nimbus.")
    assert "left" in prompt and "joined" in prompt
    assert "monitored_by" in prompt

    low = filter_and_normalize_extracted(
        ExtractedGraph(
            entities=[ExtractedEntity(name="Maya", type="PERSON"), ExtractedEntity(name="Acme", type="ORG")],
            relations=[
                ExtractedRelation(subject="Maya", predicate="left", object="Acme", confidence=0.6),
                ExtractedRelation(subject="Maya", predicate="related_to", object="Acme", confidence=0.9),
            ],
        ),
        _chunk("doc1.txt", "Maya left Acme.", "c1"),
    )
    high = filter_and_normalize_extracted(
        ExtractedGraph(
            entities=[ExtractedEntity(name="Maya", type="PERSON"), ExtractedEntity(name="Acme", type="ORG")],
            relations=[
                ExtractedRelation(subject="Maya", predicate="left", object="Acme", confidence=0.95),
            ],
        ),
        _chunk("doc2.txt", "Maya left Acme in 2025.", "c2"),
    )
    # Vague predicate related_to must be dropped
    assert len(low) == 1
    deduped = deduplicate_triples(low + high)
    assert len(deduped) == 1
    assert deduped[0].provenance.confidence == 0.95
    assert deduped[0].provenance.filename == "doc2.txt"


def test_graph_store_three_doc_multihop_and_delete(tmp_path: Path) -> None:
    store = NetworkXGraphStore(tmp_path / "graph.json")
    resolver = EntityResolver(embedder=DeterministicEmbedder())

    t1 = filter_and_normalize_extracted(
        ExtractedGraph(
            entities=[ExtractedEntity(name="Ravi", type="PERSON"), ExtractedEntity(name="Infosys", type="ORG")],
            relations=[ExtractedRelation(subject="Ravi", predicate="worked_at", object="Infosys")],
        ),
        _chunk("doc1.txt", "Ravi worked at Infosys.", "c1"),
    )
    t2 = filter_and_normalize_extracted(
        ExtractedGraph(
            entities=[ExtractedEntity(name="Infosys Ltd", type="ORG"), ExtractedEntity(name="PayFlow", type="PROJECT")],
            relations=[ExtractedRelation(subject="Infosys Ltd", predicate="built", object="PayFlow")],
        ),
        _chunk("doc2.txt", "Infosys Ltd built the PayFlow app.", "c2"),
    )
    t3 = filter_and_normalize_extracted(
        ExtractedGraph(
            entities=[
                ExtractedEntity(name="PayFlow", type="PROJECT"),
                ExtractedEntity(name="Python", type="TECHNOLOGY"),
                ExtractedEntity(name="AWS", type="TECHNOLOGY"),
            ],
            relations=[
                ExtractedRelation(subject="PayFlow", predicate="uses", object="Python"),
                ExtractedRelation(subject="PayFlow", predicate="uses", object="AWS"),
            ],
        ),
        _chunk("doc3.txt", "PayFlow uses Python and AWS.", "c3"),
    )

    asyncio.run(store.add_triples(t1, resolver=resolver))
    asyncio.run(store.add_triples(t2, resolver=resolver))
    asyncio.run(store.add_triples(t3, resolver=resolver))

    stats = store.stats()
    # Infosys and Infosys Ltd must merge into ONE node!
    assert stats["nodes"] == 5  # Ravi, Infosys, PayFlow, Python, AWS
    assert stats["edges"] == 4

    ravi_id = make_entity_id("Ravi", EntityType.PERSON)
    nbrs = store.neighbors(ravi_id, hops=3, max_nodes=20)
    names = {n["name"] for n in nbrs["nodes"]}
    assert {"Ravi", "Infosys", "PayFlow", "Python", "AWS"}.issubset(names)

    # Shortest path connects Ravi -> Infosys -> PayFlow -> Python
    paths = store.shortest_paths(ravi_id, make_entity_id("Python", EntityType.TECHNOLOGY))
    assert len(paths) >= 1
    assert len(paths[0]) == 3

    # Persistence reload check
    reloaded = NetworkXGraphStore(tmp_path / "graph.json")
    reloaded.load()
    assert reloaded.stats()["nodes"] == 5
    assert reloaded.stats()["edges"] == 4

    # Deleting doc1 removes Ravi's edge and orphaned Ravi node, keeping Infosys (still in doc2)
    summary = reloaded.remove_document("doc1.txt")
    assert summary["edges_removed"] == 1
    assert summary["nodes_removed"] == 1
    assert reloaded.get_entity(ravi_id) is None
    infosys_id = make_entity_id("Infosys", EntityType.ORG)
    assert reloaded.get_entity(infosys_id) is not None
    assert "doc1.txt" not in reloaded.get_entity(infosys_id)["documents"]
