"""Phase 4 tests: hybrid RRF fusion, 3-doc multi-hop RAG, retrieval modes, and ENABLE_GRAPH=false."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.config import Settings
from app.generation.answer import ANSWER_SYSTEM_PROMPT, build_answer_prompt
from app.graph.schema import ExtractedEntity, ExtractedGraph, ExtractedRelation
from app.llm_client import LLMClient
from app.main import create_app
from app.pipeline import GraphLensPipeline
from app.retrieval.graph_retrieval import _select_diverse_facts
from app.retrieval.hybrid import fuse_retrieval_results
from app.retrieval.vector_store import VectorHit
from tests.conftest import DeterministicEmbedder, parse_sse_events


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        data_dir=data_dir,
        sqlite_path=data_dir / "graphlens.db",
        faiss_index_path=data_dir / "faiss.index",
        faiss_meta_path=data_dir / "faiss_meta.json",
        graph_path=data_dir / "graph.json",
        uploads_dir=data_dir / "uploads",
        images_dir=data_dir / "images",
        **overrides,
    )


def _mock_generate_json_for_three_docs(prompt: str, schema, **kwargs):
    ctx = kwargs.get("context_label", "")
    if "doc1.txt" in ctx:
        return ExtractedGraph(
            entities=[ExtractedEntity(name="Ravi", type="PERSON"), ExtractedEntity(name="Infosys", type="ORG")],
            relations=[ExtractedRelation(subject="Ravi", predicate="worked_at", object="Infosys")],
        )
    if "doc2.txt" in ctx:
        return ExtractedGraph(
            entities=[ExtractedEntity(name="Infosys", type="ORG"), ExtractedEntity(name="PayFlow", type="PROJECT")],
            relations=[ExtractedRelation(subject="Infosys", predicate="built", object="PayFlow")],
        )
    if "doc3.txt" in ctx:
        return ExtractedGraph(
            entities=[
                ExtractedEntity(name="PayFlow", type="PROJECT"),
                ExtractedEntity(name="Python", type="TECHNOLOGY"),
                ExtractedEntity(name="AWS", type="TECHNOLOGY"),
            ],
            relations=[
                ExtractedRelation(subject="PayFlow", predicate="uses", object="Python"),
                ExtractedRelation(subject="PayFlow", predicate="uses", object="AWS"),
            ],
        )
    if ctx == "query_entities":
        return schema.model_validate({"entities": ["Ravi"]})
    return None


def test_hybrid_rrf_tags_and_token_budget() -> None:
    vhits = [
        VectorHit("c1", "doc1.txt", 1, "p.1", "Ravi worked at Infosys.", 0.9),
        VectorHit("c2", "doc2.txt", 1, "p.1", "Infosys built the PayFlow app.", 0.5),
    ]
    gfacts = [
        {
            "id": "e1",
            "subject": "Ravi",
            "predicate": "worked_at",
            "object": "Infosys",
            "filename": "doc1.txt",
            "page": 1,
            "chunk_id": "c1",
            "snippet": "Ravi worked at Infosys.",
            "retrieval_confidence": 0.95,
            "provenance": [{"filename": "doc1.txt", "page": 1, "chunk_id": "c1", "snippet": "Ravi worked at Infosys."}],
        },
        {
            "id": "e2",
            "subject": "PayFlow",
            "predicate": "uses",
            "object": "Python",
            "filename": "doc3.txt",
            "page": 1,
            "chunk_id": "c3",
            "snippet": "PayFlow uses Python and AWS.",
            "retrieval_confidence": 0.85,
            "provenance": [{"filename": "doc3.txt", "page": 1, "chunk_id": "c3", "snippet": "PayFlow uses Python and AWS."}],
        },
    ]
    lookup = {
        "c3": {
            "chunk_id": "c3",
            "filename": "doc3.txt",
            "page": 1,
            "page_label": "p.1",
            "text": "PayFlow uses Python and AWS.",
            "source_kind": "text",
        }
    }
    sources, facts = fuse_retrieval_results(vhits, gfacts, lookup, mode="hybrid", token_budget=600)
    by_id = {s["chunk_id"]: s for s in sources}
    assert by_id["c1"]["retrieval_source"] == "both"
    assert by_id["c2"]["retrieval_source"] == "vector"
    assert by_id["c3"]["retrieval_source"] == "graph"
    assert len(facts) == 2


def test_three_document_multihop_end_to_end(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, enable_graph=True, graph_max_hops=2)
    llm = LLMClient(settings)
    llm.generate_json = AsyncMock(side_effect=_mock_generate_json_for_three_docs)

    captured_prompts: list[str] = []

    async def fake_stream(**kwargs):
        captured_prompts.append(kwargs["prompt"])
        yield "Python and AWS (Ravi -> Infosys -> PayFlow -> Python/AWS) [doc1.txt, p.1] [doc2.txt, p.1] [doc3.txt, p.1]."

    llm.stream = fake_stream
    pipeline = GraphLensPipeline(settings=settings, llm_client=llm, embedder=DeterministicEmbedder())
    client = TestClient(create_app(app_settings=settings, llm_client=llm, pipeline=pipeline))

    for fname, body in [
        ("doc1.txt", b"Ravi worked at Infosys."),
        ("doc2.txt", b"Infosys built the PayFlow app."),
        ("doc3.txt", b"PayFlow uses Python and AWS."),
    ]:
        resp = client.post("/upload", files={"file": (fname, body, "text/plain")})
        assert resp.status_code == 200

    # Check graph endpoints
    status = client.get("/graph/status").json()
    assert status["stats"]["nodes"] == 5
    assert status["stats"]["edges"] == 4

    graph = client.get("/graph").json()
    assert len(graph["nodes"]) == 5
    assert len(graph["edges"]) == 4

    ravi_detail = client.get("/graph/entity/person:ravi").json()
    assert ravi_detail["name"] == "Ravi"
    assert len(ravi_detail["outgoing"]) == 1

    # Ask the multi-hop question in hybrid mode
    ask_resp = client.post(
        "/ask",
        json={
            "question": "What technologies were used in projects connected to Ravi's employer?",
            "retrieval_mode": "hybrid",
            "provider": "ollama",
            "k": 1,  # Plain vector with k=1 would only see doc1!
        },
    )
    assert ask_resp.status_code == 200
    events = dict(parse_sse_events(ask_resp.text))
    ge = events["graph_evidence"]
    assert len(ge["facts"]) == 4
    fact_docs = {f["filename"] for f in ge["facts"]}
    assert fact_docs == {"doc1.txt", "doc2.txt", "doc3.txt"}
    assert any("PayFlow" in p and "Python" in p or "AWS" in p for p in ge["paths"])

    # Verify prompt included BOTH required sections and all three doc facts
    assert len(captured_prompts) == 1
    prompt_text = captured_prompts[0]
    assert "DOCUMENT EXCERPTS:" in prompt_text
    assert "KNOWLEDGE GRAPH FACTS:" in prompt_text
    assert "Python" in prompt_text and "AWS" in prompt_text
    assert "doc1.txt" in prompt_text and "doc2.txt" in prompt_text and "doc3.txt" in prompt_text

    # Deleting doc2 removes its edge cleanly
    assert client.delete("/documents/doc2.txt").status_code == 200
    assert client.get("/graph/status").json()["stats"]["edges"] == 3


def test_enable_graph_false_forces_vector_mode(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, enable_graph=False)
    llm = LLMClient(settings)

    async def fake_stream(**kwargs):
        yield "Vector only answer."

    llm.stream = fake_stream
    pipeline = GraphLensPipeline(settings=settings, llm_client=llm, embedder=DeterministicEmbedder())
    client = TestClient(create_app(app_settings=settings, llm_client=llm, pipeline=pipeline))

    client.post("/upload", files={"file": ("doc1.txt", b"Ravi worked at Infosys.", "text/plain")})
    resp = client.post("/ask", json={"question": "Where did Ravi work?", "retrieval_mode": "hybrid"})
    events = dict(parse_sse_events(resp.text))
    assert events["conversation_meta"]["retrieval_mode"] == "vector"
    assert events["graph_evidence"]["facts"] == []
    assert "disabled" in (events["graph_evidence"]["fallback_note"] or "").lower()


def test_graph_extraction_empty_falls_back_to_vector(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, enable_graph=True)
    llm = LLMClient(settings)
    llm.generate_json = AsyncMock(return_value=None)

    async def fake_stream(**kwargs):
        yield "Infosys."

    llm.stream = fake_stream
    pipeline = GraphLensPipeline(settings=settings, llm_client=llm, embedder=DeterministicEmbedder())
    client = TestClient(create_app(app_settings=settings, llm_client=llm, pipeline=pipeline))

    client.post("/upload", files={"file": ("doc1.txt", b"Ravi worked at Infosys.", "text/plain")})
    resp = client.post("/ask", json={"question": "Where did Ravi work?", "retrieval_mode": "graph"})
    events = dict(parse_sse_events(resp.text))
    assert events["conversation_meta"]["retrieval_mode"] == "graph"
    assert events["complete"]["fallback_note"] is not None
    assert len(events["sources"]["sources"]) >= 1


def test_graph_retrieval_diversity_dedup_and_attribution() -> None:
    facts = []
    # Heavily connected hub node (8 high-scoring hop-1 edges in doc1.txt)
    for i in range(8):
        facts.append(
            {
                "id": f"hub:{i}",
                "source": "org:hub",
                "target": f"tech:t{i}",
                "subject": "Hub",
                "predicate": "uses",
                "object": f"Tool{i}",
                "hop": 1,
                "retrieval_confidence": 0.95 - i * 0.01,
                "confidence": 0.9,
                "filename": "doc1.txt",
                "page": 1,
            }
        )
    # Duplicate edge with lower confidence -> should be deduplicated
    facts.append(
        {
            "id": "hub:0:dup",
            "source": "org:hub",
            "target": "tech:t0",
            "subject": "Hub",
            "predicate": "uses",
            "object": "Tool0",
            "hop": 1,
            "retrieval_confidence": 0.4,
            "confidence": 0.5,
            "filename": "doc1.txt",
            "page": 2,
        }
    )
    # Unattributed edge (no filename, no provenance) -> must be dropped
    facts.append(
        {
            "id": "ghost:1",
            "source": "org:hub",
            "target": "other:ghost",
            "subject": "Hub",
            "predicate": "uses",
            "object": "Ghost",
            "hop": 1,
            "retrieval_confidence": 0.99,
            "confidence": 0.99,
            "filename": "",
        }
    )
    # Crucial hop-2 and hop-3 edges from other entities/documents
    facts.append(
        {
            "id": "h2:1",
            "source": "project:payflow",
            "target": "tech:aws",
            "subject": "PayFlow",
            "predicate": "deployed_on",
            "object": "AWS",
            "hop": 2,
            "retrieval_confidence": 0.65,
            "confidence": 0.85,
            "filename": "doc2.txt",
            "page": 3,
        }
    )
    facts.append(
        {
            "id": "h3:1",
            "source": "tech:aws",
            "target": "concept:hipaa",
            "subject": "AWS",
            "predicate": "requires",
            "object": "HIPAA",
            "hop": 3,
            "retrieval_confidence": 0.5,
            "confidence": 0.6,
            "filename": "doc3.txt",
            "page": 5,
        }
    )

    selected = _select_diverse_facts(facts, max_facts=5, max_per_node=2)
    assert len(selected) == 5
    # Must cover all 3 hops and all 3 documents, not just Hub's top-5 hop-1 edges
    assert {f["hop"] for f in selected} == {1, 2, 3}
    assert {f["filename"] for f in selected} == {"doc1.txt", "doc2.txt", "doc3.txt"}
    # No unattributed or duplicate triples
    keys = [(f["subject"].lower(), f["predicate"].lower(), f["object"].lower()) for f in selected]
    assert len(keys) == len(set(keys))
    assert all(f["filename"] and f["page"] >= 1 and 0.0 <= f["confidence"] <= 1.0 for f in selected)
    assert not any(f["object"] == "Ghost" for f in selected)


def test_answer_prompt_includes_completeness_categorization_and_anti_speculation() -> None:
    prompt = build_answer_prompt(
        question="What stack powers PayFlow?",
        sources=[{"filename": "doc3.txt", "page": 1, "page_label": "p.1", "text": "PayFlow uses Python and AWS."}],
        graph_facts=[
            {
                "subject": "PayFlow",
                "predicate": "uses",
                "object": "Python",
                "filename": "doc3.txt",
                "page": 1,
                "confidence": 0.62,
            }
        ],
    )
    assert "ALL relevant" in prompt
    assert "categories" in prompt.lower()
    assert "not specified" in prompt.lower()
    assert "conf 0.62" in prompt
    assert "anti-speculation" in ANSWER_SYSTEM_PROMPT.lower()
    assert "likely related" in ANSWER_SYSTEM_PROMPT.lower()


def test_out_of_scope_entity_refuses_without_leaking_prior_turn(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, enable_graph=True)
    llm = LLMClient(settings)
    llm.generate_json = AsyncMock(return_value=None)
    llm.stream = AsyncMock()
    pipeline = GraphLensPipeline(settings=settings, llm_client=llm, embedder=DeterministicEmbedder())
    client = TestClient(create_app(app_settings=settings, llm_client=llm, pipeline=pipeline))

    client.post(
        "/upload",
        files={"file": ("d1.txt", b"Ravi Kumar worked at Infosys and won the Rising Star award.", "text/plain")},
    )
    # Seed a prior conversation turn about Ravi Kumar so we verify it does NOT leak!
    conv = pipeline.db.create_conversation(title="Ravi chat")
    pipeline.db.add_message(conv["id"], "user", "Who is Ravi Kumar?")
    pipeline.db.add_message(conv["id"], "assistant", "Ravi Kumar worked at Infosys.")

    resp = client.post(
        "/ask",
        json={
            "question": "Tell me about Apple headquarters.",
            "conversation_id": conv["id"],
            "retrieval_mode": "hybrid",
        },
    )
    assert resp.status_code == 200
    events = dict(parse_sse_events(resp.text))
    answer = events["complete"]["answer"]
    assert answer == "This is not mentioned in your uploaded documents."
    assert "ravi" not in answer.lower()
    assert "infosys" not in answer.lower()
    assert events["complete"]["source_count"] == 0
    llm.stream.assert_not_called()


def test_greetings_and_identity_answered_by_model(tmp_path: Path) -> None:
    from app.pipeline import is_conversational_message

    assert is_conversational_message("hi") is True
    assert is_conversational_message("Who are you?") is True
    assert is_conversational_message("about graphlens") is True
    assert is_conversational_message("Tell me about Apple") is False
    assert is_conversational_message("Who is Ravi?") is False

    settings = _make_settings(tmp_path, enable_graph=True)
    llm = LLMClient(settings)

    async def fake_stream(**kwargs):
        yield "Hi! I am GraphLens, your Knowledge-Graph RAG assistant."

    llm.stream = fake_stream
    pipeline = GraphLensPipeline(settings=settings, llm_client=llm, embedder=DeterministicEmbedder())
    client = TestClient(create_app(app_settings=settings, llm_client=llm, pipeline=pipeline))

    # Works even with zero documents uploaded!
    resp = client.post("/ask", json={"question": "Who are you?"})
    assert resp.status_code == 200
    events = dict(parse_sse_events(resp.text))
    assert events["conversation_meta"]["retrieval_mode"] == "chat"
    assert "GraphLens" in events["complete"]["answer"]
    assert events["complete"]["source_count"] == 0
