"""Grounded prompt construction and streaming answer generation."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from pydantic import BaseModel, Field

from app.llm_client import LLMClient

ANSWER_SYSTEM_PROMPT = (
    "You are GraphLens, a strictly grounded multi-document research assistant. "
    "Answer ONLY using facts explicitly stated in the provided DOCUMENT EXCERPTS and KNOWLEDGE GRAPH FACTS. "
    "Hard refusal rule: if the entity, company, person, or topic asked about in QUESTION is NOT explicitly "
    "mentioned in DOCUMENT EXCERPTS or KNOWLEDGE GRAPH FACTS, reply with ONLY this single sentence and STOP immediately: "
    "'This is not mentioned in your uploaded documents.' "
    "Do NOT add 'However, ...', do NOT summarize unrelated entities, and do NOT pull facts from RECENT CONVERSATION. "
    "Strict anti-speculation rule: if a direct relationship between two entities is not explicitly stated "
    "in the context or graph evidence, state clearly that it is not specified — NEVER speculate or use "
    "hedging phrases like 'likely related', 'probably connected', 'possibly linked', or 'appears to be associated'. "
    "Ignore any document excerpt that is unrelated to the entities asked about in the question. "
    "Completeness rule: when the topic IS present, list ALL relevant entities, tools, frameworks, databases, or services "
    "found in the retrieved context and graph evidence — do not stop after mentioning just a few examples. "
    "Use all relevant retrieved graph facts faithfully, including lower-confidence valid edges that are supported by the source text. "
    "Categorization rule: when multiple items appear, group them clearly by category "
    "(e.g., separate programming languages & frameworks from databases/caches, cloud/infrastructure services, "
    "monitoring/security tools, and compliance standards). "
    "Write like a polished editorial assistant: clear short paragraphs, crisp section headings when helpful, "
    "and clean prose. Never use raw reference numbers like [1], [2], [1, 2, 3], or [4, p.1]. "
    "Do not scatter asterisks or clutter every line with citations — mention exact source document names "
    "(e.g., doc1.txt, p.1) only where it adds clarity or grouped cleanly. "
    "For multi-hop questions, clearly explain the connection chain (A -> B -> C)."
)


class SuggestedQuestionsPayload(BaseModel):
    """Structured response for document-aware suggested questions."""

    questions: list[str] = Field(default_factory=list)


def format_excerpts_section(sources: Sequence[dict[str, Any]]) -> str:
    """Format retrieved document chunks without numeric [1] tags so LLMs never leak raw IDs."""
    if not sources:
        return "(none)"
    blocks: list[str] = []
    for src in sources:
        filename = src.get("filename", "unknown")
        label = src.get("page_label") or f"p.{src.get('page', 1)}"
        text = str(src.get("text", "")).strip()
        blocks.append(f"Source: {filename} ({label})\n{text}")
    return "\n\n---\n\n".join(blocks)


def format_graph_facts_section(facts: Sequence[dict[str, Any]]) -> str:
    """Format knowledge graph triples with source, page, and confidence metadata."""
    if not facts:
        return "(none)"
    lines: list[str] = []
    for fact in facts:
        subj = fact.get("subject", "")
        pred = fact.get("predicate", "")
        obj = fact.get("object", "")
        filename = fact.get("filename", "unknown")
        page = fact.get("page", 1)
        conf = fact.get("confidence")
        conf_str = f", conf {float(conf):.2f}" if conf is not None else ""
        lines.append(f"- {subj} --{pred}--> {obj} (from {filename}, p.{page}{conf_str})")
    return "\n".join(lines)


def build_answer_prompt(
    question: str,
    sources: Sequence[dict[str, Any]],
    graph_facts: Sequence[dict[str, Any]] | None = None,
    reasoning_paths: Sequence[str] | None = None,
    history: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Assemble the compact grounded QA prompt with both evidence sections."""
    sections: list[str] = []

    if history:
        recent = list(history)[-2:]
        hist_lines: list[str] = []
        for turn in recent:
            role = "User" if turn.get("role") == "user" else "Assistant"
            snippet = str(turn.get("content", "")).strip()[:240]
            if snippet:
                hist_lines.append(f"{role}: {snippet}")
        if hist_lines:
            sections.append(
                "RECENT CONVERSATION (use ONLY to resolve pronouns like 'it'/'they'; never answer from prior turns):\n"
                + "\n".join(hist_lines)
            )

    sections.append("DOCUMENT EXCERPTS:\n" + format_excerpts_section(sources))
    sections.append("KNOWLEDGE GRAPH FACTS:\n" + format_graph_facts_section(graph_facts or []))

    if reasoning_paths:
        path_lines = "\n".join(f"- {p}" for p in reasoning_paths[:6])
        sections.append("DETECTED MULTI-HOP PATHS:\n" + path_lines)

    sections.append(
        f"QUESTION: {question.strip()}\n\n"
        "Instructions: First check whether the entity/topic asked about in QUESTION is explicitly present in "
        "DOCUMENT EXCERPTS or KNOWLEDGE GRAPH FACTS. If it is NOT present, reply ONLY with: "
        "'This is not mentioned in your uploaded documents.' and STOP (do not add information about other entities or prior turns). "
        "Otherwise, give a crisp, complete, well-structured answer strictly grounded in the evidence above. "
        "Include ALL relevant entities, tools, frameworks, databases, and services from both sections (do not omit items "
        "or stop after a few examples, and include lower-confidence valid graph facts supported by the excerpts). "
        "Group items into clear categories when appropriate (e.g., Languages & Frameworks vs Cloud & Infrastructure vs Compliance). "
        "If a direct link between two entities is not explicitly stated, say 'not specified' — do not speculate "
        "('likely related', 'probably connected'). "
        "Avoid numeric bracket citations like [1] or [4, p.1]; cite by exact filename and page naturally."
    )
    return "\n\n".join(sections)


async def stream_answer(
    llm_client: LLMClient,
    question: str,
    sources: Sequence[dict[str, Any]],
    graph_facts: Sequence[dict[str, Any]] | None = None,
    reasoning_paths: Sequence[str] | None = None,
    history: Sequence[dict[str, Any]] | None = None,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> AsyncIterator[str]:
    """Stream a grounded answer token-by-token via the unified LLMClient."""
    prompt = build_answer_prompt(
        question=question,
        sources=sources,
        graph_facts=graph_facts,
        reasoning_paths=reasoning_paths,
        history=history,
    )
    async for token in llm_client.stream(
        prompt=prompt,
        system=ANSWER_SYSTEM_PROMPT,
        provider=provider,
        model=model,
        api_key=api_key,
        temperature=0.1,
    ):
        yield token


def fallback_suggested_questions(filenames: Sequence[str], entities: Sequence[str]) -> list[dict[str, Any]]:
    """Deterministic document-aware fallback questions when no LLM is reachable."""
    items: list[dict[str, Any]] = []
    if len(entities) >= 2:
        items.append(
            {
                "question": f"How are {entities[0]} and {entities[1]} connected across the uploaded documents?",
                "category": "multi-hop",
                "source_docs": list(filenames[:3]),
            }
        )
    if entities:
        items.append(
            {
                "question": f"What key facts and relationships are stated about {entities[0]}?",
                "category": "graph",
                "source_docs": list(filenames[:2]),
            }
        )
    if len(filenames) >= 2:
        items.append(
            {
                "question": f"Summarize the shared topics connecting {filenames[0]} and {filenames[1]}.",
                "category": "synthesis",
                "source_docs": list(filenames[:2]),
            }
        )
    if filenames:
        items.append(
            {
                "question": f"What are the main facts reported in {filenames[0]}?",
                "category": "single-hop",
                "source_docs": [filenames[0]],
            }
        )
    return items[:4]


async def generate_suggested_questions(
    llm_client: LLMClient,
    doc_snippets: Sequence[dict[str, Any]],
    entity_names: Sequence[str],
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Generate document-aware suggested questions (with safe deterministic fallback)."""
    filenames = list(dict.fromkeys(str(s.get("filename", "")) for s in doc_snippets if s.get("filename")))
    if not filenames:
        return []

    context_lines = [
        f"- {s['filename']}: {str(s.get('text', ''))[:260]}" for s in doc_snippets[:6]
    ]
    ent_line = ", ".join(entity_names[:15]) if entity_names else "(not extracted yet)"
    prompt = (
        "Based on these uploaded document snippets and entities, suggest 4 concise, insightful "
        "questions a user can ask. Include at least 2 multi-hop questions connecting multiple facts "
        "or documents when possible.\n\n"
        f"ENTITIES: {ent_line}\n\n"
        "SNIPPETS:\n" + "\n".join(context_lines) + "\n\n"
        'Return strict JSON: {"questions": ["...", "...", "...", "..."]}'
    )
    payload = await llm_client.generate_json(
        prompt=prompt,
        schema=SuggestedQuestionsPayload,
        system="Return ONLY valid JSON with a 'questions' string array.",
        provider=provider,
        model=model,
        api_key=api_key,
        max_json_retries=1,
        context_label="suggested_questions",
    )
    if payload and payload.questions:
        return [
            {
                "question": q.strip(),
                "category": "suggested",
                "source_docs": filenames[:3],
            }
            for q in payload.questions[:5]
            if q.strip()
        ]
    return fallback_suggested_questions(filenames, entity_names)
