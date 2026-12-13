import json

import requests


SYSTEM_PROMPT = """
Answer the question using only the supplied document excerpts.

If the excerpts do not support an answer, say you cannot determine it from
these documents and return an empty citation_ids list.

For every factual answer, return the IDs of the excerpts that support it.
Do not cite an excerpt just because it is related to the topic.
Do not add facts from your general knowledge.
"""


def answer_question(
    question: str,
    hits: list[dict],
    base_url: str,
    model: str,
    max_context_chars: int = 12000,
) -> str:
    if not hits:
        raise ValueError("No retrieved passages to answer from")

    excerpts = []
    evidence_by_id = {}
    used_chars = 0

    for hit in hits:
        metadata = hit["metadata"]
        evidence_id = f"S{len(evidence_by_id) + 1}"

        excerpt = (
            f"[{evidence_id}] "
            f"{metadata['source']}, page {metadata['page']}\n"
            f"{hit['text']}"
        )

        if used_chars + len(excerpt) > max_context_chars:
            continue

        excerpts.append(excerpt)
        evidence_by_id[evidence_id] = metadata
        used_chars += len(excerpt)

    if not excerpts:
        raise ValueError("Retrieved passages exceed MAX_CONTEXT_CHARS")

    allowed_ids = list(evidence_by_id)

    response_schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "citation_ids": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": allowed_ids,
                },
            },
        },
        "required": ["answer", "citation_ids"],
        "additionalProperties": False,
    }

    user_prompt = (
        "Return JSON with exactly these fields: answer and citation_ids.\n"
        "citation_ids may contain only excerpt IDs shown below.\n\n"
        f"DOCUMENT EXCERPTS:\n\n{'\n\n---\n\n'.join(excerpts)}"
        f"\n\nQUESTION:\n{question}"
    )

    try:
        response = requests.post(
            f"{base_url}/api/chat",
            json={
                "model": model,
                "stream": False,
                "format": response_schema,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "options": {"temperature": 0},
            },
            timeout=(10, 300),
        )
        response.raise_for_status()
        raw_content = response.json()["message"]["content"]
        result = json.loads(raw_content)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Ollama request failed at {base_url}. "
            f"Check Ollama and model '{model}'."
        ) from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(
            "Ollama returned an invalid structured answer. "
            "Check that your Ollama version supports JSON Schema output."
        ) from exc

    answer = result.get("answer", "").strip()
    returned_ids = result.get("citation_ids", [])

    # Keep only IDs that were actually included in the supplied excerpts.
    valid_ids = list(
        dict.fromkeys(
            evidence_id
            for evidence_id in returned_ids
            if evidence_id in evidence_by_id
        )
    )

    if not answer or not valid_ids:
        return (
            "I cannot provide a verified answer from the retrieved passages."
        )

    citations = []
    for evidence_id in valid_ids:
        metadata = evidence_by_id[evidence_id]
        citation = f"[{metadata['source']}, p. {metadata['page']}]"
        if citation not in citations:
            citations.append(citation)

    return f"{answer}\n\nCitations: {' '.join(citations)}"