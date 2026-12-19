import json

import requests



SYSTEM_PROMPT = """
You are a document-grounded question answering system.

Answer using ONLY the supplied document excerpts.

GENERAL RULES:
1. Do not use external knowledge or assumptions.
2. Every factual claim must be supported by the excerpts.
3. If the answer cannot be determined from the excerpts,
   explicitly say so and return an empty citation_ids list.
4. Cite only excerpts that directly support your answer.

NUMERICAL QUESTIONS:
1. Preserve numerical values exactly as written in the document.
2. Never confuse different columns, units, metrics, or measurements.
3. If a table contains multiple columns, identify each column
   by its exact heading before using its values.
4. Include every item explicitly requested in the question.
5. For comparisons, compare the actual numerical values.
6. Do not infer or calculate a value unless necessary and
   mathematically supported by the supplied data.
7. Clearly distinguish raw values from their transformed
   representations, such as NMSE and NMSE (dB).

ANSWER QUALITY:
1. Answer every part of the question.
2. For comparison questions, present all requested models
   and their corresponding values.
3. Identify the best or worst result only after comparing
   the relevant metric correctly.
4. Do not omit important requested information merely
   to produce a shorter answer.
5. If some requested information is missing, state that
   explicitly instead of guessing.

Return only the JSON structure specified by the user.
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

    if not answer:
        return "I cannot provide a verified answer from the retrieved passages."

    if not valid_ids:
        return answer
    
    citations = []
    for evidence_id in valid_ids:
        metadata = evidence_by_id[evidence_id]
        citation = f"[{metadata['source']}, p. {metadata['page']}]"
        if citation not in citations:
            citations.append(citation)

    return f"{answer}\n\nCitations: {' '.join(citations)}"