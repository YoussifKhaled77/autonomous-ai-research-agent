"""Evidence checks and source-quality helpers for traceable research."""

import json

from langchain_core.tools import tool


@tool
def verify_citation_evidence(
    claim: str,
    source_url: str,
    passage: str,
    retrieved_text: str,
    page_number: int | None = None,
) -> str:
    """Check whether a supplied citation passage occurs in retrieved source text.

    Compare a claim and quoted `passage` with already retrieved `retrieved_text`;
    also provide its original `source_url` and optional `page_number`. Returns
    an exact-match flag and source details. A literal match is not semantic proof,
    and this tool does not fetch URLs. Empty required fields raise.
    """
    if not claim.strip() or not source_url.strip() or not passage.strip():
        raise ValueError("Claim, source URL, and passage are required.")
    normalized_text = " ".join(retrieved_text.split())
    normalized_passage = " ".join(passage.split())
    match = normalized_passage.casefold() in normalized_text.casefold()
    return json.dumps(
        {
            "claim": claim.strip(),
            "source_url": source_url.strip(),
            "passage": passage.strip(),
            "page_number": page_number,
            "passage_found_verbatim": match,
            "semantic_support_verified": False,
            "message": (
                "The passage was found in retrieved text; assess whether it supports the claim."
                if match
                else "The passage was not found verbatim; do not present this as a verified citation."
            ),
        },
        ensure_ascii=False,
    )


@tool
def evaluate_source_quality(
    title: str, url: str, source_type: str, publication_date: str = ""
) -> str:
    """Classify source provenance without overstating publication quality.

    Classify provenance using title, URL, discovered `source_type`, and optional
    date. Returns a cautious category and verification notes. arXiv is a preprint
    server, not proof of peer review; DOI alone also proves no review status.
    This heuristic is not a quality ranking; missing title/URL raises.
    """
    if not title.strip() or not url.strip():
        raise ValueError("Source title and URL are required.")
    kind = source_type.strip().lower()
    host = url.lower().split("/")[2] if "://" in url else ""
    if "arxiv" in kind or host.endswith("arxiv.org"):
        classification = "preprint"
        notes = "arXiv availability does not establish peer review."
    elif host.endswith(".gov"):
        classification = "government source"
        notes = "Check the issuing agency, publication date, and cited evidence."
    elif host.endswith(".edu") or host.endswith(".ac.uk"):
        classification = "academic or institutional source"
        notes = "Institutional hosting alone does not establish peer review."
    elif "documentation" in kind or "official" in kind:
        classification = "official technical documentation"
        notes = "Check the publisher and version/date for currency."
    else:
        classification = "unverified web source"
        notes = "Verify authorship, publisher, references, and publication context."
    return json.dumps(
        {
            "title": title.strip(),
            "url": url.strip(),
            "publication_date": publication_date or None,
            "classification": classification,
            "reliability_assessment": "not automatically verified",
            "notes": notes,
        },
        ensure_ascii=False,
    )


@tool
def compare_evidence_sources(sources_json: str) -> str:
    """Organize evidence from multiple sources for a cautious comparison.

    Organize at least two JSON source objects with URL and optional title,
    objective, methodology, evidence, and limitations in `sources_json`.
    Returns a source-preserving comparison scaffold, not a winner or contradiction
    claim; compare methods and evidence before drawing conclusions. Invalid JSON
    or fewer than two sources raises.
    """
    try:
        sources = json.loads(sources_json)
    except json.JSONDecodeError as exc:
        raise ValueError("sources_json must be valid JSON.") from exc
    if not isinstance(sources, list) or len(sources) < 2:
        raise ValueError("At least two source objects are required.")
    comparison = []
    for source in sources:
        if not isinstance(source, dict) or not source.get("url"):
            raise ValueError("Each source must be an object with a URL.")
        comparison.append(
            {
                "title": source.get("title", "Untitled"),
                "url": source["url"],
                "objective": source.get("objective"),
                "methodology": source.get("methodology"),
                "evidence": source.get("evidence") or source.get("abstract"),
                "limitations": source.get("limitations"),
            }
        )
    return json.dumps(
        {
            "sources": comparison,
            "interpretation_note": (
                "This is a source-organized evidence set, not a finding of "
                "agreement, contradiction, or comparative superiority."
            ),
        },
        ensure_ascii=False,
    )
