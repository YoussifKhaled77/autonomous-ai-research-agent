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

    Use before citing a specific claim to check the source URL and evidence
    passage. Inputs are the proposed claim, original source URL, quoted passage,
    source text already retrieved, and optional source page. Returns a structured
    result distinguishing an exact passage match from a missing passage. An exact
    text match does not prove that the passage semantically supports the claim;
    human/model contextual review is still required. This tool cannot fetch URLs
    or validate inaccessible source content.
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

    Use to label source type and identify what should be checked before relying on
    it. Inputs are title, URL, discovered source type, and optional date. Returns
    a cautious classification and verification notes. arXiv is identified as a
    preprint server, not peer review; a DOI alone is not treated as proof of
    peer-review status. This is a provenance heuristic, not a quality ranking.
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

    Use after collecting multiple sources that address related approaches.
    `sources_json` must be a JSON list of source objects with title, URL, and
    evidence or abstract fields. Returns their objective and evidence side by
    side, preserving source identity. The tool does not infer a contradiction or
    declare a winner; those conclusions require contextual analysis of comparable
    claims, methods, and datasets. Invalid JSON or non-list input raises an error.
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
