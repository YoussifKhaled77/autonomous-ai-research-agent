"""Tools for retrieving and saving persistent research project records."""

import json

from langchain_core.tools import tool

from src.memory import database


@tool
def get_research_history(limit: int = 20) -> str:
    """List recent saved projects with their objective and current status.

    Use when the user asks what research was previously done or wants to resume
    work. `limit` must be 1-50. Returns a JSON array with project identifiers,
    titles, objectives, status, and timestamps. Results are limited to local
    SQLite application memory; missing/invalid database state raises an error.
    """
    if not 1 <= limit <= 50:
        raise ValueError("limit must be between 1 and 50.")
    return json.dumps(database.list_projects(limit), ensure_ascii=False)


@tool
def search_previous_sources(query: str, limit: int = 10) -> str:
    """Find previously saved sources whose titles or metadata match a topic.

    Use to reuse local research references before repeating a broad search.
    `query` is a non-empty phrase and `limit` is 1-30. Returns saved source
    metadata and project identifiers. This is a simple local text match, not
    semantic retrieval; use ChromaDB retrieval for indexed document passages.
    """
    if not query.strip():
        raise ValueError("query cannot be empty.")
    if not 1 <= limit <= 30:
        raise ValueError("limit must be between 1 and 30.")
    pattern = f"%{query.strip()}%"
    with database.connect() as connection:
        rows = connection.execute(
            """SELECT id, project_id, title, url, source_type, metadata_json
               FROM sources
               WHERE title LIKE ? OR metadata_json LIKE ?
               ORDER BY created_at DESC LIMIT ?""",
            (pattern, pattern, limit),
        ).fetchall()
    return json.dumps([dict(row) for row in rows], ensure_ascii=False)


@tool
def save_research_progress(
    project_id: str, sources_json: str, findings_json: str, status: str
) -> str:
    """Persist collected sources, unverified candidate findings, and project status.

    Use to save substantive progress to an existing project. `sources_json` is a
    JSON list of source records with original URLs; `findings_json` is a JSON
    list whose entries include a finding and optional source URL, page number,
    and passage. Findings are labeled unverified unless separately reviewed;
    retrieved excerpts are stored as evidence records, not findings. `status`
    is `in_progress`, `completed`, or `needs_review`. Returns counts saved.
    Sources are deduplicated by project and URL. Findings must retain provenance;
    malformed records and unknown projects raise errors.
    """
    if status not in {"in_progress", "completed", "needs_review"}:
        raise ValueError("status must be in_progress, completed, or needs_review.")
    try:
        sources = json.loads(sources_json)
        findings = json.loads(findings_json)
    except json.JSONDecodeError as exc:
        raise ValueError("Source and finding arguments must be valid JSON.") from exc
    if not isinstance(sources, list) or not isinstance(findings, list):
        raise ValueError("Sources and findings must each be JSON lists.")

    with database.connect() as connection:
        project = connection.execute(
            "SELECT id FROM projects WHERE id = ?", (project_id,)
        ).fetchone()
        if project is None:
            raise ValueError(f"Unknown research project: {project_id}")
    source_ids: dict[str, str] = {}
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("Each source must be a JSON object.")
        source_id = database.save_source(project_id, source)
        source_ids[str(source.get("url", ""))] = source_id
    saved_findings = 0
    for item in findings:
        if not isinstance(item, dict) or not item.get("finding"):
            raise ValueError("Each finding must include a finding string.")
        database.save_finding(
            project_id,
            str(item["finding"]),
            source_ids.get(str(item.get("source_url", ""))),
            item.get("page_number"),
            item.get("passage"),
        )
        saved_findings += 1
    database.update_project_status(project_id, status)
    return json.dumps(
        {"sources_saved": len(source_ids), "findings_saved": saved_findings, "status": status}
    )
