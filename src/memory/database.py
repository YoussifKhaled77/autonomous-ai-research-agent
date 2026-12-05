"""SQLite persistence for projects, sources, findings, evidence, and reports."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import ROOT_DIR

DATABASE_PATH = ROOT_DIR / "research_memory.sqlite3"
LEGACY_EXCERPT_PREFIX = "Source-reported excerpt: "
EVIDENCE_TYPES = {"retrieved_excerpt", "citation_passage", "pdf_page_text"}
EVIDENCE_STATUSES = {"unverified", "verbatim_match", "not_found"}


@contextmanager
def connect(database_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open the research database and ensure the schema exists."""
    database_path = database_path or DATABASE_PATH
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                objective TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sources (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                source_type TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(project_id, url)
            );
            CREATE TABLE IF NOT EXISTS findings (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                source_id TEXT REFERENCES sources(id) ON DELETE SET NULL,
                finding TEXT NOT NULL,
                page_number INTEGER,
                passage TEXT,
                verification_status TEXT NOT NULL DEFAULT 'unverified',
                created_at TEXT NOT NULL,
                UNIQUE(project_id, source_id, finding)
            );
            CREATE TABLE IF NOT EXISTS evidence (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                source_id TEXT REFERENCES sources(id) ON DELETE SET NULL,
                source_url TEXT,
                evidence_type TEXT NOT NULL,
                content TEXT NOT NULL,
                page_number INTEGER,
                verification_status TEXT NOT NULL DEFAULT 'unverified',
                semantic_support_verified INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                CHECK (evidence_type IN (
                    'retrieved_excerpt', 'citation_passage', 'pdf_page_text'
                )),
                CHECK (verification_status IN (
                    'unverified', 'verbatim_match', 'not_found'
                )),
                CHECK (semantic_support_verified IN (0, 1))
            );
            CREATE TABLE IF NOT EXISTS reports (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                path TEXT NOT NULL,
                version INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(project_id, version)
            );
            """
        )
        finding_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(findings)").fetchall()
        }
        if "verification_status" not in finding_columns:
            connection.execute(
                "ALTER TABLE findings ADD COLUMN verification_status "
                "TEXT NOT NULL DEFAULT 'unverified'"
            )
        evidence_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(evidence)").fetchall()
        }
        if "source_url" not in evidence_columns:
            connection.execute("ALTER TABLE evidence ADD COLUMN source_url TEXT")
        connection.execute(
            """UPDATE evidence SET source_url = (
                   SELECT sources.url FROM sources
                   WHERE sources.id = evidence.source_id
               )
               WHERE source_url IS NULL AND source_id IS NOT NULL"""
        )
        _migrate_legacy_excerpts(connection)
        with connection:
            yield connection
    finally:
        connection.close()


def create_project(title: str, objective: str) -> dict[str, str]:
    """Create and persist a new research project."""
    if not title.strip() or not objective.strip():
        raise ValueError("Project title and objective cannot be empty.")
    now = _now()
    project = {
        "id": str(uuid.uuid4()),
        "title": title.strip(),
        "objective": objective.strip(),
        "status": "in_progress",
        "created_at": now,
        "updated_at": now,
    }
    with connect() as connection:
        connection.execute(
            """INSERT INTO projects
               (id, title, objective, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            tuple(project.values()),
        )
    return project


def list_projects(limit: int = 50) -> list[dict[str, Any]]:
    """Return recent projects and their status."""
    if not 1 <= limit <= 200:
        raise ValueError("limit must be between 1 and 200.")
    with connect() as connection:
        rows = connection.execute(
            "SELECT * FROM projects ORDER BY updated_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def get_project(project_id: str) -> dict[str, Any] | None:
    """Return one project and its saved research records."""
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM projects WHERE id = ?", (project_id,)
        ).fetchone()
        if row is None:
            return None
        project = dict(row)
        project["sources"] = [
            dict(item)
            for item in connection.execute(
                "SELECT * FROM sources WHERE project_id = ? ORDER BY created_at",
                (project_id,),
            ).fetchall()
        ]
        project["findings"] = [
            dict(item)
            for item in connection.execute(
                "SELECT * FROM findings WHERE project_id = ? ORDER BY created_at",
                (project_id,),
            ).fetchall()
        ]
        project["evidence"] = [
            dict(item)
            for item in connection.execute(
                """SELECT evidence.id, evidence.project_id, evidence.source_id,
                          COALESCE(evidence.source_url, sources.url) AS source_url,
                          evidence.evidence_type, evidence.content,
                          evidence.page_number, evidence.verification_status,
                          evidence.semantic_support_verified, evidence.created_at,
                          sources.title AS source_title
                   FROM evidence
                   LEFT JOIN sources ON sources.id = evidence.source_id
                   WHERE evidence.project_id = ?
                   ORDER BY evidence.created_at""",
                (project_id,),
            ).fetchall()
        ]
        project["reports"] = [
            dict(item)
            for item in connection.execute(
                "SELECT * FROM reports WHERE project_id = ? ORDER BY version",
                (project_id,),
            ).fetchall()
        ]
    return project


def save_source(project_id: str, source: dict[str, Any]) -> str:
    """Save a source once per project, preserving its original metadata."""
    url = str(source.get("url", "")).strip()
    if not url:
        raise ValueError("A source must include its original URL.")
    source_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{project_id}:{url}"))
    title = str(source.get("title") or url)
    source_type = str(source.get("source_type") or "unknown")
    with connect() as connection:
        connection.execute(
            """INSERT INTO sources
               (id, project_id, title, url, source_type, metadata_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(project_id, url) DO UPDATE SET
                   title = excluded.title,
                   source_type = excluded.source_type,
                   metadata_json = excluded.metadata_json""",
            (
                source_id,
                project_id,
                title,
                url,
                source_type,
                json.dumps(source, ensure_ascii=False),
                _now(),
            ),
        )
        row = connection.execute(
            "SELECT id FROM sources WHERE project_id = ? AND url = ?",
            (project_id, url),
        ).fetchone()
        connection.execute(
            "UPDATE projects SET updated_at = ? WHERE id = ?",
            (_now(), project_id),
        )
    return str(row["id"])


def save_finding(
    project_id: str,
    finding: str,
    source_id: str | None = None,
    page_number: int | None = None,
    passage: str | None = None,
) -> str:
    """Persist a candidate finding as unverified with source provenance."""
    if not finding.strip():
        raise ValueError("Finding cannot be empty.")
    finding_id = str(uuid.uuid4())
    with connect() as connection:
        connection.execute(
            """INSERT OR IGNORE INTO findings
               (id, project_id, source_id, finding, page_number, passage,
                verification_status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, 'unverified', ?)""",
            (
                finding_id,
                project_id,
                source_id,
                finding.strip(),
                page_number,
                passage,
                _now(),
            ),
        )
        connection.execute(
            "UPDATE projects SET updated_at = ? WHERE id = ?",
            (_now(), project_id),
        )
    return finding_id


def get_source_id(project_id: str, source_url: str) -> str | None:
    """Find a saved source identifier by project and original URL."""
    with connect() as connection:
        row = connection.execute(
            "SELECT id FROM sources WHERE project_id = ? AND url = ?",
            (project_id, source_url.strip()),
        ).fetchone()
    return str(row["id"]) if row else None


def save_evidence(
    project_id: str,
    content: str,
    source_id: str | None,
    evidence_type: str,
    verification_status: str = "unverified",
    page_number: int | None = None,
    source_url: str | None = None,
) -> str:
    """Persist retrieved evidence separately from research findings."""
    if not content.strip():
        raise ValueError("Evidence content cannot be empty.")
    if evidence_type not in EVIDENCE_TYPES:
        raise ValueError(f"evidence_type must be one of {sorted(EVIDENCE_TYPES)}.")
    if verification_status not in EVIDENCE_STATUSES:
        raise ValueError(
            f"verification_status must be one of {sorted(EVIDENCE_STATUSES)}."
        )
    normalized_content = content.strip()
    with connect() as connection:
        if source_url is None and source_id:
            source = connection.execute(
                "SELECT url FROM sources WHERE id = ?", (source_id,)
            ).fetchone()
            source_url = str(source["url"]) if source else None
        if source_url is not None:
            source_url = source_url.strip()
        identity = (
            f"{project_id}:{source_id}:{source_url}:{evidence_type}:{page_number}:"
            f"{verification_status}:{normalized_content}"
        )
        evidence_id = str(uuid.uuid5(uuid.NAMESPACE_URL, identity))
        connection.execute(
            """INSERT OR IGNORE INTO evidence
               (id, project_id, source_id, source_url, evidence_type, content, page_number,
                verification_status, semantic_support_verified, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
            (
                evidence_id,
                project_id,
                source_id,
                source_url,
                evidence_type,
                normalized_content,
                page_number,
                verification_status,
                _now(),
            ),
        )
        connection.execute(
            "UPDATE projects SET updated_at = ? WHERE id = ?",
            (_now(), project_id),
        )
    return evidence_id


def save_report(project_id: str, path: str) -> int:
    """Record a report path and monotonically increasing project version."""
    with connect() as connection:
        row = connection.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 AS next_version "
            "FROM reports WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        version = int(row["next_version"])
        connection.execute(
            """INSERT INTO reports
               (id, project_id, path, version, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (str(uuid.uuid4()), project_id, path, version, _now()),
        )
        connection.execute(
            "UPDATE projects SET status = 'completed', updated_at = ? WHERE id = ?",
            (_now(), project_id),
        )
    return version


def update_project_status(project_id: str, status: str) -> None:
    """Update an existing project's status and modification timestamp."""
    allowed = {"in_progress", "completed", "needs_review"}
    if status not in allowed:
        raise ValueError(f"status must be one of: {', '.join(sorted(allowed))}.")
    with connect() as connection:
        cursor = connection.execute(
            "UPDATE projects SET status = ?, updated_at = ? WHERE id = ?",
            (status, _now(), project_id),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Unknown research project: {project_id}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _migrate_legacy_excerpts(connection: sqlite3.Connection) -> None:
    """Move retrieved snippets out of findings while preserving unverified status."""
    rows = connection.execute(
        """SELECT findings.*, sources.url AS source_url
           FROM findings LEFT JOIN sources ON sources.id = findings.source_id
           WHERE findings.finding LIKE ?""",
        (f"{LEGACY_EXCERPT_PREFIX}%",),
    ).fetchall()
    for row in rows:
        content = row["finding"][len(LEGACY_EXCERPT_PREFIX) :].strip()
        evidence_id = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"legacy:{row['id']}:{content}")
        )
        connection.execute(
            """INSERT OR IGNORE INTO evidence
               (id, project_id, source_id, source_url, evidence_type, content, page_number,
                verification_status, semantic_support_verified, created_at)
               VALUES (?, ?, ?, ?, 'retrieved_excerpt', ?, ?, 'unverified', 0, ?)""",
            (
                evidence_id,
                row["project_id"],
                row["source_id"],
                row["source_url"],
                content,
                row["page_number"],
                row["created_at"],
            ),
        )
        connection.execute("DELETE FROM findings WHERE id = ?", (row["id"],))
