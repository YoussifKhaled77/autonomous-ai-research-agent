import json
import sqlite3
from pathlib import Path

import pytest

from langchain_core.embeddings import FakeEmbeddings
from langchain_chroma import Chroma

from src.memory import database
from src.memory import vector_store
from src.tools import analysis
from src.tools import discovery, reports


def test_project_sources_are_persistent_and_deduplicated(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "memory.sqlite3")
    project = database.create_project("RAG", "Compare retrieval approaches")
    source = {"title": "Paper", "url": "https://example.org/paper", "source_type": "web"}

    first_id = database.save_source(project["id"], source)
    second_id = database.save_source(
        project["id"], {**source, "title": "Updated paper title"}
    )
    saved = database.get_project(project["id"])

    assert first_id == second_id
    assert len(saved["sources"]) == 1
    assert json.loads(saved["sources"][0]["metadata_json"])["title"] == "Updated paper title"


def test_retrieved_excerpt_is_migrated_out_of_findings_as_unverified_evidence(
    tmp_path, monkeypatch
):
    database_path = tmp_path / "memory.sqlite3"
    monkeypatch.setattr(database, "DATABASE_PATH", database_path)
    connection = sqlite3.connect(database_path)
    connection.executescript(
        """
        CREATE TABLE projects (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, objective TEXT NOT NULL,
            status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE sources (
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL, title TEXT NOT NULL,
            url TEXT NOT NULL, source_type TEXT NOT NULL, metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL, UNIQUE(project_id, url)
        );
        CREATE TABLE findings (
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL, source_id TEXT,
            finding TEXT NOT NULL, page_number INTEGER, passage TEXT,
            created_at TEXT NOT NULL, UNIQUE(project_id, source_id, finding)
        );
        """
    )
    connection.execute(
        "INSERT INTO projects VALUES (?, ?, ?, ?, ?, ?)",
        ("legacy-project", "RAG", "Review retrieved evidence", "completed", "now", "now"),
    )
    connection.execute(
        "INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "legacy-source",
            "legacy-project",
            "Paper",
            "https://example.org/paper",
            "web",
            "{}",
            "now",
        ),
    )
    connection.execute(
        "INSERT INTO findings VALUES (?, ?, ?, ?, NULL, ?, ?)",
        (
            "legacy-finding",
            "legacy-project",
            "legacy-source",
            "Source-reported excerpt: A retrieved passage.",
            "A retrieved passage.",
            "now",
        ),
    )
    connection.commit()
    connection.close()

    saved = database.get_project("legacy-project")

    assert saved["findings"] == []
    assert len(saved["evidence"]) == 1
    assert saved["evidence"][0]["content"] == "A retrieved passage."
    assert saved["evidence"][0]["source_url"] == "https://example.org/paper"
    assert saved["evidence"][0]["verification_status"] == "unverified"
    assert saved["evidence"][0]["semantic_support_verified"] == 0


def test_verbatim_match_evidence_does_not_claim_semantic_support(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "memory.sqlite3")
    project = database.create_project("Citation", "Check a quoted passage")
    source_id = database.save_source(
        project["id"],
        {"title": "Paper", "url": "https://example.org/paper", "source_type": "web"},
    )

    database.save_evidence(
        project["id"],
        "The exact quoted passage.",
        source_id,
        evidence_type="citation_passage",
        verification_status="verbatim_match",
    )
    saved = database.get_project(project["id"])["evidence"][0]

    assert saved["verification_status"] == "verbatim_match"
    assert saved["source_url"] == "https://example.org/paper"
    assert saved["semantic_support_verified"] == 0


def test_candidate_findings_are_saved_as_unverified(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "memory.sqlite3")
    project = database.create_project("RAG", "Review a candidate finding")

    database.save_finding(project["id"], "Candidate statement", passage="Quoted text.")
    saved = database.get_project(project["id"])

    assert saved["findings"][0]["verification_status"] == "unverified"
    assert saved["evidence"] == []


def test_pdf_paths_must_remain_inside_managed_documents(tmp_path, monkeypatch):
    managed = tmp_path / "documents"
    managed.mkdir()
    monkeypatch.setattr(discovery, "DOCUMENTS_DIR", managed)
    outside = tmp_path / "private.pdf"
    outside.write_bytes(b"%PDF-1.4")

    with pytest.raises(ValueError, match="inside"):
        discovery.safe_pdf_path(str(outside))

    with pytest.raises(ValueError, match="globally routable"):
        discovery._validate_pdf_url("http://127.0.0.1/private.pdf")


def test_email_preparation_does_not_send_and_requires_managed_report(
    tmp_path, monkeypatch
):
    managed = tmp_path / "reports"
    managed.mkdir()
    monkeypatch.setattr(reports, "REPORTS_DIR", managed)
    report_path = managed / "report.pdf"
    report_path.write_bytes(b"%PDF-1.4")

    result = json.loads(
        reports.prepare_report_email.invoke(
            {"recipient": "reader@example.org", "report_path": str(report_path)}
        )
    )

    assert result["sent"] is False
    assert result["recipient"] == "reader@example.org"
    with pytest.raises(ValueError, match="valid email"):
        reports.prepare_report_email.invoke(
            {"recipient": "bad-address", "report_path": str(report_path)}
        )


def test_report_markdown_and_pdf_are_saved_with_project_history(tmp_path, monkeypatch):
    import pymupdf

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "memory.sqlite3")
    monkeypatch.setattr(reports, "REPORTS_DIR", tmp_path / "reports")
    project = database.create_project("Evidence report", "Summarize reliable evidence")

    paths = reports.write_report(
        project["id"],
        "Evidence report",
        "# Executive summary\n\nA source-backed finding. [Source](https://example.org/paper)",
    )
    saved = database.get_project(project["id"])
    with pymupdf.open(paths["pdf"]) as document:
        pdf_text = "\n".join(page.get_text() for page in document)

    assert Path(paths["markdown"]).is_file()
    assert "Executive summary" in pdf_text
    assert len(saved["reports"]) == 1
    assert saved["status"] == "completed"


def test_citation_check_distinguishes_literal_match_from_semantic_support():
    result = json.loads(
        analysis.verify_citation_evidence.invoke(
            {
                "claim": "This approach improves retrieval.",
                "source_url": "https://example.org/paper",
                "passage": "The method improved retrieval precision.",
                "retrieved_text": (
                    "The method improved retrieval precision. This happened in our test."
                ),
                "page_number": 4,
            }
        )
    )

    assert result["passage_found_verbatim"] is True
    assert result["semantic_support_verified"] is False


def test_vector_index_uses_stable_ids_and_preserves_page_source_metadata(monkeypatch):
    class FakeStore:
        def __init__(self):
            self.calls = []

        def add_texts(self, **kwargs):
            self.calls.append(kwargs)

    store = FakeStore()
    monkeypatch.setattr(vector_store, "get_vector_store", lambda: store)
    pages = [{"page": 3, "text": "Research evidence " * 120}]

    first_count = vector_store.index_pages(
        "project-1", "source-1", "Paper title", "https://example.org/paper", pages
    )
    second_count = vector_store.index_pages(
        "project-1", "source-1", "Paper title", "https://example.org/paper", pages
    )

    assert first_count > 1
    assert second_count == first_count
    assert store.calls[0]["ids"] == store.calls[1]["ids"]
    assert store.calls[0]["metadatas"][0] == {
        "project_id": "project-1",
        "source_id": "source-1",
        "title": "Paper title",
        "url": "https://example.org/paper",
        "page": 3,
        "chunk": 0,
    }


def test_chroma_collection_persists_local_documents_across_reopen(tmp_path):
    collection_name = "test_research_docs"
    location = str(tmp_path / "chroma")
    first = Chroma(
        collection_name=collection_name,
        embedding_function=FakeEmbeddings(size=8),
        persist_directory=location,
    )
    first.add_texts(
        ["A source-backed research passage."],
        metadatas=[{"source_id": "paper-1", "page": 7}],
        ids=["paper-1:7:0"],
    )
    del first

    reopened = Chroma(
        collection_name=collection_name,
        embedding_function=FakeEmbeddings(size=8),
        persist_directory=location,
    )
    saved = reopened.get_by_ids(["paper-1:7:0"])

    assert len(saved) == 1
    assert saved[0].page_content == "A source-backed research passage."
    assert saved[0].metadata == {"source_id": "paper-1", "page": 7}
