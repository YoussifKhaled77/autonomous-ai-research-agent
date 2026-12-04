"""Tools for persistent semantic retrieval of locally indexed research PDFs."""

import json

import pymupdf
from langchain_core.tools import tool

from src.memory import database
from src.memory.vector_store import index_pages, search_documents
from src.tools.discovery import safe_pdf_path


@tool
def index_pdf_document(project_id: str, source_url: str, pdf_path: str) -> str:
    """Index a managed PDF locally for semantic retrieval across research runs.

    Use after a public research PDF has been downloaded and read. Inputs identify
    the existing project, the original source URL, and a PDF path under the
    managed documents directory. The document is chunked and embedded locally
    with sentence-transformers/all-MiniLM-L6-v2, and source/page metadata is
    retained in persistent ChromaDB. Re-indexing uses stable chunk IDs. First
    use may download the embedding model; image-only/scanned text is not
    recognized. Invalid paths, database failures, or embedding errors are raised.
    """
    path = safe_pdf_path(pdf_path)
    with pymupdf.open(path) as document:
        pages = [
            {"page": index + 1, "text": document[index].get_text("text")}
            for index in range(len(document))
        ]
        title = document.metadata.get("title") or path.stem
    source_id = database.save_source(
        project_id,
        {"title": title, "url": source_url, "source_type": "PDF", "local_path": str(path)},
    )
    count = index_pages(project_id, source_id, title, source_url, pages)
    return json.dumps(
        {
            "indexed_chunks": count,
            "source_id": source_id,
            "title": title,
            "url": source_url,
            "path": str(path),
        },
        ensure_ascii=False,
    )


@tool
def search_document_memory(query: str, project_id: str = "", limit: int = 5) -> str:
    """Retrieve relevant passages from previously indexed local research PDFs.

    Use when earlier research may contain useful evidence or when a source has
    already been indexed. `query` must be a focused natural-language question;
    `project_id` optionally restricts retrieval to one project; `limit` is 1-20.
    Returns relevant text chunks with source title, original URL, project, and
    page metadata. Uses persistent local ChromaDB and local HuggingFace
    embeddings; the embedding model may be downloaded on first use. Empty
    collections return no matches; storage/model errors are raised.
    """
    matches = search_documents(query, project_id or None, limit)
    return json.dumps(matches, ensure_ascii=False)
