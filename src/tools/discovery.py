"""Web and academic discovery tools with source-preserving results."""

import json
import ipaddress
import socket
import uuid
from pathlib import Path
from urllib.parse import urljoin, urlparse

import arxiv
import requests
from langchain_core.tools import tool
from tavily import TavilyClient

from src.config import ROOT_DIR, get_settings

DOCUMENTS_DIR = ROOT_DIR / "documents"
MAX_PDF_BYTES = 50 * 1024 * 1024


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the public web for current evidence using Tavily.

    Use for current information, technical documentation, institutional sources,
    and follow-up queries. `query` should be focused; `max_results` is 1-8.
    Returns JSON results containing title, URL, relevant extract, date when
    available, and relevance score. Requires TAVILY_API_KEY. Search snippets are
    discovery evidence, not a substitute for checking the original source.
    Can raise a clear configuration error or a Tavily/network exception.
    """
    settings = get_settings(require_llm=False)
    if not settings.tavily_api_key:
        raise ValueError("TAVILY_API_KEY is required for web search.")
    if not query.strip():
        raise ValueError("Search query cannot be empty.")
    if not 1 <= max_results <= 8:
        raise ValueError("max_results must be between 1 and 8.")

    response = TavilyClient(api_key=settings.tavily_api_key).search(
        query=query.strip(),
        max_results=max_results,
        include_answer=False,
        include_raw_content=False,
        timeout=30,
    )
    results = [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
            "published_date": item.get("published_date"),
            "score": item.get("score"),
            "source_type": "web",
        }
        for item in response.get("results", [])
    ]
    return json.dumps(results, ensure_ascii=False)


@tool
def search_academic_papers(query: str, max_results: int = 5) -> str:
    """Discover academic papers in arXiv and return traceable metadata.

    Use when a research question needs scholarly literature, abstracts, authors,
    publication dates, DOI identifiers, or public PDF URLs. `query` is an arXiv
    search expression or topic; `max_results` is 1-10. Returns JSON records with
    title, authors, abstract, date, DOI, paper URL, PDF URL, and source type.
    arXiv includes preprints and is not proof of peer review. Results are limited
    to arXiv and may omit papers indexed elsewhere. Raises API/network errors.
    """
    if not query.strip():
        raise ValueError("Search query cannot be empty.")
    if not 1 <= max_results <= 10:
        raise ValueError("max_results must be between 1 and 10.")

    search = arxiv.Search(
        query=query.strip(),
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    client = arxiv.Client(page_size=max_results, delay_seconds=3.0, num_retries=2)
    papers = []
    for result in client.results(search):
        papers.append(
            {
                "title": result.title,
                "authors": [author.name for author in result.authors],
                "abstract": result.summary,
                "publication_date": (
                    result.published.date().isoformat() if result.published else None
                ),
                "doi": result.doi,
                "url": result.entry_id,
                "pdf_url": result.pdf_url,
                "source_type": "arXiv preprint",
            }
        )
    return json.dumps(papers, ensure_ascii=False)


@tool
def download_paper(pdf_url: str, project_id: str) -> str:
    """Download a publicly accessible PDF into the specified research project.

    Use only when a source exposes a direct public PDF URL and its content needs
    page-level analysis. `pdf_url` must use HTTP or HTTPS; `project_id` must be a
    UUID created by this application. Returns the local path and download
    metadata. Files are deduplicated by URL and capped at 50 MiB. This does not
    bypass paywalls or access controls. Unsupported content, unsafe identifiers,
    oversized files, HTTP failures, and network timeouts raise explicit errors.
    """
    _validate_pdf_url(pdf_url)
    try:
        project_uuid = uuid.UUID(project_id)
    except ValueError as exc:
        raise ValueError("project_id must be a valid UUID.") from exc

    project_dir = (DOCUMENTS_DIR / str(project_uuid) / "papers").resolve()
    project_dir.mkdir(parents=True, exist_ok=True)
    if not project_dir.is_relative_to(DOCUMENTS_DIR.resolve()):
        raise ValueError("Resolved download path is outside the documents directory.")

    import hashlib

    digest = hashlib.sha256(pdf_url.encode("utf-8")).hexdigest()
    destination = project_dir / f"{digest}.pdf"
    if destination.exists():
        return json.dumps(
            {"path": str(destination), "url": pdf_url, "downloaded": False}
        )

    current_url = pdf_url
    response = None
    for redirect_number in range(6):
        _validate_pdf_url(current_url)
        response = requests.get(
            current_url,
            stream=True,
            timeout=(10, 45),
            headers={"User-Agent": "AutonomousResearchAgent/1.0"},
            allow_redirects=False,
        )
        if response.is_redirect:
            target = response.headers.get("Location")
            response.close()
            if not target or redirect_number == 5:
                raise ValueError("PDF URL exceeded the safe redirect limit.")
            current_url = urljoin(current_url, target)
            continue
        break
    if response is None:
        raise RuntimeError("Unable to retrieve the requested PDF.")
    try:
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        content_length = int(response.headers.get("Content-Length", "0") or 0)
        if content_length > MAX_PDF_BYTES:
            raise ValueError("PDF exceeds the 50 MiB download limit.")
        if "pdf" not in content_type and not pdf_url.lower().split("?")[0].endswith(".pdf"):
            raise ValueError("URL does not appear to point to a public PDF.")

        temporary = destination.with_suffix(".part")
        total = 0
        try:
            with temporary.open("wb") as file:
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > MAX_PDF_BYTES:
                        raise ValueError("PDF exceeds the 50 MiB download limit.")
                    file.write(chunk)
            with temporary.open("rb") as file:
                if file.read(5) != b"%PDF-":
                    raise ValueError("Downloaded content is not a valid PDF.")
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()
    finally:
        response.close()

    return json.dumps(
        {"path": str(destination), "url": pdf_url, "downloaded": True, "bytes": total}
    )


def safe_pdf_path(path: str) -> Path:
    """Resolve a local PDF and reject paths outside the managed documents tree."""
    candidate = Path(path).expanduser().resolve()
    root = DOCUMENTS_DIR.resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("PDF path must be inside the managed documents directory.")
    if candidate.suffix.lower() != ".pdf" or not candidate.is_file():
        raise ValueError("Path must refer to an existing PDF file.")
    return candidate


def _validate_pdf_url(value: str) -> None:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("pdf_url must be an absolute HTTP or HTTPS URL.")
    if parsed.username or parsed.password:
        raise ValueError("PDF URLs must not contain embedded credentials.")
    if parsed.port not in {None, 80, 443}:
        raise ValueError("PDF URLs may use only standard HTTP/HTTPS ports.")
    host = parsed.hostname.rstrip(".").lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".localhost"):
        raise ValueError("Localhost PDF URLs are not permitted.")
    try:
        addresses = {
            item[4][0]
            for item in socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
        }
    except socket.gaierror as exc:
        raise ValueError(f"Unable to resolve public PDF host: {host}") from exc
    if not addresses or any(not ipaddress.ip_address(address).is_global for address in addresses):
        raise ValueError("PDF URLs must resolve only to globally routable addresses.")


@tool
def read_pdf(path: str, max_pages: int = 40) -> str:
    """Extract page-numbered text from a downloaded research PDF.

    Use after `download_paper` when evidence must be checked against the paper
    itself. `path` must be within this application's managed documents directory;
    `max_pages` is 1-100. Returns JSON with the document path, metadata title,
    page numbers, and extracted text. Scanned/image-only pages may have no text;
    no OCR is attempted. Raises an error for invalid paths, corrupt PDFs, or
    unsupported page limits.
    """
    import pymupdf

    if not 1 <= max_pages <= 100:
        raise ValueError("max_pages must be between 1 and 100.")
    pdf_path = safe_pdf_path(path)
    with pymupdf.open(pdf_path) as document:
        pages = [
            {"page": index + 1, "text": document[index].get_text("text")[:12000]}
            for index in range(min(len(document), max_pages))
        ]
        result = {
            "path": str(pdf_path),
            "title": document.metadata.get("title") or pdf_path.stem,
            "page_count": len(document),
            "pages": pages,
        }
    return json.dumps(result, ensure_ascii=False)
