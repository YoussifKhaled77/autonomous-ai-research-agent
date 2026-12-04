"""Persistent ChromaDB storage with local HuggingFace embeddings."""

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import ROOT_DIR

COLLECTION_NAME = "research_documents"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_vector_store() -> Chroma:
    """Open the persistent local document collection and embedding model."""
    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(ROOT_DIR / "chroma_db"),
    )


def index_pages(
    project_id: str,
    source_id: str,
    title: str,
    source_url: str,
    pages: list[dict[str, str | int]],
) -> int:
    """Chunk and index PDF pages once, retaining source and page metadata."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    documents = []
    for page in pages:
        text = str(page.get("text", "")).strip()
        if not text:
            continue
        chunks = splitter.split_text(text)
        for chunk_index, chunk in enumerate(chunks):
            documents.append(
                {
                    "id": f"{source_id}:{page['page']}:{chunk_index}",
                    "text": chunk,
                    "metadata": {
                        "project_id": project_id,
                        "source_id": source_id,
                        "title": title,
                        "url": source_url,
                        "page": int(page["page"]),
                        "chunk": chunk_index,
                    },
                }
            )
    if not documents:
        return 0
    store = get_vector_store()
    store.add_texts(
        texts=[item["text"] for item in documents],
        metadatas=[item["metadata"] for item in documents],
        ids=[item["id"] for item in documents],
    )
    return len(documents)


def search_documents(query: str, project_id: str | None = None, limit: int = 5) -> list[dict]:
    """Retrieve relevant local document chunks and their source/page metadata."""
    if not query.strip():
        raise ValueError("Query cannot be empty.")
    if not 1 <= limit <= 20:
        raise ValueError("limit must be between 1 and 20.")
    store = get_vector_store()
    filters = {"project_id": project_id} if project_id else None
    matches = store.similarity_search_with_relevance_scores(
        query, k=limit, filter=filters
    )
    return [
        {
            "text": document.page_content,
            "metadata": document.metadata,
            "relevance": score,
        }
        for document, score in matches
    ]
