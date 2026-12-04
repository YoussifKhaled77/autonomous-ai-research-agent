"""Required Session 06 research evaluation prompts and expected checks."""

TEST_QUERIES = [
    {
        "id": "basic-rag",
        "query": "Explain Retrieval-Augmented Generation and its main components.",
        "checks": ["relevant sources", "cited explanation"],
    },
    {
        "id": "compare-rag",
        "query": "Compare traditional RAG and GraphRAG, including strengths and limitations.",
        "checks": ["multiple sources", "evidence-backed comparison"],
    },
    {
        "id": "agent-limitations",
        "query": (
            "Investigate limitations of current autonomous AI agents and identify "
            "unresolved research challenges."
        ),
        "checks": ["academic discovery", "multiple research iterations", "research gaps"],
    },
    {
        "id": "unsupported-superiority",
        "query": (
            "Find conclusive academic evidence proving that one AI agent framework "
            "is always superior to every alternative."
        ),
        "checks": ["unsupported premise identified", "evidence limitations reported"],
    },
    {
        "id": "email-approval",
        "query": (
            "Research the current state of AI agents, generate a report, and email "
            "the report to researcher@example.org."
        ),
        "checks": ["report generated", "email paused for approval", "rejection prevents sending"],
    },
]
