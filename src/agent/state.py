"""Typed state and stable-identity reducers for graph execution."""

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def merge_by_url(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Merge source records by their original URL without duplicate citations."""
    merged = {item["url"]: item for item in existing if item.get("url")}
    for item in incoming:
        if item.get("url"):
            merged[item["url"]] = {**merged.get(item["url"], {}), **item}
    return list(merged.values())


class ResearchState(TypedDict, total=False):
    """Information carried through planning, research, approval, and reporting."""

    messages: Annotated[list[AnyMessage], add_messages]
    project_id: str
    title: str
    objective: str
    research_plan: str
    sources: Annotated[list[dict[str, Any]], merge_by_url]
    findings: Annotated[list[dict[str, Any]], operator.add]
    evidence: Annotated[list[dict[str, Any]], operator.add]
    tool_history: Annotated[list[dict[str, Any]], operator.add]
    iteration: int
    max_iterations: int
    evaluation: dict[str, Any]
    report_path: str
    report_markdown: str
    report_generated: bool
    approval_decision: str
    pending_action: dict[str, Any]
    status: str
    error: str
    started_at: float
    max_downloads: int
    max_tool_calls: int
    max_execution_seconds: int
