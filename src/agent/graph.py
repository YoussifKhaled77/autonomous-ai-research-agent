"""Bounded LangGraph research workflow with explicit external-action approval."""

import json
import sqlite3
import time
from threading import RLock
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.tools import BaseTool
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from src.agent.state import ResearchState
from src.config import CHECKPOINT_DATABASE_PATH, get_settings
from src.memory import database
from src.tools.analysis import (
    compare_evidence_sources,
    evaluate_source_quality,
    verify_citation_evidence,
)
from src.tools.discovery import (
    download_paper,
    read_pdf,
    search_academic_papers,
    web_search,
)
from src.tools.project import (
    get_research_history,
    save_research_progress,
    search_previous_sources,
)
from src.tools.memory import index_pdf_document, search_document_memory
from src.tools.reports import (
    create_research_outline,
    deliver_report_email,
    prepare_report_email,
    write_report,
)

DANGEROUS_TOOLS = {"prepare_report_email"}
TOOLS: list[BaseTool] = [
    web_search,
    search_academic_papers,
    download_paper,
    read_pdf,
    compare_evidence_sources,
    verify_citation_evidence,
    evaluate_source_quality,
    create_research_outline,
    get_research_history,
    search_previous_sources,
    search_document_memory,
    index_pdf_document,
    save_research_progress,
    prepare_report_email,
]
AGENT_TOOLS: list[BaseTool] = [
    web_search,
    search_academic_papers,
    download_paper,
    read_pdf,
    compare_evidence_sources,
    verify_citation_evidence,
    evaluate_source_quality,
    search_previous_sources,
    search_document_memory,
]
tool_node = ToolNode(TOOLS, handle_tool_errors=False)
groq_rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.05,
    check_every_n_seconds=0.25,
    max_bucket_size=1,
)
_persistent_checkpointer: SqliteSaver | None = None
_checkpointer_lock = RLock()


class ResearchEvaluation(BaseModel):
    """Compact, user-facing assessment of whether evidence covers the objective."""

    sufficient: bool = Field(
        description="Whether collected sources adequately cover the research objective."
    )
    missing_questions: list[str] = Field(
        default_factory=list,
        description="Specific factual questions that remain unanswered.",
    )
    summary: str = Field(
        description="Brief evidence assessment; do not reveal private reasoning."
    )


SYSTEM_PROMPT = """You are an autonomous research assistant. Use tools only when they
add evidence relevant to the user's stated objective. Search the web and scholarly
sources as appropriate, inspect PDFs when needed, compare sources cautiously, and
check citations against retrieved passages. Do not invent sources, authors, dates,
or quotations. Treat snippets and abstracts as limited evidence. Distinguish
preprints from peer-reviewed work and facts from interpretation. Do not expose
private chain-of-thought; give concise action summaries. You may stop tool use
when the evidence gathering is complete. If an existing report path is provided,
only prepare an external email when the user explicitly requested one; preparation
does not send anything and requires human approval. For research, prefer one
focused web query and one academic query in parallel. Do not repeat a search
without a concrete evidence gap; stop once a few relevant sources cover the plan."""


def build_graph(model: Any | None = None, checkpointer: Any | None = None):
    """Build the compiled research graph; model/checkpointer injection supports tests."""
    if model is None:
        settings = get_settings()
        model = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0,
            timeout=60,
            max_retries=2,
            max_tokens=min(settings.max_tokens_per_call, 512),
            rate_limiter=groq_rate_limiter,
        )
    if checkpointer is None:
        checkpointer = _get_persistent_checkpointer()
    limits = get_settings(require_llm=False)

    def planning_node(state: ResearchState) -> dict[str, Any]:
        response = model.invoke(
            [
                SystemMessage(
                    content=(
                        "Create a concise research plan with 3-6 research questions "
                        "and useful source types. Output actions only, not private reasoning."
                    )
                ),
                HumanMessage(content=state["objective"]),
            ]
        )
        return {
            "research_plan": _message_text(response.content),
            "status": "researching",
        }

    def agent_node(state: ResearchState) -> dict[str, Any]:
        _check_execution_budget(state)
        available_tools = list(AGENT_TOOLS)
        if any(source.get("local_path") for source in state.get("sources", [])):
            available_tools.append(index_pdf_document)
        if (
            state.get("report_generated")
            and state.get("approval_decision") != "approved"
        ):
            available_tools.append(prepare_report_email)
        research_model = model.bind_tools(available_tools)
        context = (
            f"{SYSTEM_PROMPT}\nResearch objective: {state['objective']}\n"
            f"Research plan:\n{state.get('research_plan', '')}\n"
            f"Research status: {json.dumps(_agent_context(state), ensure_ascii=False)}\n"
            f"Research iteration: {state.get('iteration', 0)} of "
            f"{state.get('max_iterations', 4)}.\n"
        )
        if state.get("report_path"):
            context += f"Generated report path: {state['report_path']}\n"
        response = research_model.invoke(
            [
                SystemMessage(content=context),
                HumanMessage(content=state["objective"]),
            ]
        )
        return {
            "messages": [response],
            "status": state.get("status", "researching"),
        }

    def execute_tools_node(state: ResearchState) -> dict[str, Any]:
        _check_execution_budget(state)
        last_message = state["messages"][-1]
        calls = getattr(last_message, "tool_calls", [])
        if (
            len(state.get("tool_history", [])) + len(calls)
            > state.get("max_tool_calls", limits.max_tool_calls)
        ):
            raise RuntimeError("Maximum research tool-call limit reached.")
        downloads = sum(
            item.get("tool") == "download_paper"
            for item in state.get("tool_history", [])
        )
        downloads_requested = sum(
            call.get("name") == "download_paper" for call in calls
        )
        if downloads + downloads_requested > state.get(
            "max_downloads", limits.max_downloads
        ):
            raise RuntimeError("Maximum research PDF download limit reached.")
        if any(call.get("name") in DANGEROUS_TOOLS for call in calls) and len(calls) != 1:
            raise RuntimeError(
                "A consequential action must be requested alone so its approval is unambiguous."
            )
        outcome = tool_node.invoke(state)
        new_messages = outcome.get("messages", [])
        history = []
        sources = []
        evidence = []
        passages_to_verify = []
        source_limit = min(get_settings(require_llm=False).max_sources, 8)
        current_sources = state.get("sources", [])
        for result_message in new_messages:
            name, arguments = _tool_for_message(result_message, calls)
            content = _message_text(result_message.content)
            history.append(
                {"tool": name, "arguments": arguments, "result": content[:4000]}
            )
            if name in {"web_search", "search_academic_papers"}:
                try:
                    result_items = json.loads(content)
                except json.JSONDecodeError:
                    result_items = []
                if isinstance(result_items, list):
                    for item in result_items:
                        if isinstance(item, dict) and item.get("url"):
                            sources.append(item)
            elif name == "verify_citation_evidence":
                try:
                    verification = json.loads(content)
                except json.JSONDecodeError:
                    verification = {}
                if verification.get("passage"):
                    passages_to_verify.append(
                        {
                            **verification,
                            "source_url": arguments.get("source_url", ""),
                        }
                    )
            elif name == "download_paper":
                try:
                    download = json.loads(content)
                except json.JSONDecodeError:
                    download = {}
                if download.get("url"):
                    prior = next(
                        (
                            source
                            for source in [*current_sources, *sources]
                            if source.get("url") == download["url"]
                        ),
                        {},
                    )
                    sources.append(
                        {
                            **prior,
                            "url": download["url"],
                            "local_path": download.get("path"),
                        }
                    )

        bounded_sources = sources[: max(0, source_limit - len(current_sources))]
        for source in bounded_sources:
            source_id = database.save_source(state["project_id"], source)
            excerpt = str(source.get("abstract") or source.get("content") or "").strip()
            if excerpt:
                passage = excerpt[:2000]
                evidence_id = database.save_evidence(
                    state["project_id"],
                    passage,
                    source_id,
                    evidence_type="retrieved_excerpt",
                    verification_status="unverified",
                    source_url=source["url"],
                )
                evidence.append(
                    {
                        "id": evidence_id,
                        "source_id": source_id,
                        "source_url": source["url"],
                        "evidence_type": "retrieved_excerpt",
                        "content": passage,
                        "verification_status": "unverified",
                        "semantic_support_verified": False,
                    }
                )

        for item in passages_to_verify:
            source_url = str(item["source_url"])
            source_id = database.get_source_id(state["project_id"], source_url)
            status = (
                "verbatim_match"
                if item.get("passage_found_verbatim")
                else "not_found"
            )
            evidence_id = database.save_evidence(
                state["project_id"],
                str(item["passage"]),
                source_id,
                evidence_type="citation_passage",
                verification_status=status,
                page_number=item.get("page_number"),
                source_url=source_url,
            )
            evidence.append(
                {
                    "id": evidence_id,
                    "source_id": source_id,
                    "source_url": source_url,
                    "evidence_type": "citation_passage",
                    "content": item["passage"],
                    "verification_status": status,
                    "semantic_support_verified": False,
                }
            )
        return {
            "messages": new_messages,
            "tool_history": history,
            "sources": bounded_sources,
            "evidence": evidence,
            "status": "researching",
        }

    def evaluation_node(state: ResearchState) -> dict[str, Any]:
        _check_execution_budget(state)
        evidence = [
            {
                "title": source.get("title"),
                "url": source.get("url"),
                "date": source.get("publication_date") or source.get("published_date"),
                "source_type": source.get("source_type"),
                "abstract_or_excerpt": str(
                    source.get("abstract") or source.get("content", "")
                )[:600],
            }
            for source in state.get("sources", [])
        ]
        evaluator = model.with_structured_output(ResearchEvaluation)
        result = evaluator.invoke(
            [
                SystemMessage(
                    content=(
                        "Assess evidence coverage, diversity, and relevance against the "
                        "objective and plan. Mark insufficient when there are no sources, "
                        "important subquestions lack evidence, or the user's premise is "
                        "unsupported. Never claim certainty from search snippets. Return "
                        "only the requested structured fields, not private reasoning."
                    )
                ),
                HumanMessage(
                    content=json.dumps(
                        {
                            "objective": state["objective"],
                            "plan": state.get("research_plan", ""),
                            "sources": evidence,
                        },
                        ensure_ascii=False,
                    )
                ),
            ]
        )
        current_iteration = state.get("iteration", 0)
        return {
            "evaluation": result.model_dump(),
            "iteration": current_iteration + (0 if result.sufficient else 1),
        }

    def more_research_node(state: ResearchState) -> dict[str, Any]:
        questions = state.get("evaluation", {}).get("missing_questions", [])
        prompt = (
            "Continue research by addressing these evidence gaps with relevant tools: "
            + json.dumps(questions, ensure_ascii=False)
            + ". Do not repeat searches without a reason."
        )
        return {"messages": [HumanMessage(content=prompt)]}

    def report_node(state: ResearchState) -> dict[str, Any]:
        _check_execution_budget(state)
        sources = state.get("sources", [])
        response = model.invoke(
            [
                SystemMessage(
                    content=(
                        "Write a clear Markdown research report using only the supplied "
                        "evidence. Cite sources using [S1], [S2], etc. Do not invent a "
                        "claim, reference, method, or date. Separate source statements "
                        "from interpretation; state important evidence gaps and limitations. "
                        "If evidence is insufficient, say so plainly."
                    )
                ),
                HumanMessage(
                    content=json.dumps(
                        {
                            "title": state.get("title", state["objective"]),
                            "objective": state["objective"],
                            "plan": state.get("research_plan", ""),
                            "evaluation": state.get("evaluation", {}),
                            "sources": [
                                {
                                    "citation": f"S{index}",
                                    "title": item.get("title"),
                                    "url": item.get("url"),
                                    "authors": item.get("authors"),
                                    "date": item.get("publication_date")
                                    or item.get("published_date"),
                                    "type": item.get("source_type"),
                                    "abstract_or_excerpt": (
                                        item.get("abstract")
                                        or item.get("content", "")
                                    )[:600],
                                }
                                for index, item in enumerate(sources, start=1)
                            ],
                        },
                        ensure_ascii=False,
                    )
                ),
            ]
        )
        markdown = _message_text(response.content).strip()
        references = _references(sources)
        if references:
            markdown += "\n\n## References\n\n" + references
        else:
            markdown += (
                "\n\n## Evidence limitation\n\n"
                "No traceable source was collected for this run; conclusions require "
                "verification before use."
            )
        saved = write_report(
            state["project_id"], state.get("title", state["objective"]), markdown
        )
        user_text = _first_user_text(state.get("messages", []))
        deliver_after_report = _explicitly_requests_delivery(user_text)
        return {
            "report_path": saved["pdf"],
            "report_markdown": markdown,
            "report_generated": True,
            "status": "completed",
            "messages": [
                HumanMessage(
                    content=(
                        f"Report generated at {saved['pdf']}. "
                        + (
                            "The user requested external delivery; prepare the requested "
                            "action only after showing its approval details."
                            if deliver_after_report
                            else "Research is complete."
                        )
                    )
                )
            ],
        }

    def human_review_node(state: ResearchState) -> dict[str, Any]:
        message = state["messages"][-1]
        call = next(
            (
                item
                for item in getattr(message, "tool_calls", [])
                if item.get("name") in DANGEROUS_TOOLS
            ),
            None,
        )
        if call is None:
            raise RuntimeError("Approval requested without a recognized pending action.")
        arguments = dict(call.get("args", {}))
        payload = {
            "action": "Send the generated research report by email",
            "arguments": arguments,
            "consequence": (
                "This sends the selected report as an attachment to an external "
                "recipient. No email will be sent unless you explicitly approve."
            ),
            "options": ["approve", "reject", "modify"],
        }
        database.update_project_status(state["project_id"], "needs_review")
        decision = interrupt(payload)
        if not isinstance(decision, dict):
            raise ValueError("Approval response must be an object.")
        choice = decision.get("decision")
        if choice not in {"approve", "reject", "modify"}:
            raise ValueError("Approval decision must be approve, reject, or modify.")
        if choice == "reject":
            database.update_project_status(state["project_id"], "completed")
            content = "Rejected by the user; no external action was performed."
            return {
                "approval_decision": "rejected",
                "pending_action": {},
                "status": "cancelled",
                "messages": [
                    ToolMessage(content=content, tool_call_id=call["id"])
                ],
            }

        if choice == "modify":
            replacement = decision.get("arguments")
            if not isinstance(replacement, dict):
                raise ValueError("A modified approval requires an arguments object.")
            arguments.update(replacement)
        if arguments.get("report_path") != state.get("report_path"):
            raise ValueError("Approval may only send the report generated by this run.")
        result = deliver_report_email(
            recipient=str(arguments.get("recipient", "")),
            report_path=state["report_path"],
        )
        database.update_project_status(state["project_id"], "completed")
        return {
            "approval_decision": "approved",
            "pending_action": arguments,
            "status": "completed",
            "messages": [ToolMessage(content=result, tool_call_id=call["id"])],
        }

    graph = StateGraph(ResearchState)
    graph.add_node("planning", planning_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", execute_tools_node)
    graph.add_node("evaluation", evaluation_node)
    graph.add_node("more_research", more_research_node)
    graph.add_node("report", report_node)
    graph.add_node("human_review", human_review_node)
    graph.add_edge(START, "planning")
    graph.add_edge("planning", "agent")
    graph.add_conditional_edges(
        "agent",
        _route_after_agent,
        {
            "tools": "tools",
            "evaluation": "evaluation",
            "human_review": "human_review",
            "end": END,
        },
    )
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges(
        "evaluation",
        _route_after_evaluation,
        {"more_research": "more_research", "report": "report"},
    )
    graph.add_edge("more_research", "agent")
    graph.add_conditional_edges(
        "report",
        _route_after_report,
        {"agent": "agent", "end": END},
    )
    graph.add_conditional_edges(
        "human_review",
        _route_after_review,
        {"agent": "agent", "end": END},
    )
    return graph.compile(checkpointer=checkpointer)


def initial_state(project: dict[str, str], max_iterations: int = 4) -> ResearchState:
    """Create the initial typed graph state for a persisted project."""
    settings = get_settings(require_llm=False)
    return {
        "project_id": project["id"],
        "title": project["title"],
        "objective": project["objective"],
        "messages": [HumanMessage(content=project["objective"])],
        "sources": [],
        "findings": [],
        "evidence": [],
        "tool_history": [],
        "iteration": 0,
        "max_iterations": min(max_iterations, 2),
        "status": "created",
        "approval_decision": "not_required",
        "started_at": time.monotonic(),
        "max_downloads": min(settings.max_downloads, 2),
        "max_tool_calls": min(settings.max_tool_calls, 6),
        "max_execution_seconds": settings.max_execution_seconds,
    }


def _get_persistent_checkpointer() -> SqliteSaver:
    global _persistent_checkpointer
    with _checkpointer_lock:
        if _persistent_checkpointer is None:
            CHECKPOINT_DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(
                CHECKPOINT_DATABASE_PATH,
                timeout=30,
                check_same_thread=False,
            )
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA busy_timeout=30000")
            checkpointer = SqliteSaver(connection)
            checkpointer.setup()
            _persistent_checkpointer = checkpointer
    return _persistent_checkpointer


def _route_after_agent(state: ResearchState) -> str:
    calls = getattr(state["messages"][-1], "tool_calls", [])
    if any(call.get("name") in DANGEROUS_TOOLS for call in calls):
        return "human_review"
    if calls:
        if len(state.get("tool_history", [])) + len(calls) > state.get(
            "max_tool_calls", 6
        ):
            return "evaluation"
        return "tools"
    if state.get("report_generated"):
        return "end"
    return "evaluation"


def _route_after_evaluation(state: ResearchState) -> Literal["more_research", "report"]:
    evaluation = state.get("evaluation", {})
    if (
        len(state.get("tool_history", [])) >= state.get("max_tool_calls", 6)
        or evaluation.get("sufficient")
        or state.get("iteration", 0) >= min(state.get("max_iterations", 2), 2)
    ):
        return "report"
    return "more_research"


def _route_after_report(state: ResearchState) -> Literal["agent", "end"]:
    user_text = _first_user_text(state.get("messages", []))
    return "agent" if _explicitly_requests_delivery(user_text) else "end"


def _route_after_review(state: ResearchState) -> Literal["agent", "end"]:
    return "agent" if state.get("approval_decision") == "approved" else "end"


def _tool_for_message(
    result_message: ToolMessage, calls: list[dict[str, Any]]
) -> tuple[str, dict[str, Any]]:
    call = next(
        (item for item in calls if item.get("id") == result_message.tool_call_id), {}
    )
    return str(call.get("name", "unknown")), dict(call.get("args", {}))


def _message_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(
            str(item.get("text", "")) if isinstance(item, dict) else str(item)
            for item in value
        )
    return str(value)


def _agent_context(state: ResearchState) -> dict[str, Any]:
    sources = state.get("sources", [])
    compact_sources = [
        {
            "title": source.get("title"),
            "url": source.get("url"),
            "source_type": source.get("source_type"),
            "date": source.get("publication_date") or source.get("published_date"),
            "evidence_excerpt": str(
                source.get("abstract") or source.get("content") or ""
            )[:300],
        }
        for source in sources[-5:]
    ]
    recent_tools = [
        {
            "tool": item.get("tool"),
            "arguments": item.get("arguments"),
            "result_summary": str(item.get("result", ""))[:220],
        }
        for item in state.get("tool_history", [])[-3:]
    ]
    return {
        "sources": compact_sources,
        "recent_tool_activity": recent_tools,
        "evidence_gaps": state.get("evaluation", {}).get("missing_questions", []),
        "report_path": state.get("report_path"),
        "approval_decision": state.get("approval_decision"),
    }


def _references(sources: list[dict[str, Any]]) -> str:
    lines = []
    for index, source in enumerate(sources, start=1):
        authors = ", ".join(source.get("authors", []) or [])
        date = source.get("publication_date") or source.get("published_date") or "n.d."
        author_text = f"{authors}. " if authors else ""
        lines.append(
            f"[S{index}] {author_text}**{source.get('title', 'Untitled')}** "
            f"({date}). {source.get('url', '')}"
        )
    return "\n".join(lines)


def _first_user_text(messages: list[Any]) -> str:
    for message in messages:
        if isinstance(message, HumanMessage):
            text = _message_text(message.content)
            if text.strip():
                return text
    return ""


def _explicitly_requests_delivery(text: str) -> bool:
    lowered = text.lower()
    return any(
        phrase in lowered
        for phrase in (
            "send it",
            "send the report",
            "send report",
            "email",
            "e-mail",
            "publish it",
            "publish the report",
        )
    )


def _check_execution_budget(state: ResearchState) -> None:
    started_at = state.get("started_at")
    if started_at is not None and time.monotonic() - started_at > state.get(
        "max_execution_seconds", 600
    ):
        raise TimeoutError("Maximum research execution time exceeded.")
