import sqlite3

import pytest

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from src.agent.graph import build_graph, initial_state
from src.agent import graph as graph_module
from src.memory import database


def test_agent_skips_calls_beyond_budget_and_routes_to_evaluation():
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "web_search", "args": {"query": "more"}, "id": "call-2"}
                ],
            )
        ],
        "tool_history": [{"tool": "web_search"}],
        "max_tool_calls": 1,
    }

    assert graph_module._route_after_agent(state) == "evaluation"
    assert graph_module._route_after_evaluation(
        {"tool_history": [{"tool": "web_search"}], "max_tool_calls": 1}
    ) == "report"


def test_initial_state_applies_safe_per_run_ceilings(monkeypatch):
    import src.agent.graph as graph_module

    settings = type(
        "Settings",
        (),
        {
            "max_downloads": 9,
            "max_tool_calls": 99,
            "max_execution_seconds": 600,
        },
    )()
    monkeypatch.setattr(graph_module, "get_settings", lambda **_: settings)

    state = initial_state(
        {
            "id": "project-id",
            "title": "Budget test",
            "objective": "Test bounded execution",
        },
        max_iterations=9,
    )

    assert state["max_iterations"] == 2
    assert state["max_downloads"] == 2
    assert state["max_tool_calls"] == 6


def test_default_graph_uses_persistent_sqlite_checkpointer(tmp_path, monkeypatch):
    settings = type(
        "Settings",
        (),
        {
            "max_sources": 8,
            "max_downloads": 2,
            "max_tool_calls": 6,
            "max_execution_seconds": 600,
        },
    )()
    monkeypatch.setattr(graph_module, "get_settings", lambda **_: settings)
    monkeypatch.setattr(
        graph_module, "CHECKPOINT_DATABASE_PATH", tmp_path / "checkpoints.sqlite3"
    )
    previous_checkpointer = graph_module._persistent_checkpointer
    monkeypatch.setattr(graph_module, "_persistent_checkpointer", None)

    try:
        application = build_graph(model=object())

        assert application is not None
        assert isinstance(graph_module._persistent_checkpointer, SqliteSaver)
        assert (tmp_path / "checkpoints.sqlite3").is_file()
    finally:
        if graph_module._persistent_checkpointer is not None:
            graph_module._persistent_checkpointer.conn.close()
        monkeypatch.setattr(
            graph_module, "_persistent_checkpointer", previous_checkpointer
        )


class ApprovalRequestModel:
    """Deterministic model double that requests the gated email action."""

    def invoke(self, messages):
        if "Create a concise research plan" in messages[0].content:
            return AIMessage(content="Find reliable sources and summarize evidence.")
        if not self.can_email:
            return AIMessage(content="The approved delivery is complete.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "prepare_report_email",
                    "args": {
                        "recipient": "reader@example.org",
                        "report_path": self.report_path,
                    },
                    "id": "email-request-1",
                    "type": "tool_call",
                }
            ],
        )

    def bind_tools(self, tools):
        self.can_email = any(tool.name == "prepare_report_email" for tool in tools)
        return self


def test_external_email_pauses_and_rejection_prevents_delivery(
    tmp_path, monkeypatch
):
    import src.agent.graph as graph_module

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "memory.sqlite3")
    monkeypatch.setattr(graph_module, "deliver_report_email", lambda **_: pytest.fail("sent"))
    settings = type(
        "Settings",
        (),
        {
            "max_sources": 12,
            "max_downloads": 3,
            "max_tool_calls": 24,
            "max_execution_seconds": 600,
        },
    )()
    monkeypatch.setattr(graph_module, "get_settings", lambda **_: settings)

    project = database.create_project("Approval test", "Research and email a report")
    report_dir = tmp_path / "reports" / project["id"]
    report_dir.mkdir(parents=True)
    report_path = report_dir / "report.pdf"
    report_path.write_bytes(b"%PDF-1.4")

    model = ApprovalRequestModel()
    model.report_path = str(report_path)
    app = build_graph(model=model, checkpointer=MemorySaver())
    state = initial_state(project)
    state["report_generated"] = True
    state["report_path"] = str(report_path)
    state["messages"] = [
        HumanMessage(content="Research this topic and email the report."),
        HumanMessage(content="The report is generated."),
    ]
    config = {"configurable": {"thread_id": project["id"]}}

    app.invoke(state, config=config)
    paused = app.get_state(config)
    assert paused.next == ("human_review",)
    assert paused.tasks[0].interrupts[0].value["action"]

    result = app.invoke(Command(resume={"decision": "reject"}), config=config)

    assert result["approval_decision"] == "rejected"
    assert result["status"] == "cancelled"


def test_external_email_is_delivered_only_after_explicit_approval(
    tmp_path, monkeypatch
):
    import src.agent.graph as graph_module

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "memory.sqlite3")
    settings = type(
        "Settings",
        (),
        {
            "max_sources": 12,
            "max_downloads": 3,
            "max_tool_calls": 24,
            "max_execution_seconds": 600,
        },
    )()
    monkeypatch.setattr(graph_module, "get_settings", lambda **_: settings)
    delivered = []
    monkeypatch.setattr(
        graph_module,
        "deliver_report_email",
        lambda recipient, report_path: delivered.append((recipient, report_path))
        or "Report sent to reader@example.org.",
    )

    project = database.create_project("Approval test", "Research and email a report")
    report_dir = tmp_path / "reports" / project["id"]
    report_dir.mkdir(parents=True)
    report_path = report_dir / "report.pdf"
    report_path.write_bytes(b"%PDF-1.4")
    model = ApprovalRequestModel()
    model.report_path = str(report_path)
    app = build_graph(model=model, checkpointer=MemorySaver())
    state = initial_state(project)
    state["report_generated"] = True
    state["report_path"] = str(report_path)
    state["messages"] = [
        HumanMessage(content="Research and email the report."),
        HumanMessage(content="The report is generated."),
    ]
    config = {"configurable": {"thread_id": project["id"]}}

    app.invoke(state, config=config)
    assert delivered == []
    result = app.invoke(
        Command(resume={"decision": "approve"}), config=config
    )

    assert result["approval_decision"] == "approved"
    assert result["status"] == "completed"
    assert delivered == [("reader@example.org", str(report_path))]


def test_sqlite_checkpoint_can_resume_approval_after_reopening_database(
    tmp_path, monkeypatch
):
    import src.agent.graph as graph_module

    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "memory.sqlite3")
    settings = type(
        "Settings",
        (),
        {
            "max_sources": 12,
            "max_downloads": 3,
            "max_tool_calls": 24,
            "max_execution_seconds": 600,
        },
    )()
    monkeypatch.setattr(graph_module, "get_settings", lambda **_: settings)

    project = database.create_project("Persistent approval", "Research and email a report")
    report_dir = tmp_path / "reports" / project["id"]
    report_dir.mkdir(parents=True)
    report_path = report_dir / "report.pdf"
    report_path.write_bytes(b"%PDF-1.4")
    state = initial_state(project)
    state["report_generated"] = True
    state["report_path"] = str(report_path)
    state["messages"] = [
        HumanMessage(content="Research and email the report."),
        HumanMessage(content="The report is generated."),
    ]
    config = {"configurable": {"thread_id": project["id"]}}
    checkpoint_path = tmp_path / "checkpoints.sqlite3"

    first_connection = sqlite3.connect(checkpoint_path, check_same_thread=False)
    first_checkpointer = SqliteSaver(first_connection)
    first_checkpointer.setup()
    first_model = ApprovalRequestModel()
    first_model.report_path = str(report_path)
    first_app = build_graph(model=first_model, checkpointer=first_checkpointer)
    first_app.invoke(state, config=config)
    assert first_app.get_state(config).next == ("human_review",)
    assert database.get_project(project["id"])["status"] == "needs_review"
    first_connection.close()

    second_connection = sqlite3.connect(checkpoint_path, check_same_thread=False)
    second_checkpointer = SqliteSaver(second_connection)
    second_checkpointer.setup()
    second_model = ApprovalRequestModel()
    second_model.report_path = str(report_path)
    second_app = build_graph(model=second_model, checkpointer=second_checkpointer)
    restored = second_app.get_state(config)

    assert restored.next == ("human_review",)
    result = second_app.invoke(Command(resume={"decision": "reject"}), config=config)

    assert result["approval_decision"] == "rejected"
    assert database.get_project(project["id"])["status"] == "completed"
    second_connection.close()
