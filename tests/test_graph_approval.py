import pytest

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.agent.graph import build_graph, initial_state
from src.memory import database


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
