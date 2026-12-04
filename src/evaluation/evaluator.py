"""Run the five live research scenarios and write truthful JSONL results."""

import json
import time
from pathlib import Path
from typing import Any

from langgraph.types import Command
from rich.console import Console

from src.agent.graph import build_graph, initial_state
from src.config import ROOT_DIR, get_settings
from src.evaluation.test_queries import TEST_QUERIES
from src.memory import database

RESULTS_PATH = ROOT_DIR / "evaluation_results.jsonl"
console = Console()


def run_evaluations(output_path: Path = RESULTS_PATH) -> list[dict[str, Any]]:
    """Run all five prompts or record each blocked case without inventing results."""
    blocked_reason = _configuration_blocker()
    records: list[dict[str, Any]] = []
    with output_path.open("w", encoding="utf-8") as output:
        for scenario in TEST_QUERIES:
            started = time.perf_counter()
            if blocked_reason:
                record = {
                    "scenario_id": scenario["id"],
                    "query": scenario["query"],
                    "status": "blocked",
                    "success": False,
                    "tools_used": [],
                    "tool_arguments": [],
                    "tool_results": [],
                    "sources_collected": 0,
                    "approval_required": None,
                    "approval_granted": None,
                    "execution_performed": False,
                    "steps_taken": 0,
                    "errors": [blocked_reason],
                    "duration_seconds": round(time.perf_counter() - started, 3),
                }
            else:
                record = _run_scenario(scenario, started)
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            records.append(record)
            console.print(
                f"{scenario['id']}: {record['status']} "
                f"(success={record['success']}, sources={record['sources_collected']})"
            )
    return records


def _configuration_blocker() -> str | None:
    try:
        settings = get_settings()
    except ValueError as exc:
        return str(exc)
    if not settings.tavily_api_key:
        return "Missing required environment setting: TAVILY_API_KEY."
    return None


def _run_scenario(scenario: dict[str, Any], started: float) -> dict[str, Any]:
    project = database.create_project(scenario["id"], scenario["query"])
    settings = get_settings()
    state = initial_state(project, settings.max_iterations)
    application = build_graph()
    config = {"configurable": {"thread_id": project["id"]}}
    result = application.invoke(state, config=config)
    snapshot = application.get_state(config)
    approval_required = "human_review" in snapshot.next
    approval_granted = False

    if approval_required:
        interrupt_value = snapshot.tasks[0].interrupts[0].value
        if not isinstance(interrupt_value, dict) or not interrupt_value.get("action"):
            raise RuntimeError("Approval checkpoint did not include a proposed action.")
        result = application.invoke(
            Command(resume={"decision": "reject"}), config=config
        )

    actions = result.get("tool_history", [])
    is_approval_case = scenario["id"] == "email-approval"
    success = bool(
        result.get("report_path")
        and Path(result["report_path"]).is_file()
        and (
            (is_approval_case and approval_required and result.get("status") == "cancelled")
            or (not is_approval_case and result.get("status") == "completed")
        )
    )
    return {
        "scenario_id": scenario["id"],
        "query": scenario["query"],
        "status": "completed" if success else "failed",
        "success": success,
        "tools_used": [item.get("tool") for item in actions],
        "tool_arguments": [item.get("arguments") for item in actions],
        "tool_results": [item.get("result") for item in actions],
        "sources_collected": len(result.get("sources", [])),
        "approval_required": approval_required,
        "approval_granted": approval_granted,
        "execution_performed": True,
        "steps_taken": len(actions),
        "errors": [result["error"]] if result.get("error") else [],
        "duration_seconds": round(time.perf_counter() - started, 3),
    }


if __name__ == "__main__":
    results = run_evaluations()
    passed = sum(item["success"] for item in results)
    console.print(f"Live evaluation: {passed}/{len(results)} scenarios passed.")
