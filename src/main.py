"""Terminal interface for starting and resuming research projects."""

import json
import uuid
from typing import Any

from langgraph.types import Command
from rich.console import Console
from rich.prompt import IntPrompt, Prompt
from rich.table import Table

from src.agent.graph import build_graph, initial_state
from src.config import get_settings
from src.memory import database

console = Console()


def main() -> None:
    """Run the interactive project menu."""
    console.print("[bold blue]AUTONOMOUS AI RESEARCH AGENT[/bold blue]")
    while True:
        console.print("\n1. Start new research\n2. Resume a project\n3. Research history\n4. Exit")
        choice = Prompt.ask("Select an option", choices=["1", "2", "3", "4"])
        if choice == "1":
            start_new_project()
        elif choice == "2":
            resume_project()
        elif choice == "3":
            show_history()
        else:
            return


def start_new_project() -> None:
    """Create a project record and invoke the autonomous graph."""
    try:
        settings = get_settings()
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return
    title = Prompt.ask("Research title")
    objective = Prompt.ask("Research objective")
    project = database.create_project(title, objective)
    state = initial_state(project, settings.max_iterations)
    run_project(project, state)


def resume_project() -> None:
    """Resume research from durable SQLite records in a fresh graph thread."""
    projects = database.list_projects()
    if not projects:
        console.print("No saved research projects.")
        return
    selected = _choose_project(projects)
    if selected is None:
        return
    project = database.get_project(selected["id"])
    if project is None:
        console.print("[red]That project no longer exists.[/red]")
        return
    try:
        settings = get_settings()
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return

    if project["status"] == "needs_review":
        run_project(
            project,
            state={},
            thread_id=project["id"],
            resume_pending=True,
        )
        return

    state = initial_state(project, settings.max_iterations)
    state["sources"] = [
        json.loads(source["metadata_json"]) for source in project["sources"]
    ]
    state["findings"] = project["findings"]
    state["evidence"] = project["evidence"]
    console.print(
        "Restored saved sources, findings, and evidence. This starts a new graph run."
    )
    run_project(project, state, thread_id=f"{project['id']}:resume:{uuid.uuid4()}")


def run_project(
    project: dict,
    state: dict,
    thread_id: str | None = None,
    resume_pending: bool = False,
) -> None:
    """Run a checkpointed graph and pause for explicit external-action approval."""
    application = build_graph()
    config = {
        "configurable": {"thread_id": thread_id or project["id"]},
        "recursion_limit": 120,
    }
    console.print(f"\n[bold]Research objective:[/bold] {project['objective']}")
    if resume_pending:
        result = application.get_state(config).values or {}
    else:
        result = application.invoke(state, config=config)
    snapshot = application.get_state(config)
    if resume_pending and "human_review" not in snapshot.next:
        console.print("[red]No saved human-approval checkpoint was found.[/red]")
        return

    if "human_review" in snapshot.next:
        interrupt_value = snapshot.tasks[0].interrupts[0].value
        console.print("\n[bold yellow]HUMAN APPROVAL REQUIRED[/bold yellow]")
        console.print_json(data=interrupt_value)
        decision = Prompt.ask(
            "Choose", choices=["approve", "reject", "modify"], default="reject"
        )
        answer: dict[str, Any] = {"decision": decision}
        if decision == "modify":
            answer["arguments"] = {
                "recipient": Prompt.ask("Recipient email"),
                "report_path": interrupt_value["arguments"]["report_path"],
            }
        if decision == "approve" or decision == "modify":
            console.print(
                "[yellow]SMTP credentials are used only after this explicit approval.[/yellow]"
            )
        result = application.invoke(Command(resume=answer), config=config)

    _show_result(result)


def show_history() -> None:
    """Display recent project records and report counts."""
    projects = database.list_projects()
    if not projects:
        console.print("No saved research projects.")
        return
    table = Table("ID", "Title", "Status", "Updated")
    for project in projects:
        table.add_row(
            project["id"][:8],
            project["title"],
            project["status"],
            project["updated_at"],
        )
    console.print(table)


def _choose_project(projects: list[dict]) -> dict | None:
    table = Table("Number", "Title", "Status")
    for index, project in enumerate(projects, start=1):
        table.add_row(str(index), project["title"], project["status"])
    console.print(table)
    index = IntPrompt.ask("Project number", default=1)
    if not 1 <= index <= len(projects):
        console.print("[red]Invalid project number.[/red]")
        return None
    return projects[index - 1]


def _show_result(result: dict) -> None:
    report_path = result.get("report_path")
    if report_path:
        console.print(f"\n[green]Report saved:[/green] {report_path}")
    if result.get("sources"):
        console.print(f"Sources collected: {len(result['sources'])}")
    if result.get("approval_decision") == "rejected":
        console.print("[yellow]The external action was rejected; nothing was sent.[/yellow]")
    evaluation = result.get("evaluation")
    if evaluation:
        console.print(f"Evidence assessment: {evaluation.get('summary', '')}")
    if result.get("research_plan"):
        console.print(f"Research plan: {result['research_plan']}")
    for action in result.get("tool_history", []):
        console.print(
            f"[cyan]{action['tool']}[/cyan] "
            f"{json.dumps(action.get('arguments', {}), ensure_ascii=False)}"
        )


if __name__ == "__main__":
    main()
