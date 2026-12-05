"""Streamlit interface for the autonomous research agent."""

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import streamlit as st
from langgraph.types import Command

from src.agent.graph import build_graph, initial_state
from src.config import ROOT_DIR, get_settings
from src.evaluation.evaluator import EVALUATION_ERRORS, _safe_error_message
from src.memory import database

REPORTS_DIR = ROOT_DIR / "reports"

st.set_page_config(
    page_title="Research Studio",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    _initialize_session()
    _apply_theme()
    page = _sidebar()

    if page == "Research workspace":
        _workspace()
    elif page == "Project library":
        _library()
    else:
        _about()


def _initialize_session() -> None:
    st.session_state.setdefault("latest_result", None)
    st.session_state.setdefault("latest_project_id", None)
    st.session_state.setdefault("pending_approval", None)


def _apply_theme() -> None:
    st.markdown(
        """
        <style>
        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
        h1, h2, h3 { font-family: 'DM Sans', sans-serif; letter-spacing: -0.035em; }
        .stApp { background: #f5f7fb; }
        [data-testid="stSidebar"] { background: #101b2c; }
        [data-testid="stSidebar"] { color: #e7edf5; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            color: #e7edf5;
        }
        [data-testid="stSidebar"] [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
            color: #155e54 !important;
        }
        .hero {
            padding: 2rem 2.2rem; border-radius: 22px; color: white;
            background: linear-gradient(120deg, #10243b 0%, #174e67 58%, #248b83 100%);
            margin-bottom: 1.5rem;
        }
        .hero h1 { color: white; margin-bottom: .35rem; }
        .hero p { color: #d6e8ed; margin-bottom: 0; font-size: 1.03rem; }
        .eyebrow { color: #71d3c3; text-transform: uppercase; letter-spacing: .14em;
                   font-size: .73rem; font-weight: 700; }
        div[data-testid="stMetric"] {
            background: white; border: 1px solid #e6ebf2; padding: 1rem 1.2rem;
            border-radius: 14px; box-shadow: 0 3px 14px #1c34450a;
        }
        div.stButton > button[kind="primary"] {
            background: #177d79; border-color: #177d79; border-radius: 10px;
        }
        div[data-testid="stForm"] {
            background: white; padding: 1.4rem; border: 1px solid #e6ebf2;
            border-radius: 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _sidebar() -> str:
    with st.sidebar:
        st.markdown("## ◈ Research Studio")
        st.caption("AUTONOMOUS RESEARCH WORKSPACE")
        page = st.radio(
            "Navigation",
            ["Research workspace", "Project library", "About"],
            label_visibility="collapsed",
        )
        st.divider()
        try:
            settings = get_settings()
            st.success("Groq configured", icon="✅")
            st.caption(f"Model: {settings.groq_model}")
            if settings.tavily_api_key:
                st.success("Web search configured", icon="✅")
            else:
                st.warning("Add TAVILY_API_KEY to .env")
        except ValueError as exc:
            st.warning(str(exc))
        if st.session_state.pending_approval:
            st.warning("An external action is waiting for your approval.")
        st.divider()
        st.caption("Private by design · Local SQLite memory")
    return page


def _workspace() -> None:
    projects = database.list_projects()
    latest = st.session_state.latest_result or {}
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Research, grounded in evidence</div>
          <h1>Your research workspace</h1>
          <p>Turn a focused question into a source-backed report, with every
             consequential action kept under your control.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    metrics = st.columns(3)
    metrics[0].metric("Research projects", len(projects))
    metrics[1].metric("Sources in latest run", len(latest.get("sources", [])))
    metrics[2].metric("Latest status", _status_label(latest.get("status")))

    st.subheader("Start a research project")
    with st.form("research_request", clear_on_submit=False):
        title = st.text_input(
            "Project title",
            placeholder="e.g. Evidence-based comparison of RAG architectures",
            max_chars=120,
        )
        objective = st.text_area(
            "Research question",
            placeholder="Describe what you want to investigate, compare, or verify.",
            height=130,
            max_chars=2000,
        )
        submitted = st.form_submit_button(
            "Start research", type="primary", use_container_width=True
        )
    if submitted:
        _start_research(title, objective)

    _approval_panel()
    if st.session_state.latest_result:
        _show_result(
            st.session_state.latest_result,
            st.session_state.latest_project_id,
        )


def _start_research(title: str, objective: str) -> None:
    if not title.strip() or not objective.strip():
        st.error("Enter both a project title and a research question.")
        return
    try:
        settings = get_settings()
        if not settings.tavily_api_key:
            raise ValueError("Missing TAVILY_API_KEY. Add it to the local .env file.")
        project = database.create_project(title, objective)
        application = build_graph()
        config = {
            "configurable": {"thread_id": project["id"]},
            "recursion_limit": 120,
        }
        state = initial_state(project, settings.max_iterations)
        with st.status("Preparing the research workflow…", expanded=True) as status:
            for update in application.stream(
                state, config=config, stream_mode="updates"
            ):
                node = next(iter(update), "workflow")
                status.update(label=_progress_label(node))
            snapshot = application.get_state(config)
            if "human_review" in snapshot.next:
                interrupt = snapshot.tasks[0].interrupts[0].value
                st.session_state.pending_approval = {
                    "application": application,
                    "config": config,
                    "project_id": project["id"],
                    "payload": interrupt,
                }
                status.update(
                    label="Research report ready — approval required",
                    state="complete",
                )
            else:
                _save_result(snapshot.values or {}, project["id"])
                status.update(label="Research run complete", state="complete")
    except EVALUATION_ERRORS as exc:
        st.error(f"Research run failed: {_safe_error_message(exc)}")


def _progress_label(node: str) -> str:
    labels = {
        "planning": "Planning the investigation…",
        "agent": "Reviewing the research plan…",
        "tools": "Gathering and organizing evidence…",
        "evaluation": "Assessing evidence coverage…",
        "more_research": "Following up on evidence gaps…",
        "report": "Writing your cited report…",
        "human_review": "Waiting for your approval…",
    }
    return labels.get(node, f"Running {node.replace('_', ' ')}…")


def _approval_panel() -> None:
    pending = st.session_state.pending_approval
    if not pending:
        return
    payload = pending["payload"]
    st.warning(
        f"**Approval required:** {payload.get('action', 'External action')}\n\n"
        f"{payload.get('consequence', '')}"
    )
    arguments = payload.get("arguments", {})
    st.write(f"Recipient: `{arguments.get('recipient', 'not specified')}`")
    st.write(f"Report: `{arguments.get('report_path', 'not specified')}`")
    st.caption("No message is sent until you explicitly approve it.")
    approve_col, reject_col, modify_col = st.columns(3)
    if approve_col.button(
        "Approve and send", type="primary", use_container_width=True
    ):
        _resume_approval({"decision": "approve"})
    if reject_col.button("Reject", use_container_width=True):
        _resume_approval({"decision": "reject"})
    with modify_col:
        with st.popover("Change recipient", use_container_width=True):
            recipient = st.text_input(
                "New recipient",
                value=str(arguments.get("recipient", "")),
                key="modified_recipient",
            )
            if st.button("Approve with change", key="approve_modified"):
                _resume_approval(
                    {
                        "decision": "modify",
                        "arguments": {"recipient": recipient},
                    }
                )


def _resume_approval(answer: dict[str, Any]) -> None:
    pending = st.session_state.pending_approval
    try:
        result = pending["application"].invoke(
            Command(resume=answer), config=pending["config"]
        )
        _save_result(result, pending["project_id"])
    except EVALUATION_ERRORS as exc:
        st.error(f"Could not resume the approved action: {_safe_error_message(exc)}")
    else:
        st.session_state.pending_approval = None
        st.rerun()


def _save_result(result: dict[str, Any], project_id: str) -> None:
    st.session_state.latest_result = result
    st.session_state.latest_project_id = project_id


def _show_result(result: dict[str, Any], project_id: str | None) -> None:
    st.divider()
    st.subheader("Research output")
    if result.get("status") == "cancelled":
        st.info("The external action was rejected. No email was sent.")
    elif result.get("status") == "completed":
        st.success("Research report generated.")
    if result.get("evaluation"):
        st.info(result["evaluation"].get("summary", "Evidence review complete."))

    summary, sources_tab, activity_tab, report_tab = st.tabs(
        ["Overview", "Sources", "Research activity", "Report"]
    )
    with summary:
        st.markdown("**Research plan**")
        st.write(result.get("research_plan") or "No plan was recorded.")
        evaluation = result.get("evaluation", {})
        gaps = evaluation.get("missing_questions", [])
        if gaps:
            st.markdown("**Evidence gaps noted**")
            for gap in gaps:
                st.markdown(f"- {gap}")
    with sources_tab:
        sources = result.get("sources", [])
        if not sources:
            st.info("No sources were collected for this run.")
        for index, source in enumerate(sources, start=1):
            title = str(source.get("title") or source.get("url") or f"Source {index}")
            with st.expander(f"[{index}] {title}"):
                st.caption(
                    f"{source.get('source_type', 'Source')} · "
                    f"{source.get('publication_date') or source.get('published_date') or 'Date unavailable'}"
                )
                url = str(source.get("url", ""))
                if urlparse(url).scheme in {"http", "https"}:
                    st.link_button("Open source", url)
                excerpt = source.get("abstract") or source.get("content")
                if excerpt:
                    st.write(str(excerpt)[:1800])
    with activity_tab:
        for action in result.get("tool_history", []):
            with st.expander(str(action.get("tool", "Research action"))):
                st.json(action.get("arguments", {}))
                st.write(str(action.get("result", ""))[:1800])
    with report_tab:
        _report_downloads(result, project_id)


def _report_downloads(result: dict[str, Any], project_id: str | None) -> None:
    markdown = result.get("report_markdown")
    report_path = result.get("report_path")
    if markdown:
        st.download_button(
            "Download report as Markdown",
            data=markdown,
            file_name="research_report.md",
            mime="text/markdown",
        )
    if report_path:
        safe_path = _safe_report_path(report_path)
        if safe_path and safe_path.is_file():
            st.download_button(
                "Download report as PDF",
                data=safe_path.read_bytes(),
                file_name="research_report.pdf",
                mime="application/pdf",
            )
        else:
            st.warning("The generated PDF is not available at its managed path.")
    elif project_id:
        st.info("A report will be available here after research finishes.")
    if markdown:
        st.markdown(markdown)


def _library() -> None:
    st.title("Project library")
    st.caption("Browse saved investigations, sources, findings, and reports.")
    projects = database.list_projects()
    if not projects:
        st.info("No research projects yet. Start one from the workspace.")
        return
    selected = st.selectbox(
        "Choose a project",
        projects,
        format_func=lambda item: (
            f"{item['title']} · {item['status'].replace('_', ' ').title()} · "
            f"{item['id'][:8]}"
        ),
    )
    project = database.get_project(selected["id"])
    if project is None:
        st.error("This project is no longer available.")
        return
    st.subheader(project["title"])
    st.write(project["objective"])
    stats = st.columns(3)
    stats[0].metric("Status", _status_label(project["status"]))
    stats[1].metric("Sources", len(project["sources"]))
    stats[2].metric("Saved reports", len(project["reports"]))
    if project["status"] == "needs_review":
        _restore_pending_approval(project["id"])
    st.markdown("### Sources")
    if not project["sources"]:
        st.caption("No sources saved.")
    for source in project["sources"]:
        with st.expander(source["title"]):
            if urlparse(source["url"]).scheme in {"http", "https"}:
                st.link_button("Open source", source["url"])
            metadata = json.loads(source["metadata_json"])
            excerpt = metadata.get("abstract") or metadata.get("content")
            if excerpt:
                st.write(str(excerpt)[:1800])
    st.markdown("### Retrieved evidence")
    if project["evidence"]:
        for item in project["evidence"]:
            status = item["verification_status"]
            status_label = {
                "unverified": "Retrieved only — unverified",
                "verbatim_match": (
                    "Exact passage found — semantic support not verified"
                ),
                "not_found": "Passage not found verbatim",
            }.get(status, status)
            st.caption(
                f"{item['evidence_type'].replace('_', ' ').title()} · {status_label}"
            )
            st.write(item["content"][:1200])
            if item.get("source_url"):
                st.caption(item["source_url"])
    else:
        st.caption("No retrieved evidence excerpts saved.")
    st.markdown("### Findings")
    if project["findings"]:
        for finding in project["findings"]:
            st.markdown(f"- {finding['finding']}")
            st.caption(
                "Status: "
                + str(finding.get("verification_status", "unverified")).replace(
                    "_", " "
                )
            )
    else:
        st.caption("No findings saved.")
    st.markdown("### Reports")
    for report in project["reports"]:
        markdown_path = _safe_report_path(report["path"])
        if markdown_path and markdown_path.is_file():
            markdown_col, pdf_col = st.columns(2)
            markdown_col.download_button(
                f"Download v{report['version']} (Markdown)",
                data=markdown_path.read_bytes(),
                file_name=f"research_report_v{report['version']}.md",
                mime="text/markdown",
                key=f"report-md-{report['id']}",
            )
            pdf_path = _safe_report_path(str(markdown_path.with_suffix(".pdf")))
            if pdf_path and pdf_path.is_file():
                pdf_col.download_button(
                    f"Download v{report['version']} (PDF)",
                    data=pdf_path.read_bytes(),
                    file_name=f"research_report_v{report['version']}.pdf",
                    mime="application/pdf",
                    key=f"report-pdf-{report['id']}",
                )


def _restore_pending_approval(project_id: str) -> None:
    pending = st.session_state.pending_approval
    if pending and pending["project_id"] == project_id:
        _approval_panel()
        return
    try:
        application = build_graph()
        config = {
            "configurable": {"thread_id": project_id},
            "recursion_limit": 120,
        }
        snapshot = application.get_state(config)
    except EVALUATION_ERRORS as exc:
        st.error(f"Could not load the saved approval: {_safe_error_message(exc)}")
        return
    if "human_review" not in snapshot.next:
        st.warning("Project status requires review, but no approval checkpoint was found.")
        return
    interrupt = snapshot.tasks[0].interrupts[0].value
    st.session_state.pending_approval = {
        "application": application,
        "config": config,
        "project_id": project_id,
        "payload": interrupt,
    }
    _approval_panel()


def _safe_report_path(path: str) -> Path | None:
    candidate = Path(path).resolve()
    try:
        candidate.relative_to(REPORTS_DIR.resolve())
    except ValueError:
        return None
    return candidate


def _status_label(status: str | None) -> str:
    return {
        "completed": "Complete",
        "cancelled": "Cancelled",
        "needs_review": "Review",
        "in_progress": "Active",
    }.get(status, "Ready")


def _about() -> None:
    st.title("About Research Studio")
    st.write(
        "Research Studio combines a LangGraph research workflow with web and "
        "academic discovery, evidence assessment, persistent local project history, "
        "and downloadable cited reports."
    )
    st.markdown(
        """
        - **Evidence first:** source metadata and research activity remain visible.
        - **Local memory:** projects and source records are stored in SQLite.
        - **Controlled actions:** email delivery pauses for explicit approval.
        - **Bounded runs:** research loops and model calls have configured limits.
        """
    )
    st.info("Run the live scenarios from PowerShell with `python -m src.evaluation.evaluator`.")


if __name__ == "__main__":
    main()
