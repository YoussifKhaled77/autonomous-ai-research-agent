"""Research outline and local Markdown/PDF report generation."""

import json
import re
import uuid
from pathlib import Path

from langchain_core.tools import tool
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)
from xml.sax.saxutils import escape

from src.config import ROOT_DIR
from src.memory.database import save_report

REPORTS_DIR = ROOT_DIR / "reports"


@tool
def create_research_outline(objective: str, evidence_summary: str) -> str:
    """Create an evidence-led outline for a research report.

    Use after collecting sources to organize the report around the actual
    objective and evidence. Inputs are the objective and a concise summary of
    collected evidence. Returns JSON with recommended report sections and
    questions to answer. This is an outline only; it does not assert findings or
    create a report file.
    """
    if not objective.strip():
        raise ValueError("Research objective cannot be empty.")
    sections = [
        "Executive summary",
        "Research objectives and scope",
        "Methodology and source selection",
        "Background",
        "Findings by research question",
        "Comparison of approaches",
        "Conflicting evidence and limitations",
        "Research gaps",
        "Conclusions",
        "References",
    ]
    return json.dumps(
        {
            "objective": objective.strip(),
            "sections": sections,
            "evidence_summary": evidence_summary[:12000],
            "instruction": "Do not state claims unsupported by the collected evidence.",
        },
        ensure_ascii=False,
    )


def write_report(project_id: str, title: str, markdown: str) -> dict[str, str]:
    """Write a Markdown report and a linked-reference PDF inside reports/."""
    project_uuid = uuid.UUID(project_id)
    if not title.strip() or not markdown.strip():
        raise ValueError("Report title and content cannot be empty.")
    project_dir = (REPORTS_DIR / str(project_uuid)).resolve()
    project_dir.mkdir(parents=True, exist_ok=True)
    if not project_dir.is_relative_to(REPORTS_DIR.resolve()):
        raise ValueError("Resolved report path is outside reports/.")

    markdown_path = project_dir / "research_report.md"
    pdf_path = project_dir / "research_report.pdf"
    markdown_path.write_text(markdown, encoding="utf-8")
    _write_pdf(pdf_path, title.strip(), markdown)
    save_report(project_id, str(markdown_path))
    return {"markdown": str(markdown_path), "pdf": str(pdf_path)}


def _write_pdf(path: Path, title: str, markdown: str) -> None:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ResearchTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#183153"),
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ResearchBody",
            parent=styles["BodyText"],
            leading=13,
            spaceAfter=6,
        )
    )
    story = [Paragraph(escape(title), styles["ResearchTitle"])]
    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped:
            story.append(Spacer(1, 3 * mm))
        elif stripped.startswith("#"):
            heading = stripped.lstrip("# ").strip()
            style = (
                styles["Heading1"]
                if stripped.startswith("# ") or stripped == "#"
                else styles["Heading2"]
            )
            story.append(Paragraph(escape(heading), style))
        else:
            story.append(Paragraph(_format_markdown_line(stripped), styles["ResearchBody"]))
    document = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=title,
        author="Autonomous AI Research Agent",
    )
    document.build(story)


def _format_markdown_line(text: str) -> str:
    escaped = escape(text)
    return re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
        r'<link href="\2" color="blue">\1</link>',
        escaped,
    )


@tool
def prepare_report_email(recipient: str, report_path: str) -> str:
    """Prepare a report-email request without sending it.

    Use only when the user explicitly asks to email a generated report. The
    graph routes this request to a human approval interrupt before delivery.
    Inputs are the intended recipient and a report path within this project's
    reports directory. Returns the proposed action and consequences. This tool
    never sends email; delivery happens only after explicit human approval and
    requires SMTP settings. Invalid recipients or paths raise an error.
    """
    if not _is_email(recipient):
        raise ValueError("recipient must be a valid email address.")
    path = Path(report_path).expanduser().resolve()
    if not path.is_relative_to(REPORTS_DIR.resolve()) or not path.is_file():
        raise ValueError("report_path must point to an existing file in reports/.")
    return json.dumps(
        {
            "action": "email_report",
            "recipient": recipient.strip(),
            "report_path": str(path),
            "consequence": "The report will be sent to the specified external address.",
            "sent": False,
        }
    )


def deliver_report_email(recipient: str, report_path: str) -> str:
    """Send an approved report using explicitly configured SMTP credentials."""
    import os
    import smtplib
    from email.message import EmailMessage

    import ssl

    if not _is_email(recipient):
        raise ValueError("recipient must be a valid email address.")
    path = Path(report_path).expanduser().resolve()
    if not path.is_relative_to(REPORTS_DIR.resolve()) or not path.is_file():
        raise ValueError("report_path must point to an existing file in reports/.")
    host = os.getenv("SMTP_HOST", "").strip()
    username = os.getenv("SMTP_USERNAME", "").strip()
    password = os.getenv("SMTP_PASSWORD", "")
    sender = os.getenv("SMTP_FROM", "").strip()
    port_text = os.getenv("SMTP_PORT", "465").strip()
    if not all((host, username, password, sender)):
        raise ValueError(
            "SMTP_HOST, SMTP_USERNAME, SMTP_PASSWORD, and SMTP_FROM must be configured."
        )
    if not _is_email(sender):
        raise ValueError("SMTP_FROM must be a valid email address.")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise ValueError("SMTP_PORT must be an integer.") from exc

    message = EmailMessage()
    message["Subject"] = f"Research report: {path.stem}"
    message["From"] = sender
    message["To"] = recipient.strip()
    message.set_content("The requested research report is attached.")
    subtype = "pdf" if path.suffix.lower() == ".pdf" else "markdown"
    maintype = "application" if subtype == "pdf" else "text"
    message.add_attachment(
        path.read_bytes(),
        maintype=maintype,
        subtype=subtype,
        filename=path.name,
    )
    if port == 465:
        with smtplib.SMTP_SSL(
            host, port, timeout=20, context=ssl.create_default_context()
        ) as server:
            server.login(username, password)
            server.send_message(message)
    else:
        with smtplib.SMTP(host, port, timeout=20) as server:
            server.starttls(context=ssl.create_default_context())
            server.login(username, password)
            server.send_message(message)
    return f"Report sent to {recipient.strip()}."


def _is_email(value: str) -> bool:
    return bool(value and "\r" not in value and "\n" not in value and re.fullmatch(
        r"[^@\s]+@[^@\s]+\.[^@\s]+", value.strip()
    ))
