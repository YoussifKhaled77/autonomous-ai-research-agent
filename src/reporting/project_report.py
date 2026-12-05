"""Generate a concise PDF and Mermaid export from the compiled application graph."""

import json
import math
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from langgraph.checkpoint.memory import MemorySaver
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Flowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer

from src.agent.graph import build_graph
from src.config import ROOT_DIR

REPORTS_DIR = ROOT_DIR / "reports"


class GraphDiagram(Flowable):
    """Draw actual compiled graph nodes and edges as a compact vector diagram."""

    def __init__(self, nodes: list[str], edges: list[tuple[str, str]]) -> None:
        super().__init__()
        self.nodes = nodes
        self.edges = edges
        self.height = 410

    def wrap(self, available_width: float, available_height: float) -> tuple[float, float]:
        self.width = available_width
        return available_width, self.height

    def draw(self) -> None:
        width, height = self.width, self.height
        centers = {
            "__start__": (width * 0.50, height - 23),
            "planning": (width * 0.50, height - 78),
            "agent": (width * 0.50, height - 140),
            "tools": (width * 0.19, height - 205),
            "evaluation": (width * 0.50, height - 205),
            "human_review": (width * 0.81, height - 205),
            "more_research": (width * 0.25, height - 305),
            "report": (width * 0.61, height - 305),
            "__end__": (width * 0.50, 23),
        }
        node_width = min(122, width * 0.25)
        node_height = 30
        edge_pairs = {(source, target) for source, target in self.edges}
        for source, target in self.edges:
            if source not in centers or target not in centers:
                continue
            reciprocal = (target, source) in edge_pairs
            label = _edge_label(source, target)
            self._draw_arrow(
                centers[source],
                centers[target],
                node_width,
                node_height,
                label,
                offset=16 if reciprocal and source < target else -16 if reciprocal else 0,
            )
        for name in self.nodes:
            if name not in centers:
                continue
            x, y = centers[name]
            if name == "human_review":
                fill = colors.HexColor("#FFF0D8")
                stroke = colors.HexColor("#B86100")
            elif name == "agent":
                fill = colors.HexColor("#E5F0FF")
                stroke = colors.HexColor("#2357A5")
            else:
                fill = colors.HexColor("#F2F0FF")
                stroke = colors.HexColor("#60558D")
            self.canv.setFillColor(fill)
            self.canv.setStrokeColor(stroke)
            self.canv.roundRect(
                x - node_width / 2,
                y - node_height / 2,
                node_width,
                node_height,
                5,
                stroke=1,
                fill=1,
            )
            self.canv.setFillColor(colors.HexColor("#20242B"))
            self.canv.setFont("Helvetica-Bold", 8)
            self.canv.drawCentredString(x, y - 3, _display_node(name))

    def _draw_arrow(
        self,
        start_center: tuple[float, float],
        end_center: tuple[float, float],
        node_width: float,
        node_height: float,
        label: str,
        offset: float,
    ) -> None:
        sx, sy = start_center
        ex, ey = end_center
        dx, dy = ex - sx, ey - sy
        distance = math.hypot(dx, dy) or 1
        ux, uy = dx / distance, dy / distance
        start_border = (
            min(node_width / 2, abs(node_height / 2 * ux / uy))
            if abs(ux) < abs(uy)
            else min(node_height / 2, abs(node_width / 2 * uy / ux))
        )
        end_border = start_border
        start_x, start_y = sx + ux * start_border, sy + uy * start_border
        end_x, end_y = ex - ux * end_border, ey - uy * end_border
        px, py = -uy, ux
        control_1 = (
            (start_x + end_x) / 2 + px * offset,
            (start_y + end_y) / 2 + py * offset,
        )
        control_2 = (
            (start_x + end_x) / 2 + px * offset,
            (start_y + end_y) / 2 + py * offset,
        )
        self.canv.setStrokeColor(colors.HexColor("#58677A"))
        path = self.canv.beginPath()
        path.moveTo(start_x, start_y)
        path.curveTo(
            control_1[0],
            control_1[1],
            control_2[0],
            control_2[1],
            end_x,
            end_y,
        )
        self.canv.drawPath(path, stroke=1, fill=0)
        angle = math.atan2(end_y - control_2[1], end_x - control_2[0])
        arrow_length = 5
        left = (
            end_x - arrow_length * math.cos(angle - 0.45),
            end_y - arrow_length * math.sin(angle - 0.45),
        )
        right = (
            end_x - arrow_length * math.cos(angle + 0.45),
            end_y - arrow_length * math.sin(angle + 0.45),
        )
        arrow = self.canv.beginPath()
        arrow.moveTo(end_x, end_y)
        arrow.lineTo(*left)
        arrow.lineTo(*right)
        arrow.close()
        self.canv.setFillColor(colors.HexColor("#58677A"))
        self.canv.drawPath(arrow, stroke=0, fill=1)
        if label:
            self.canv.setFillColor(colors.HexColor("#445164"))
            self.canv.setFont("Helvetica", 6.5)
            self.canv.drawCentredString(
                (start_x + end_x) / 2 + px * (offset + 7),
                (start_y + end_y) / 2 + py * (offset + 7),
                label,
            )


def generate_project_overview(output_path: Path | None = None) -> Path:
    """Export actual graph Mermaid and generate the two-page project PDF."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    graph = build_graph(model=object(), checkpointer=MemorySaver()).get_graph()
    mermaid_path = REPORTS_DIR / "architecture.mmd"
    mermaid_path.write_text(graph.draw_mermaid(), encoding="utf-8")
    destination = output_path or REPORTS_DIR / "project_overview.pdf"

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ProjectTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#183153"),
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ProjectBody",
            parent=styles["BodyText"],
            fontSize=9,
            leading=12,
            spaceAfter=7,
        )
    )
    story: list[Any] = [
        Paragraph("Autonomous AI Research Agent", styles["ProjectTitle"]),
        Paragraph("Project overview · Session 06", styles["Heading2"]),
        Paragraph(
            "A terminal research assistant that autonomously plans investigations, "
            "uses web and academic search, reads public PDFs, compares source-backed "
            "evidence, and produces cited Markdown and PDF reports.",
            styles["ProjectBody"],
        ),
        Paragraph("Technology stack", styles["Heading2"]),
        Paragraph(
            "Python · LangGraph · LangChain · Groq · Tavily · arXiv · PyMuPDF · "
            "HuggingFace MiniLM embeddings · ChromaDB · SQLite · ReportLab · Rich",
            styles["ProjectBody"],
        ),
        Paragraph("Workflow and safeguards", styles["Heading2"]),
        Paragraph(
            "The compiled graph plans, selects tools, evaluates evidence, loops for "
            "missing coverage within explicit budgets, and generates a report. "
            "Search activity stays autonomous. Email is only prepared after a report "
            "exists, then pauses at a checkpoint; approval is required before SMTP "
            "delivery, and rejection executes no send.",
            styles["ProjectBody"],
        ),
        Paragraph("Tool capabilities", styles["Heading2"]),
        Paragraph(
            "Tavily web search and arXiv discovery find sources; PDF tools download "
            "and extract pages; evidence tools check quoted passages and compare "
            "sources; project and Chroma tools save/retrieve prior research; the "
            "report workflow writes Markdown and linked-reference PDF files.",
            styles["ProjectBody"],
        ),
        Paragraph("Example approval trace", styles["Heading2"]),
        Paragraph(
            "Unit-tested trace: agent prepares an email request → graph pauses at "
            "human_review → rejection produces no delivery; the approval test uses "
            "a mocked email sender and verifies delivery occurs only after approval.",
            styles["ProjectBody"],
        ),
        Paragraph("Persistent memory", styles["Heading2"]),
        Paragraph(
            "SQLite stores projects, sources, findings, and report history across "
            "restarts. Retrieved excerpts remain separately labeled as unverified "
            "evidence; exact passage matches do not establish semantic support. "
            "ChromaDB stores local document chunks and page/source metadata using "
            "local embeddings. SQLite-backed LangGraph checkpoints preserve workflow "
            "state, including approval interrupts, across restarts.",
            styles["ProjectBody"],
        ),
        Paragraph("Evaluation", styles["Heading2"]),
        Paragraph(_evaluation_summary(), styles["ProjectBody"]),
        PageBreak(),
        Paragraph("Compiled LangGraph Workflow", styles["Heading1"]),
        Paragraph(
            "This vector diagram is built from the nodes and edges returned by "
            "app.get_graph(). The Mermaid source is saved alongside this PDF.",
            styles["ProjectBody"],
        ),
        Spacer(1, 4 * mm),
        GraphDiagram(
            nodes=list(graph.nodes.keys()),
            edges=[(edge.source, edge.target) for edge in graph.edges],
        ),
    ]
    document = SimpleDocTemplate(
        str(destination),
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="Autonomous AI Research Agent — Project Overview",
        author="Autonomous AI Research Agent",
    )
    document.build(story)
    return destination


def _evaluation_summary() -> str:
    path = ROOT_DIR / "evaluation_results.jsonl"
    if not path.exists():
        return "Live query evaluations have not yet been run."
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        return "No evaluation scenarios are recorded."
    completed = sum(record.get("success", False) for record in records)
    statuses = ", ".join(
        f"{record.get('scenario_id')}: {record.get('status')}" for record in records
    )
    return (
        f"{completed}/{len(records)} scenario(s) passed. Recorded results: "
        f"{escape(statuses)}. See evaluation_results.jsonl for actual traces."
    )


def _display_node(name: str) -> str:
    return {"__start__": "START", "__end__": "END"}.get(name, name.replace("_", " "))


def _edge_label(source: str, target: str) -> str:
    return {
        ("agent", "tools"): "tool call",
        ("agent", "evaluation"): "done",
        ("agent", "human_review"): "email",
        ("evaluation", "more_research"): "gaps",
        ("evaluation", "report"): "ready/limit",
        ("human_review", "agent"): "approved",
        ("human_review", "__end__"): "rejected",
        ("report", "agent"): "delivery requested",
        ("report", "__end__"): "finished",
        ("agent", "__end__"): "finished",
    }.get((source, target), "")


if __name__ == "__main__":
    print(generate_project_overview())
