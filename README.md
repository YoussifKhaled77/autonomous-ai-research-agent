# Autonomous AI Research Agent

An evidence-aware research assistant that plans investigations, searches the web and arXiv, analyzes public PDFs, and produces cited Markdown and PDF reports. Built with LangGraph, Groq, Tavily, Streamlit, and SQLite.

The Streamlit app provides a research workspace, saved project library, source and report downloads, and a human approval gate for email actions.

## At a glance

- **Research workflow:** plan, search, analyze evidence, evaluate gaps, and write reports.
- **Evidence handling:** retrieved excerpts remain separate from findings and are labeled unverified. A literal quotation match does not establish semantic support.
- **Durable state:** SQLite stores projects and graph checkpoints, including pending approval interrupts; ChromaDB stores local document chunks.
- **Human control:** email delivery is a consequential action that requires explicit approval.
- **Bounded execution:** configurable limits cap research time, sources, downloads, tool calls, and model output.

## How it works

```mermaid
flowchart TD
    START --> planning --> agent
    agent -->|tool call| tools --> agent
    agent -->|no tool call| evaluation
    evaluation -->|gaps remain and budget allows| more_research --> agent
    evaluation -->|sufficient or limit reached| report
    report -->|ordinary report| END
    report -->|user requested email| agent
    agent -->|email request| human_review
    human_review -->|approved| agent
    human_review -->|rejected| END
```

The agent can use web and academic search, PDF download and extraction, citation checks, source analysis, project history, semantic document retrieval, and report tools. Research stops when the evidence is sufficient or a configured budget is reached.

## Technology

| Area | Components |
| --- | --- |
| Agent workflow | LangGraph, LangChain, Groq `ChatGroq` |
| Discovery | Tavily web search, arXiv |
| Documents | PyMuPDF, ChromaDB, local MiniLM embeddings |
| Persistence | SQLite project memory and `SqliteSaver` checkpoints |
| Interfaces and reports | Streamlit, Rich CLI, ReportLab |

## Quick start

### Requirements

- Python 3.11 or newer
- Groq API key and a model available to your account
- Tavily API key

### Install

In Windows PowerShell, from the repository directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `GROQ_API_KEY`, `GROQ_MODEL`, and `TAVILY_API_KEY`. Keep credentials in `.env`; do not commit that file. Groq model availability is validated by an actual model request.

### Start the app

```powershell
python -m streamlit run streamlit_app.py
```

To use the terminal interface instead:

```powershell
python main.py
```

Research reports are saved under `reports/<project-id>/`. Downloaded papers are kept under `documents/<project-id>/papers/`. The first PDF indexing operation may download the local embedding model.

## Persistence and evidence

Project records, findings, retrieved evidence, and LangGraph checkpoints persist in SQLite. Pending email approvals can be recovered from the project library after restarting Streamlit. The CLI can restore a project's saved sources, findings, and evidence into a new graph run.

Retrieved excerpts are stored as **unverified evidence**, not as research findings. Evidence records distinguish retrieved text from a citation passage that was found verbatim. `verbatim_match` only confirms a literal match; it does not claim that the passage supports a research claim.

The checkpoint database is `research_checkpoints.sqlite3`; project memory is stored in `research_memory.sqlite3`. Both are local application data and are excluded from Git.

## Evaluation

Latest live run: **5/5 scenarios passed**.

| Scenario | Result | Sources |
| --- | --- | ---: |
| `basic-rag` | Passed | 8 |
| `compare-rag` | Passed | 6 |
| `agent-limitations` | Passed | 3 |
| `unsupported-superiority` | Passed | 3 |
| `email-approval` | Passed | 6 |

The compact, shareable results are in [`evaluation_summary.json`](./evaluation_summary.json). Running the evaluator makes live Groq and Tavily requests, may use API quota, and writes detailed tool arguments and retrieved text to the local `evaluation_results.jsonl`. That detailed log is intentionally excluded from Git.

To run the checks yourself:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python -m src.evaluation.evaluator
```

If credentials are missing, scenarios are recorded as blocked, not successful. The email evaluation stops at the approval interrupt; it does not send an email.

## Configuration

Research budgets can be adjusted in `.env`:

| Variable | Purpose |
| --- | --- |
| `MAX_RESEARCH_ITERATIONS` | Additional research cycles |
| `MAX_RESEARCH_SOURCES` | Source limit |
| `MAX_RESEARCH_DOWNLOADS` | PDF download limit |
| `MAX_RESEARCH_TOOL_CALLS` | Tool-call limit |
| `MAX_RESEARCH_SECONDS` | Per-run time limit |
| `MAX_GROQ_TOKENS_PER_CALL` | Model output limit |

Per-run safety ceilings are two additional cycles, eight sources, two PDF downloads, six tool calls, and 512 model-output tokens. These limits can also help fit lower Groq TPM tiers.

Optional SMTP settings (`SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, and `SMTP_FROM`) are used only for an explicitly approved email action.

## Security

- No arbitrary Python or shell execution tool is exposed.
- Public PDF downloads reject private/local addresses, unsafe URLs, unsafe project IDs, non-public redirects, and files over 50 MiB.
- Local document and report paths are constrained to managed directories.
- Network operations use timeouts and bounded retries where supported.
- Sources retain their original URLs; literal citation matching is not treated as semantic proof.
- Email delivery is separate from email preparation and requires an approval interrupt.

## Project files

- [`streamlit_app.py`](./streamlit_app.py) — Streamlit interface
- [`main.py`](./main.py) — terminal interface
- [`src/agent/`](./src/agent/) — LangGraph workflow and state
- [`src/tools/`](./src/tools/) — research and report tools
- [`src/memory/`](./src/memory/) — SQLite and vector persistence
- [`tests/`](./tests/) — automated tests
- [`reports/architecture.mmd`](./reports/architecture.mmd) — workflow diagram
- [`reports/project_overview.pdf`](./reports/project_overview.pdf) — project overview
