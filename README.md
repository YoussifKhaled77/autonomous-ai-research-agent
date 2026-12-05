# Autonomous AI Research Agent

A terminal-based research assistant that plans investigations, selects research tools, searches the web and arXiv, reads public PDFs, checks source passages, compares evidence, and creates cited Markdown/PDF reports. LangGraph manages the research loop, checkpoints, and a real approval interrupt before external email delivery.

## Architecture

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

The source of the compiled graph is exportable to `reports/architecture.mmd` using `app.get_graph().draw_mermaid()`. The graph's actual nodes are `planning`, `agent`, `tools`, `evaluation`, `more_research`, `report`, and `human_review`. Its typed state tracks messages, the objective and plan, source records, findings, tool history, iteration and execution limits, report paths, approval, and status.

The model autonomously chooses among web search, academic search, PDF download/read, citation/source analysis, project history, semantic document retrieval, and report-outline tools. Search results and metadata are saved to SQLite. PDFs may be indexed in persistent ChromaDB with local MiniLM embeddings. Evaluation can loop back for further research, bounded by configurable limits.

Ordinary research does not pause. If the user asks for an email, the model can prepare the request only after a report exists. The graph interrupts with the recipient, report path, and consequence; SMTP delivery runs only after explicit approval. Rejection performs no delivery. SMTP credentials are optional and used only for the approved operation.

## Technology

- Python 3.11+
- LangGraph, LangChain, and Groq (`ChatGroq`)
- Tavily web search and arXiv paper discovery
- PyMuPDF PDF extraction
- Local `sentence-transformers/all-MiniLM-L6-v2` embeddings and persistent ChromaDB
- SQLite project/source/finding/report history
- ReportLab PDF reports and Rich CLI
- LangGraph `SqliteSaver` checkpoints for durable graph state and interrupt recovery

SQLite stores project records, findings, retrieved evidence, and LangGraph checkpoints across restarts. Pending email approvals can be recovered from the project library. The CLI's resume option restores saved project evidence into a fresh graph thread, while checkpoints for interrupted runs remain available in `research_checkpoints.sqlite3`.

Retrieved excerpts are stored as **unverified evidence**, not as research findings. Exact quotation matching is recorded separately as a `verbatim_match`; it does not mean the passage semantically supports a claim. Saved findings also default to unverified unless independently reviewed.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` locally. Set `GROQ_API_KEY`, a model currently enabled for your Groq account in `GROQ_MODEL`, and `TAVILY_API_KEY`. Never commit `.env`. Groq model availability is validated by an actual model request; this project does not claim a model has been verified before credentials are configured.

Optional email configuration (only needed to deliver an approved report): `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, and `SMTP_FROM`. These values remain in `.env`, not SQLite or vector metadata.

Research budgets can be adjusted with `MAX_RESEARCH_ITERATIONS`, `MAX_RESEARCH_SOURCES`, `MAX_RESEARCH_DOWNLOADS`, `MAX_RESEARCH_TOOL_CALLS`, `MAX_RESEARCH_SECONDS`, and `MAX_GROQ_TOKENS_PER_CALL`. Per-run hard ceilings are two additional research cycles, eight sources, two PDF downloads, six tool calls, and 512 tokens per Groq response; these also help fit lower Groq TPM tiers. The Groq client spaces model calls to reduce short-window rate-limit bursts. At the tool-call ceiling, the agent evaluates and reports the evidence already collected instead of failing the run.

## Run

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

Use the menu to start research, resume a saved project, view history, or exit. A resume restores stored sources and findings, then starts a new graph thread. Research outputs are saved under `reports/<project-id>/`; downloaded PDFs are confined to `documents/<project-id>/papers/`.

## Streamlit research interface

Install the pinned dependencies, then start the web app:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

The interface provides a research workspace, source and report downloads, project history, and an explicit approval panel for email delivery. Keep API keys in the ignored local `.env` file. SQLite-backed approval checkpoints can be recovered from the project library after restarting Streamlit.

To index a PDF for semantic retrieval, use the agent's `index_pdf_document` tool after downloading it. The first call may download the embedding model from Hugging Face. Indexed text and source/page metadata remain local in `chroma_db/`.

## Evaluation and tests

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python -m src.evaluation.evaluator
```

The evaluator runs the five assignment scenarios and writes actual tool arguments/results, source counts, approval outcome, errors (including nested connection causes), failed graph nodes, and timing to `evaluation_results.jsonl`. If Groq or Tavily credentials are not configured, each scenario is recorded as **blocked** instead of being reported as a successful research run. Email evaluation rejects the request after the approval interrupt, so no external message is sent.

To run the live scenarios yourself, activate the project environment, ensure `GROQ_API_KEY`, `GROQ_MODEL`, and `TAVILY_API_KEY` are set in `.env`, then run `python -m src.evaluation.evaluator`. This makes live Groq and Tavily API requests and overwrites `evaluation_results.jsonl`; it may use your API quota. Do not start a second evaluator while one is already running.

Latest live evaluation: **5/5 scenarios passed** — `basic-rag` (8 sources), `compare-rag` (6), `agent-limitations` (3), `unsupported-superiority` (3), and `email-approval` (6).

## Security notes

- No arbitrary Python or shell execution tool is exposed.
- Public PDF downloads reject non-HTTP(S), nonstandard ports, local/private DNS results, credentials in URLs, unsafe project IDs, redirects to non-public hosts, and files over 50 MiB.
- Local document/report paths are resolved and constrained to their managed directories.
- API/network operations use timeouts and bounded retries where supported.
- Sources retain original URLs; citation passage matching is explicitly not treated as semantic proof.
- High-impact email sending is separate from request preparation and gated by an interrupt.

## Project deliverables

- `research_answers.md`: Session 06 written research questions and references.
- `evaluation_results.jsonl`: honest machine-readable evaluation output.
- `reports/architecture.mmd`: Mermaid exported from the compiled LangGraph.
- `reports/project_overview.pdf`: generated concise overview, architecture diagram, and evaluation summary.
- `requirements.txt`, `.env.example`, and `.gitignore`: reproducible project setup and secret/data exclusions.
