# Session 06 — Research Answers

## 1. Framework comparison

The comparison reflects each framework's official documentation accessed on 4 December 2026. “Learning curve” is a qualitative assessment of the documented abstractions, not a benchmark.

| Dimension | LangGraph | CrewAI | AutoGen AgentChat | OpenAI Agents SDK |
|---|---|---|---|---|
| State | Explicit graph state shared across nodes; reducers and checkpointers control updates and persistence. | State is expressed through agent/Task/Crew outputs, memory, and (where used) Flow state; less centered on one universal graph-state object. | Stateful agents exchange messages; teams coordinate shared conversation context and can save/load team state. | Agent run context and Sessions retain conversation history; it does not require a separate explicit graph state model. |
| Tools | LangChain tools or regular functions can be called from graph nodes; routing is user-defined. | Tools are attached to agents and can support task execution and delegation. | Functions can be supplied as tools to `AssistantAgent`; tool calls and results are part of AgentChat messages. | Function tools, hosted tools, and MCP tools are available through the agent runtime. |
| Multi-agent | Build explicit supervisor, handoff, or subgraph workflows using graph nodes and edges. | A core abstraction: role-based agents collaborate in a Crew with sequential or hierarchical processes. | Teams provide patterns such as RoundRobin, Selector, Swarm, and Magentic-One. | Agents can be handed off to, or exposed as tools to, other agents; orchestration uses a small set of primitives. |
| Human-in-the-loop | Dynamic `interrupt()` pauses a checkpointed graph and resumes with `Command`; state can be inspected or edited. | Human input can be requested during tasks; the exact approval flow is application/task configuration. | `UserProxyAgent` can request feedback during team execution; the documented blocking interaction is intended for short immediate input. | Provides human-in-the-loop mechanisms; applications decide where user input/approval belongs in the run. |
| Learning curve | Moderate to steep: explicit state, nodes, reducers, routing, and checkpoint semantics give fine control. | Moderate: role/task/crew concepts are approachable, with added configuration for hierarchical flows and memory. | Moderate: AgentChat is approachable, but team presets, message/state control, and the Core API add concepts. | Relatively gentle for basic agents; more involved when adding handoffs, sessions, guardrails, and custom orchestration. |

**Selection note:** LangGraph fits this project because its explicit control flow, state, checkpointing, and interrupt behavior are direct requirements. CrewAI is convenient for role/task-oriented teams; AutoGen offers configurable conversational teams; the OpenAI Agents SDK emphasizes a lightweight agent runtime and handoffs.

## 2. ReAct

* The ReAct paper studies how language models can combine reasoning traces with actions instead of treating reasoning and acting as separate processes.
* Its prompting pattern alternates between a short reasoning step, an action, and the observation returned by the environment or tool.
* Reasoning helps the model plan, track what it knows, update its approach, and respond to unexpected results.
* Actions let the model query external sources or interact with an environment, grounding later reasoning in observations.
* The authors evaluate ReAct on question answering, fact verification, and interactive decision-making tasks.
* Their results show that interleaving can improve task performance and make model behavior more interpretable in the evaluated settings.

**Relationship:** reasoning guides which action to take and how to interpret its result; the resulting observation then updates the next reasoning step. Neither is sufficient alone: reasoning without evidence can hallucinate, while acting without a plan can be inefficient or misdirected. The paper's “reasoning traces” explain its method; this application reports concise decisions and tool traces rather than exposing private chain-of-thought.

## 3. Model Context Protocol (MCP)

MCP is an open protocol for connecting AI applications to external tools, data, and reusable prompts. Its client/server architecture separates the application (host) from providers: an AI host creates MCP clients, and each client connects to a server. MCP standardizes capability discovery and exchanges using JSON-RPC, while transports such as local stdio or remote Streamable HTTP carry the messages. Servers can expose tools, resources, and prompts.

This changes distribution: instead of implementing every integration inside every AI application, a provider can expose a capability once through an MCP server, and compatible clients can discover and use it. MCP standardizes the connection, not the model's reasoning or the host's security policy; each application still decides which servers to trust and which actions require approval.

**Example:** a researcher runs a local academic-search MCP server. A desktop AI host connects to it and asks for its available tools. The server advertises `search_papers(query)`. When the user asks about GraphRAG, the model selects the tool, the client sends a `tools/call` request, and the server returns paper metadata. The host can then show the results or provide them to the model. The same server can work in another MCP-compatible host without that host reimplementing the academic API adapter.

```text
AI host -> MCP client: tools/list
MCP server -> client: search_papers(query: string)
AI host -> client -> server: tools/call(search_papers, {"query": "GraphRAG"})
MCP server -> client -> host: paper metadata and source URLs
```

## 4. Python execution security

**Production risk:** exposing `exec(code)` to an autonomous agent lets model-generated or prompt-injected code execute with the application's operating-system permissions. A malicious instruction embedded in a document could cause the agent to read `.env`, research files, or credentials, make network requests, or modify files. Python's `exec` executes arbitrary code; hiding built-ins or filtering a few strings is not a security sandbox.

**Mitigations:** do not expose code execution unless the use case requires it. If necessary, run it in a short-lived isolated container or VM under a dedicated unprivileged identity; mount only a disposable working directory; deny network access by default; provide no API keys or host credentials; enforce CPU, memory, process, and wall-clock limits; restrict available libraries and operations; require approval for external or destructive effects; and log inputs/outputs. Validate outputs before they can trigger downstream actions. These controls reduce blast radius; prompt wording alone does not provide isolation.

## References

1. LangGraph, “Overview” and “Interrupts,” official documentation: <https://docs.langchain.com/oss/python/langgraph/overview> and <https://docs.langchain.com/oss/python/langgraph/interrupts>
2. CrewAI, “Agents” and “Crews,” official documentation: <https://docs.crewai.com/en/concepts/agents> and <https://docs.crewai.com/en/concepts/crews>
3. AutoGen, “AgentChat,” “Agents,” “Teams,” and “Human-in-the-Loop,” official documentation: <https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/index.html>
4. OpenAI, “OpenAI Agents SDK,” official documentation: <https://openai.github.io/openai-agents-python/>
5. Yao, S. et al. (2022; revised 2023). “ReAct: Synergizing Reasoning and Acting in Language Models.” arXiv:2210.03629. <https://arxiv.org/abs/2210.03629>
6. Model Context Protocol, “What is MCP?” and “Architecture Overview,” official documentation: <https://modelcontextprotocol.io/introduction> and <https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture.md>
7. Python Software Foundation, “Built-in Functions: `exec`,” Python documentation: <https://docs.python.org/3/library/functions.html#exec>
8. OWASP GenAI Security Project, “LLM06:2025 Excessive Agency”: <https://genai.owasp.org/llmrisk/llm062025-excessive-agency/>
