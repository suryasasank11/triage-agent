# Harbor Triage Agent

An agentic support-ticket triage system. It reads an incoming support ticket,
classifies it, drafts a policy-grounded reply, reviews that draft against the
rules, and then **either auto-sends it or escalates it to a human** — where the
send-vs-escalate decision is made by deterministic graph logic, not the model.

**The original 12-ticket decision regression is available.** The outcome
comparison against a single-pass baseline is ready for offline review.

## Why it's built this way

The agent decides *what to say*; the graph decides *what's allowed to happen*.
Content (classification, action selection, drafting, review) comes from the LLM.
Plain Python owns the lookup budget, auto-send eligibility, and escalation.
The classification schema limits the model to the supported categories. Invalid
classifications go to human review.
Two independent safety layers: sensitive categories (refunds, billing,
health/legal) are force-escalated regardless of model confidence, and replies
are written to a local outbox — nothing is emailed.

## Architecture

    incoming ticket
          │
          ▼
      classify ──(sensitive/low confidence)──► escalate ──► human review
          │
    choose action ──(human review needed or no final reply)──► escalate
          │ final reply
       review ──(evidence gap, lookup available)──► choose action
          │
        gate ──(reply fails eligibility checks)──► escalate
          │ eligible
        send ──► outbox

Tools (`search_kb`, `get_customer_history`, `record_decision`) are exposed over
a **Model Context Protocol (MCP)** server and loaded into the graph via
`langchain-mcp-adapters`.

The model can choose `look_up_policy`, `request_missing_detail`, `draft`, or
`escalate`. It can make an initial lookup and one targeted follow-up. Customer
history is optional. The graph carries the JSON passages returned by `search_kb`
into review alongside the original ticket and draft. A review that identifies
missing evidence can trigger the follow-up while the lookup budget is available.

Automatic queueing requires a non-empty final reply that passes review with no
unsupported claims or missing evidence. Policy replies also require a retrieved
passage. A clarification can rely on the original ticket when it simply asks
for a necessary missing detail. A tool request on the last allowed turn sends the
ticket to human review.

## Stack

- LangGraph (agent graph)
- MCP Python SDK (self-written tool server, stdio transport)
- SQLite + markdown (data layer, no external services)
- Anthropic API (the model)

## Run it

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

    python scripts\seed_db.py      # build the SQLite data layer
    python scripts\verify.py       # verify the scaffold (M0)
    python scripts\test_tools.py   # round-trip test the MCP server (M1)

For the offline test suite, install `requirements-dev.txt` and run pytest.

    pip install -r requirements-dev.txt
    python -m pytest

### Human review

    python run_ticket.py T-1002

Run the same command after a restart to reopen a pending review. The runner
keeps checkpoints in `data/checkpoints.db` and displays the saved outcome for a
finished ticket. Approving submits the displayed draft. Use edit to supply a
reply when the ticket has no draft. Approval requires non-empty text.

The local outbox and audit log distinguish `human_approved` from `human_edited`
and store whether the reply was edited. Each ticket thread has one final
decision key, which prevents a replay from creating duplicate rows. Existing
triage databases get the new columns and indexes on the next decision write.

## Evaluation

Run the original 12-ticket decision regression with an Anthropic API key
configured in the environment or in `.env`.

    python -m eval.run_eval

For **T-1002**, the expected decision was to escalate the refund request for
human review. The [committed trace](eval/last_run_trace.jsonl#L2) records an
escalation, so the ticket counted as a true positive.

The original tickets and labels are frozen in `data/tickets.jsonl` and
`data/gold.jsonl`. This eval scores classification and escalation. It writes a
new trace to `eval/.runs/regression.jsonl`.

### Outcome comparison

    python -m eval.outcome_eval_live

The opt-in command compares Harbor with a baseline that drafts and decides in
one model call. Both use the same model and the same policies and tickets. The
[comparison cases](eval/outcome_cases.jsonl) are pre-labeled and cover routine,
sensitive, mixed-intent, missing-information, and policy lookup failure cases.
Scripted human decisions exercise the approval path. Each run seeds disposable
SQLite databases and uses them for all MCP reads and writes. Both eval commands
work without manually seeding a database.

The comparison reads the outbox and audit log. A separate model scores stored
automatic replies against the case rubrics and policies. Reported tool calls
count MCP attempts, including recording the decision. Per-ticket latency covers
the system's decision and final write, excluding scoring and MCP session setup.
The Markdown report and raw JSONL go to the ignored `eval/.runs/` directory.

### Grounding comparison

    python -m eval.grounding_eval_live

The opt-in live eval runs the original and evidence-aware reviewers on the same
six paired fixtures. Each pair holds the ticket and draft fixed and varies the
policy evidence. Both reviewers are scored at the same application queueing gate
with confidence held fixed. The original reviewer sees only the category and
draft, so its review contributes no evidence flags. The table separates raw
verdicts from queueing eligibility for unsupported and supported replies. The
eval writes per-review decisions to `eval/.runs/grounding.jsonl`.

## Layout

    data/           KB markdown, ticket corpus, seeded SQLite
    mcp_server/     the MCP tool server
    scripts/        seed + verification/test scripts
