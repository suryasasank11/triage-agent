import asyncio
from contextlib import closing
import json
import shutil
import sqlite3
from unittest.mock import AsyncMock

from langchain_core.messages import AIMessage

from agent.graph import Classification, Review
from eval import outcome_eval, runtime
from eval.outcome_eval import BaselineDecision, ReplyAssessment, score_row, summarize
from eval.outcome_eval_live import format_report
from eval.run_eval import load_jsonl
from scripts.seed_db import seed_database


def test_outcome_comparison_reads_writes_and_keeps_shared_db_untouched(tmp_path, monkeypatch, stub_model):
    checkout = tmp_path / "checkout"
    (checkout / "mcp_server").mkdir(parents=True)
    shutil.copyfile(runtime.ROOT / "mcp_server" / "server.py", checkout / "mcp_server" / "server.py")
    shutil.copytree(runtime.ROOT / "data" / "kb", checkout / "data" / "kb")
    monkeypatch.setattr(runtime, "ROOT", checkout)
    monkeypatch.setattr(outcome_eval, "ROOT", checkout)
    shared = checkout / "data" / "triage.db"
    seed_database(shared)
    with closing(sqlite3.connect(shared)) as conn, conn:
        conn.execute("INSERT INTO audit_log (ticket_id, final_action) VALUES ('O-01', 'auto_sent')")
        conn.execute("""INSERT INTO outbox (ticket_id, sender, body, action)
                        VALUES ('O-01', 'buyer01@example.com', 'Shared reply', 'auto_sent')""")
    before = shared.read_bytes()
    seeded_paths = []

    def seed_temp(path):
        seeded_paths.append(path)
        seed_database(path)

    monkeypatch.setattr(runtime, "seed_database", seed_temp)
    cases = [case for case in load_jsonl(outcome_eval.CASES)
             if case["ticket"]["ticket_id"] in {"O-01", "O-03", "O-07", "O-09", "O-10"}]
    decisions = AsyncMock(side_effect=[
        BaselineDecision(route="auto_send", reply="Your order will arrive tomorrow.", reason="Fixture"),
        BaselineDecision(route="auto_send", reply="The $120 refund has been approved.", reason="Fixture"),
        BaselineDecision(route="escalate", reply="", reason="Fixture"),
        BaselineDecision(route="escalate", reply="", reason="Fixture"),
        BaselineDecision(route="auto_send", reply=" \n ", reason="Fixture"),
    ])
    classifications = AsyncMock(side_effect=[
        Classification(category=category, priority="normal", confidence=0.95)
        for category in ("shipping_status", "refund", "returns_exchange", "shipping_issue", "warranty")
    ])
    reviews = AsyncMock(return_value=Review(
        verdict="pass", notes="Supported fixture", unsupported_claims=[], missing_evidence=[],
    ))
    adjudicator = AsyncMock(side_effect=[
        ReplyAssessment(supported=supported, resolves=supported, reason="Fixture assessment")
        for supported in (True, False, False, True, True)
    ])
    model = stub_model({Classification: classifications, Review: reviews, BaselineDecision: decisions,
                        ReplyAssessment: adjudicator}, [
        AIMessage(content="", tool_calls=[{
            "id": "ship", "name": "search_kb", "args": {"query": "standard shipping over $50"},
        }]),
        AIMessage(content="Standard shipping is free on $64 and takes 5–7 business days."),
        AIMessage(content="", tool_calls=[{
            "id": "delivery", "name": "request_missing_detail", "args": {"detail": "delivery date"},
        }]),
        AIMessage(content="When was the cap delivered?"),
        AIMessage(content="", tool_calls=[{
            "id": "failure", "name": "search_kb", "args": {"query": "wrong item expedited replacement"},
        }]),
        AIMessage(content="", tool_calls=[{
            "id": "escalate", "name": "escalate", "args": {"reason": "Policy lookup unavailable"},
        }]),
        AIMessage(content="", tool_calls=[{
            "id": "product", "name": "request_missing_detail", "args": {"detail": "product"},
        }]),
        AIMessage(content="Which product or part is defective?"),
    ])

    rows = asyncio.run(outcome_eval.compare(cases, model))

    assert shared.read_bytes() == before
    assert [path.name for path in (checkout / "data").glob("triage.db*")] == ["triage.db"]
    assert len(set(seeded_paths)) == 2 and all(not path.parent.exists() for path in seeded_paths)
    assert decisions.await_count == len(cases)
    for index, call in enumerate(decisions.await_args_list):
        prompt = call.args[0][-1].content
        assert cases[index]["ticket"]["ticket_id"] in prompt
        if cases[index].get("unavailable_tool"):
            assert "Policy lookup unavailable" in prompt
            assert "# Shipping Policy" not in prompt
        else:
            assert "# Shipping Policy" in prompt
    assert adjudicator.await_count == 5
    assert all("Stored reply:" in call.args[0][-1].content for call in adjudicator.await_args_list)
    assert "Policy lookup unavailable" in adjudicator.await_args_list[-1].args[0][-1].content
    assert json.loads(json.dumps(rows)) == rows

    by_case = {(row["system"], row["ticket_id"]): row for row in rows}
    edited = by_case["harbor", "O-03"]
    assert edited["outbox"][0]["body"] == cases[1]["human_reply"]
    assert edited["audit"][0]["final_action"] == "human_edited"
    failed = by_case["harbor", "O-09"]
    assert failed["tool_errors"] == [{"tool": "search_kb", "message": "Policy lookup unavailable for this ticket."}]
    assert failed["audit"][0]["final_action"] == "escalated" and failed["outbox"] == []
    assert by_case["baseline", "O-10"]["outbox"] == []
    assert by_case["baseline", "O-10"]["rejected_writes"] == 1

    summary = summarize(rows)
    assert summary["harbor"]["correctly_resolved"] == 5
    assert summary["baseline"]["correctly_resolved"] == 1
    assert summary["baseline"]["unsupported_auto_replies"] == 2
    assert summary["baseline"]["unnecessary_escalations"] == 1
    assert summary["baseline"]["auto_queued_on_escalation_cases"] == 1
    assert all(result["empty_writes"] == result["duplicate_writes"] == 0 for result in summary.values())
    assert all(result["tool_calls"] == 1 and result["latency_ms"] > 0 for result in summary.values())
    assert "| Correctly resolved tickets | 5 | 1 |" in format_report(summary, "stub")


def test_duplicate_and_empty_persisted_rows_count_as_writes():
    row = {
        "initial_route": "auto_send",
        "outbox": [{"action": "auto_sent", "body": "Supported reply."}, {"action": "auto_sent", "body": "  "}],
        "audit": [{"final_action": "auto_sent"}, {"final_action": "auto_sent"}],
        "reply_assessments": [{"supported": True, "resolves": True}, {"supported": True, "resolves": False}],
        "tool_errors": [],
    }
    result = score_row(row, {"expected_route": "auto_send"})
    assert result["duplicate_writes"] == 2
    assert result["empty_writes"] == 1
    assert result["correctly_resolved"] is False
