import asyncio
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

import run_ticket
from agent.graph import Classification, Review, build_graph
from scripts import seed_db

SERVER = Path(__file__).resolve().parents[1] / "mcp_server" / "server.py"
TICKET = {
    "ticket_id": "T-human", "sender": "buyer@example.com", "subject": "Exchange request",
    "body": "Can you confirm whether my unworn beanie is eligible for a color exchange?",
}
CONFIG = {"configurable": {"thread_id": TICKET["ticket_id"]}}
DRAFT = "When was your beanie delivered?"


def stub_model(*, with_draft=False):
    classification = Classification(
        category="returns_exchange" if with_draft else "refund",
        priority="normal", confidence=0.7 if with_draft else 0.95,
    )
    classify = AsyncMock(return_value=classification)
    review = AsyncMock(return_value=Review(
        verdict="pass", notes="Clarification", unsupported_claims=[], missing_evidence=[],
    ))
    draft = AsyncMock(side_effect=[
        AIMessage(content="", tool_calls=[{
            "id": "detail", "name": "request_missing_detail", "args": {"detail": "delivery date"},
        }]),
        AIMessage(content=DRAFT),
    ])
    return SimpleNamespace(
        classify=classify,
        with_structured_output={Classification: SimpleNamespace(ainvoke=classify),
                                Review: SimpleNamespace(ainvoke=review)}.__getitem__,
        bind_tools=lambda tools, **kwargs: SimpleNamespace(ainvoke=draft),
    )


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    db = tmp_path / "data" / "triage.db"
    checkpoint_db = db.with_name("checkpoints.db")
    monkeypatch.setattr(seed_db, "DB_PATH", db)
    seed_db.main()
    server = tmp_path / "mcp_server" / "server.py"
    server.parent.mkdir()
    shutil.copyfile(SERVER, server)
    client = MultiServerMCPClient({
        "harbor": {"command": sys.executable, "args": [str(server)], "transport": "stdio"},
    })
    return SimpleNamespace(db=db, checkpoint_db=checkpoint_db, client=client)


def read_decisions(db):
    with closing(sqlite3.connect(db)) as conn:
        audit = conn.execute("SELECT final_action, edited, idempotency_key FROM audit_log").fetchall()
        outbox = conn.execute("SELECT action, body, edited, idempotency_key FROM outbox").fetchall()
    return audit, outbox


def test_edit_and_replay_after_restart(sandbox, monkeypatch):
    body = "  I’ve reviewed your case.\nI’ll follow up tomorrow.  "
    decision = {"decision": "edit", "body": body}

    async def start():
        tools = await sandbox.client.get_tools()
        model = stub_model()
        with monkeypatch.context() as patch:
            patch.setattr(run_ticket, "human_prompt", Mock(side_effect=EOFError))
            with pytest.raises(EOFError):
                await run_ticket.triage_ticket(TICKET, tools, model, sandbox.checkpoint_db)
        model.classify.assert_awaited_once()

    asyncio.run(start())
    assert read_decisions(sandbox.db) == ([], [])

    async def restart_and_replay():
        tools = await sandbox.client.get_tools()
        actual_record = next(tool for tool in tools if tool.name == "record_decision")
        recorder = AsyncMock(wraps=actual_record.ainvoke)
        tools = [SimpleNamespace(name=tool.name, ainvoke=recorder) if tool is actual_record else tool
                 for tool in tools]
        model = stub_model()
        async with AsyncSqliteSaver.from_conn_string(str(sandbox.checkpoint_db)) as saver:
            paused = await build_graph(tools, model, saver).aget_state(CONFIG)
        pending = paused.interrupts[0]
        monkeypatch.setattr(run_ticket, "human_prompt", lambda payload: decision)
        result = await run_ticket.triage_ticket(TICKET, tools, model, sandbox.checkpoint_db)
        assert result["final_action"] == "human_edited" and result["edited"] is True

        async with AsyncSqliteSaver.from_conn_string(str(sandbox.checkpoint_db)) as saver:
            graph = build_graph(tools, model, saver)
            replay = await graph.ainvoke(Command(resume={pending.id: decision}), paused.config, durability="sync")
        assert replay["final_action"] == "human_edited"
        assert recorder.await_count == 2
        assert recorder.await_args_list[0] == recorder.await_args_list[1]

        prompt = Mock()
        monkeypatch.setattr(run_ticket, "human_prompt", prompt)
        finished = await run_ticket.triage_ticket(TICKET, tools, model, sandbox.checkpoint_db)
        assert finished["final_action"] == "human_edited"
        prompt.assert_not_called()
        model.classify.assert_not_awaited()
        assert recorder.await_count == 2

    asyncio.run(restart_and_replay())
    audit, outbox = read_decisions(sandbox.db)
    key = audit[0][2]
    assert key
    assert audit == [("human_edited", 1, key)]
    assert outbox == [("human_edited", body, 1, key)]


def test_blank_approval_stays_paused_and_rejection_only_audits(sandbox):
    async def decide():
        tools = await sandbox.client.get_tools()
        async with AsyncSqliteSaver.from_conn_string(str(sandbox.checkpoint_db)) as saver:
            graph = build_graph(tools, stub_model(with_draft=True), saver)
            initial = await graph.ainvoke({"ticket": TICKET}, CONFIG)
            assert initial["__interrupt__"][0].value["draft"] == DRAFT
            for blank in (" \t", None):
                refused = await graph.ainvoke(Command(resume={"decision": "approve", "body": blank}), CONFIG)
                assert refused["__interrupt__"]
                assert read_decisions(sandbox.db) == ([], [])
            rejected = await graph.ainvoke(Command(resume={"decision": "reject"}), CONFIG)
            assert rejected["final_action"] == "escalated_rejected"

    asyncio.run(decide())
    audit, outbox = read_decisions(sandbox.db)
    assert len(audit) == 1 and audit[0][:2] == ("escalated", 0) and audit[0][2]
    assert outbox == []


def test_runner_approves_the_displayed_draft(sandbox, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: "a")

    async def approve():
        tools = await sandbox.client.get_tools()
        return await run_ticket.triage_ticket(TICKET, tools, stub_model(with_draft=True), sandbox.checkpoint_db)

    assert asyncio.run(approve())["final_action"] == "human_approved"
    audit, outbox = read_decisions(sandbox.db)
    assert len(audit) == 1 and audit[0][:2] == ("human_approved", 0)
    assert outbox == [("human_approved", DRAFT, 0, audit[0][2])]


def test_runner_refuses_to_submit_blank_reply_text(monkeypatch):
    answers = iter(["a", "e", " \t ", "r"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    payload = {"reason": "Fixture", "category": "refund", "confidence": 0.95, "draft": ""}
    assert run_ticket.human_prompt(payload) == {"decision": "reject"}


def test_legacy_decision_rows_survive_schema_migration(sandbox):
    with closing(sqlite3.connect(sandbox.db)) as conn, conn:
        for table in ("outbox", "audit_log"):
            conn.execute(f"DROP INDEX {table}_decision_key")
            conn.execute(f"ALTER TABLE {table} DROP COLUMN idempotency_key")
            conn.execute(f"ALTER TABLE {table} DROP COLUMN edited")
        conn.execute("INSERT INTO audit_log (ticket_id, final_action) VALUES ('legacy', 'auto_sent')")
        conn.execute("""INSERT INTO outbox (ticket_id, sender, body, action)
                        VALUES ('legacy', 'buyer@example.com', 'Legacy reply', 'auto_sent')""")

    async def record():
        tool = next(tool for tool in await sandbox.client.get_tools() if tool.name == "record_decision")
        args = {"ticket_id": TICKET["ticket_id"], "recipient": TICKET["sender"], "action": "human_edited",
                "body": "New reply", "idempotency_key": "unique decision"}
        call = {"type": "tool_call", "name": tool.name, "id": "test", "args": args}
        assert (await tool.ainvoke(call)).status == "success"
        conflict = await tool.ainvoke({**call, "args": {**args, "body": "Different reply"}})
        assert conflict.status == "error"

    asyncio.run(record())
    audit, outbox = read_decisions(sandbox.db)
    assert audit == [("auto_sent", 0, None), ("human_edited", 1, "unique decision")]
    assert outbox == [("auto_sent", "Legacy reply", 0, None), ("human_edited", "New reply", 1, "unique decision")]
