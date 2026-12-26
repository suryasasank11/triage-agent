import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP

ROOT= Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
KB_DIR = DATA / "kb"
DB_PATH = Path(os.environ.get("HARBOR_TRIAGE_DB", DATA / "triage.db"))

mcp = FastMCP("harvor-triage")

def _kb_chunks():
    """Split each KB file into passages numbered in document order."""
    chunks = []
    for path in sorted(KB_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8-sig")
        passages = (part.strip() for part in text.split("\n\n") if part.strip())
        for index, passage in enumerate(passages, start=1):
            chunks.append((f"{path.stem}#{index}", passage))
    return chunks

@mcp.tool()
def search_kb(query: str) -> str:
    """Return up to three relevant policy passages as a JSON array of id/text objects."""
    q_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for passage_id, text in _kb_chunks():
        t_terms = re.findall(r"[a-z0-9]+", text.lower())
        overlap = sum(1 for word in t_terms if word in q_terms)
        if overlap:
            scored.append((overlap, passage_id, text))
    scored.sort(key=lambda x: -x[0])
    return json.dumps(
        [{"id": passage_id, "text": text} for _, passage_id, text in scored[:3]],
        ensure_ascii=False,
    )

@mcp.tool()
def get_customer_history(email: str)->str:
    """Here we fist connect to the database and then as the input is email we first search if there are any customers with this email
    If there are none return no customer and treat them as new cutomers with no history
    If customer exists then from the row then fetch (name,signup,tier) into 3 variables
    then you run a sql command to get the all the history of the cutomer from ticket_history table
    then print all the history of each customer with an (email)
    """

    conn=sqlite3.connect(DB_PATH)
    cur=conn.cursor()
    row=cur.execute(
        "SELECT name,signup_date,tier FROM customers WHERE email=?",(email,),
        ).fetchone()
    if row is None:
        conn.close()
        return f"No customer record found for {email}. Treat as a New customer with no history."
    name,signup,tier=row
    hist=cur.execute(
        "SELECT subject, category,resolved_date FROM ticket_history "
        "WHERE email=? ORDER BY resolved_date",
        (email,),
    ).fetchall()
    conn.close()
    lines=[f"Customer: {name} <{email}> | tier={tier} | since {signup}"]
    if hist:
        lines.append(f"{len(hist)} prior ticket(s):")
        lines+=[f"  - {d}: {subj} [{cat}]" for subj,cat,d in hist]
    else:
        lines.append("No prior tickets on record.")
    return "\n".join(lines)


def _ensure_decision_schema(conn: sqlite3.Connection) -> None:
    """Add decision metadata to databases seeded before durable approval."""
    for table in ("outbox", "audit_log"):
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if "idempotency_key" not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN idempotency_key TEXT")
        if "edited" not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN edited INTEGER NOT NULL DEFAULT 0")
        conn.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS {table}_decision_key ON {table}(idempotency_key)")


@mcp.tool()
def record_decision(
    ticket_id: str,
    recipient: str,
    action: Literal["auto_sent", "human_approved", "human_edited", "escalated"],
    body: str = "",
    reason: str = "",
    idempotency_key: str = "",
) -> str:
    """Audit a final decision and queue its reply locally when applicable.

    Reuse the same idempotency key when retrying a decision. Escalated
    decisions are audit-only. All other actions require non-empty reply text.
    """
    enqueue = action != "escalated"
    if enqueue and not body.strip():
        raise ValueError("A queued reply requires non-empty text.")
    key = idempotency_key or f"ticket:{ticket_id}"
    edited = action == "human_edited"

    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        _ensure_decision_schema(conn)
        inserted = conn.execute(
            """INSERT INTO audit_log (ticket_id, final_action, reason, idempotency_key, edited)
               VALUES (?, ?, ?, ?, ?) ON CONFLICT(idempotency_key) DO NOTHING""",
            (ticket_id, action, reason, key, edited),
        )
        if inserted.rowcount == 0:
            prior = conn.execute(
                """SELECT audit_log.ticket_id, audit_log.final_action, outbox.sender, outbox.body
                   FROM audit_log LEFT JOIN outbox USING (idempotency_key)
                   WHERE audit_log.idempotency_key = ?""",
                (key,),
            ).fetchone()
            expected = (ticket_id, action, recipient if enqueue else None, body if enqueue else None)
            if prior != expected:
                raise ValueError("This idempotency key already has a different final decision.")
            return f"Decision '{action}' for {ticket_id} already recorded."
        if enqueue:
            conn.execute(
                """INSERT INTO outbox (ticket_id, sender, body, action, idempotency_key, edited)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (ticket_id, recipient, body, action, key, edited),
            )

    return f"Recorded '{action}' for {ticket_id}." + (" Reply written to outbox." if enqueue else "")


if __name__=="__main__":
    mcp.run(transport="stdio")

