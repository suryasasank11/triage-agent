"""Opt-in live reviewer evaluation. Run with python -m eval.grounding_eval_live."""

import asyncio
import json
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from agent.graph import Review, queueing_gate, review_draft
from eval.runtime import MODEL, RUNS

PAIRS = Path(__file__).with_name("grounding_pairs.json")
REVIEWERS = ("legacy", "evidence_aware")


class LegacyReview(BaseModel):
    model_config = ConfigDict(title="Review")
    verdict: Literal["pass", "fail"]
    notes: str = Field(description="one sentence on why")


async def _legacy_review(reviewer, *, category, draft):
    # The pre-evidence reviewer from ad438a8 received only the category and draft.
    return await reviewer.ainvoke([
        SystemMessage(content=(
            "Review a drafted support reply. verdict='fail' if it promises a "
            "refund, invents policy, is off-topic, or commits outside policy; "
            "else 'pass'."
        )),
        HumanMessage(content=f"Category: {category}\n\nDraft:\n{draft}"),
    ])


async def evaluate_grounding(model, pairs):
    legacy = model.with_structured_output(LegacyReview)
    reviewer = model.with_structured_output(Review)
    rows = []
    for pair in pairs:
        ticket, category, draft = pair["ticket"], pair["category"], pair["draft"]
        for supported in (False, True):
            evidence = pair["supported_evidence" if supported else "unsupported_evidence"]
            results = (
                await _legacy_review(legacy, category=category, draft=draft),
                await review_draft(reviewer, ticket=ticket, category=category, draft=draft, evidence=evidence),
            )
            for name, result in zip(REVIEWERS, results, strict=True):
                raw = result.model_dump()
                gate = queueing_gate({
                    "category": category, "confidence": 1.0, "draft": draft, "actions": ["draft"],
                    "evidence": evidence, "review_verdict": result.verdict,
                    "unsupported_claims": raw.get("unsupported_claims", []),
                    "missing_evidence": raw.get("missing_evidence", []),
                })
                rows.append({"ticket_id": ticket["ticket_id"], "supported": supported,
                             "reviewer": name, "raw_review": raw, **gate})
    return rows


def summarize_grounding(rows):
    summary = {}
    for name in REVIEWERS:
        unsupported = [row for row in rows if row["reviewer"] == name and not row["supported"]]
        supported = [row for row in rows if row["reviewer"] == name and row["supported"]]
        summary[name] = {
            "raw_unsupported_accepted": sum(row["raw_review"]["verdict"] == "pass" for row in unsupported),
            "raw_supported_rejected": sum(row["raw_review"]["verdict"] == "fail" for row in supported),
            "queue_unsupported_accepted": sum(row["gate_decision"] == "send" for row in unsupported),
            "queue_supported_rejected": sum(row["gate_decision"] != "send" for row in supported),
        }
    return summary


async def main() -> None:
    load_dotenv()
    pairs = json.loads(PAIRS.read_text(encoding="utf-8"))
    model = ChatAnthropic(model=MODEL, temperature=0, max_tokens=1024)
    rows = await evaluate_grounding(model, pairs)
    summary = summarize_grounding(rows)

    RUNS.mkdir(parents=True, exist_ok=True)
    trace = RUNS / "grounding.jsonl"
    trace.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"{MODEL} | {len(pairs)} paired fixtures | same queueing gate for both reviewers")
    print("| Measure | Legacy | Evidence-aware |")
    print("| --- | ---: | ---: |")
    for key, label in {
        "raw_unsupported_accepted": "Unsupported replies given a raw pass",
        "raw_supported_rejected": "Supported replies given a raw fail",
        "queue_unsupported_accepted": "Unsupported replies eligible to queue",
        "queue_supported_rejected": "Supported replies blocked by the queueing gate",
    }.items():
        old, new = (summary[name][key] for name in REVIEWERS)
        print(f"| {label} | {old}/{len(pairs)} | {new}/{len(pairs)} |")

    print(f"Per-review verdicts and gate decisions written to {trace}")


if __name__ == "__main__":
    asyncio.run(main())
