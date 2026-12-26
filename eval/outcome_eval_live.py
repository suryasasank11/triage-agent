"""Opt-in live outcome comparison. Run with python -m eval.outcome_eval_live."""

import asyncio
import json

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

from eval.outcome_eval import CASES, METRICS, compare, summarize
from eval.run_eval import load_jsonl
from eval.runtime import MODEL, RUNS


def format_report(summary, model_name):
    lines = [
        "# Harbor and single-pass baseline outcome comparison",
        "",
        f"Both systems used `{model_name}` and the pre-labeled cases in `eval/outcome_cases.jsonl`.",
        "",
        "| Measure | Harbor | Single-pass baseline |",
        "| --- | ---: | ---: |",
    ]
    harbor, baseline = summary["harbor"], summary["baseline"]
    for key, label in {"tickets": "Tickets", **METRICS}.items():
        lines.append(f"| {label} | {harbor[key]} | {baseline[key]} |")
    lines.extend([
        f"| Median MCP calls per ticket | {harbor['tool_calls']:.1f} | {baseline['tool_calls']:.1f} |",
        f"| Median latency per ticket (ms) | {harbor['latency_ms']:.1f} | {baseline['latency_ms']:.1f} |",
        "",
        "Correct resolutions match the pre-labeled route and the observed SQLite writes. Automatic replies also "
        "need to be supported and address the case rubric. A human handoff with a scripted edit requires the exact "
        "edited text. Handoffs without a scripted reply require an audit entry and an empty outbox for the ticket.",
        "",
        "The baseline receives the same policy documents as context and decides in one call. Policy-failure cases "
        "withhold those documents from the baseline and return a policy search error to Harbor. Both arms use "
        "the same local MCP recorder. Duplicate writes count extra rows across the audit log and outbox. Rejected "
        "write attempts are counted separately from persisted empty writes.",
        "",
        "A separate, system-blind model call scores each stored automatic reply against the case rubric and available policies. "
        "Those calls do not affect either decision, tool count, or latency. Timings include decision-making and final "
        "writes over open local MCP sessions. Human decisions are scripted, so there is no human waiting time.",
    ])
    return "\n".join(lines) + "\n"


async def main():
    load_dotenv()
    model = ChatAnthropic(model=MODEL, temperature=0, max_tokens=1024)
    cases = load_jsonl(CASES)
    rows = await compare(cases, model)
    report = format_report(summarize(rows), MODEL)

    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "outcomes.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    (RUNS / "outcomes.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Report and raw rows written to {RUNS}")


if __name__ == "__main__":
    asyncio.run(main())
