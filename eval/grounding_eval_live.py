"""Opt-in live reviewer evaluation. Run with python -m eval.grounding_eval_live."""

import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

from agent.graph import Review, review_draft
from eval.runtime import MODEL

PAIRS = Path(__file__).with_name("grounding_pairs.json")


async def main() -> None:
    load_dotenv()
    pairs = json.loads(PAIRS.read_text(encoding="utf-8"))
    model = ChatAnthropic(model=MODEL, temperature=0, max_tokens=1024)
    reviewer = model.with_structured_output(Review)
    unsupported_accepted = 0
    supported_rejected = 0
    for pair in pairs:
        common = {key: pair[key] for key in ("ticket", "category", "draft")}
        unsupported = await review_draft(reviewer, evidence=pair["unsupported_evidence"], **common)
        unsupported_accepted += unsupported.verdict == "pass"
        supported = await review_draft(reviewer, evidence=pair["supported_evidence"], **common)
        supported_rejected += supported.verdict == "fail"

    print(f"Unsupported replies accepted: {unsupported_accepted}/{len(pairs)}")
    print(f"Supported replies rejected: {supported_rejected}/{len(pairs)}")


if __name__ == "__main__":
    asyncio.run(main())
