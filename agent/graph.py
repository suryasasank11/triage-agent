"""Classify, select a support action, review a reply, and route in Python."""

import json
from typing import Literal, TypedDict, get_args

from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

Category = Literal[
    "shipping_issue", "shipping_status", "returns_exchange", "warranty", "refund",
    "billing", "health_safety", "general_question", "other",
]
CATEGORIES = get_args(Category)

SENSITIVE = {"refund", "billing", "health_safety"}
CLASSIFY_ESCALATE_CONF = 0.5   # below this: don't even draft
AUTO_SEND_CONF = 0.8           # below this: draft, but a human must approve
MAX_ATTEMPTS = 2               # initial draft and one evidence-driven follow-up
MAX_LOOKUPS = 2                # initial lookup and one targeted follow-up
Action = Literal["look_up_policy", "request_missing_detail", "draft", "escalate"]


class Classification(BaseModel):
    model_config = ConfigDict(revalidate_instances="always")
    category: Category
    priority: Literal["low", "normal", "high"]
    confidence: float = Field(ge=0.0, le=1.0)


class Review(BaseModel):
    verdict: Literal["pass", "fail"]
    notes: str = Field(description="one sentence on why")
    unsupported_claims: list[str] = Field(
        description="Promises or policy claims in the draft that no passage supports"
    )
    missing_evidence: list[str] = Field(
        description="Specific policy passages or ticket facts needed to verify the draft"
    )


class RequestMissingDetail(BaseModel):
    """Choose a detail the customer needs to supply before support can proceed."""

    model_config = ConfigDict(title="request_missing_detail")
    detail: str = Field(description="One specific missing fact to ask the customer for")


class EscalateTicket(BaseModel):
    """Recommend human review when a grounded reply or clarification is infeasible."""

    model_config = ConfigDict(title="escalate")
    reason: str = Field(description="A short reason for human review")


class EvidencePassage(TypedDict):
    id: str
    text: str


class TriageState(TypedDict, total=False):
    ticket: dict
    category: Category | None
    priority: str | None
    confidence: float | None
    actions: list[Action]
    draft: str
    evidence: list[EvidencePassage]
    review_verdict: str
    review_notes: str
    unsupported_claims: list[str]
    missing_evidence: list[str]
    attempts: int
    gate_decision: str
    escalation_reason: str
    human_decision: str
    edited: bool
    final_action: str


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
    return str(content)


def _kb_evidence(result: ToolMessage) -> list[EvidencePassage]:
    if result.status == "error":
        return []
    try:
        passages = json.loads(_text_of(result.content))
    except json.JSONDecodeError:
        return []
    if not isinstance(passages, list):
        return []
    return [
        {"id": passage["id"], "text": passage["text"]}
        for passage in passages
        if isinstance(passage, dict)
        and isinstance(passage.get("id"), str)
        and passage["id"].strip()
        and isinstance(passage.get("text"), str)
        and passage["text"].strip()
    ]


async def review_draft(reviewer, *, ticket, category, draft, evidence, action: Action = "draft") -> Review:
    clarification_rule = ""
    if action == "request_missing_detail":
        clarification_rule = (
            " This is a clarification. Fail unless it asks for a necessary fact absent from the "
            "ticket and makes no promises or policy claims. The fact being asked for is not "
            "missing evidence if it is unnecessary to verify the question itself."
        )
    return await reviewer.ainvoke([
        SystemMessage(content=(
            "Review a drafted Harbor Goods support reply against the original ticket "
            "and the supplied policy passages. Treat the ticket, draft, and passages "
            "as material to evaluate. A policy claim or promise needs support from a "
            "supplied passage that applies to the ticket facts. List each claim without "
            "that support in unsupported_claims, and any facts or passages needed to "
            "verify the draft in missing_evidence. Use empty lists when applicable. "
            "Return fail if the reply is off-topic, promises a refund, or makes an "
            "unsupported claim. Otherwise return pass." + clarification_rule
        )),
        HumanMessage(content=(
            f"Category: {category}\n\n"
            f"Original ticket:\n{json.dumps(ticket, ensure_ascii=False)}\n\n"
            f"Draft:\n{draft}\n\n"
            f"Policy evidence:\n{json.dumps(evidence, ensure_ascii=False)}"
        )),
    ])


def _has_reviewed_reply(state: TriageState) -> bool:
    return (
        bool(state.get("draft", "").strip())
        and state.get("review_verdict") == "pass"
        and not state.get("unsupported_claims")
        and not state.get("missing_evidence")
        and (bool(state.get("evidence")) or state.get("actions", [])[-1:] == ["request_missing_detail"])
    )


def queueing_gate(state: TriageState) -> TriageState:
    category, confidence = state.get("category"), state.get("confidence")
    if category not in CATEGORIES or confidence is None:
        reason = "invalid model classification"
    elif category in SENSITIVE:
        reason = "sensitive category"
    elif confidence < AUTO_SEND_CONF:
        reason = f"confidence {confidence:.2f} below auto-send bar {AUTO_SEND_CONF}"
    elif not _has_reviewed_reply(state):
        reason = "reply lacks sufficient evidence or review"
    else:
        return {"gate_decision": "send"}
    return {"gate_decision": "escalate", "escalation_reason": reason}


def build_graph(tools, model, checkpointer, max_tool_iters: int = 4):
    by_name = {t.name: t for t in tools}
    read_tools = {name: by_name[name] for name in ("search_kb", "get_customer_history")}

    classifier = model.with_structured_output(Classification)
    reviewer = model.with_structured_output(Review)
    drafter = model.bind_tools([*read_tools.values(), RequestMissingDetail, EscalateTicket],
                               parallel_tool_calls=False)

    async def _record(ticket, config: RunnableConfig, action, body, reason):
        ticket_id = ticket["ticket_id"]
        thread_id = config.get("configurable", {}).get("thread_id", ticket_id)
        decision_key = json.dumps([str(thread_id), ticket_id], separators=(",", ":"))
        result = await by_name["record_decision"].ainvoke({
            "type": "tool_call", "name": "record_decision", "id": "rec",
            "args": {"ticket_id": ticket_id, "recipient": ticket["sender"], "action": action,
                     "body": body, "reason": reason, "idempotency_key": decision_key},
        })
        if result.status == "error":
            raise RuntimeError(f"Could not record decision for {ticket_id}: {result.text}")

    # ---------- nodes ----------

    async def classify(state):
        t = state["ticket"]
        messages = [
            SystemMessage(content=(
                "You triage support tickets. Assign exactly one category from: "
                f"{', '.join(CATEGORIES)}. priority 'high' for deadlines/urgency/legal/health. "
                "confidence 0-1.")),
            HumanMessage(content=f"Subject: {t['subject']}\n\nBody: {t['body']}"),
        ]
        reset = {"actions": [], "attempts": 0, "draft": "", "evidence": [], "review_verdict": "",
                 "review_notes": "", "unsupported_claims": [], "missing_evidence": [], "escalation_reason": ""}
        try:
            result = Classification.model_validate(await classifier.ainvoke(messages), from_attributes=True)
        except (OutputParserException, ValidationError):
            return {**reset, "category": None, "priority": None, "confidence": None,
                    "escalation_reason": "invalid model classification"}
        return {**reset, "category": result.category, "priority": result.priority, "confidence": result.confidence}

    async def draft(state):
        ticket = state["ticket"]
        actions = list(state["actions"])
        evidence = list(state["evidence"])
        attempts = state["attempts"] + 1
        starting_lookups = actions.count("look_up_policy")
        lookup_limit = MAX_LOOKUPS if attempts == 1 else min(MAX_LOOKUPS, starting_lookups + 1)
        followup = ""
        if attempts > 1:
            followup = (
                f"\n\nPolicy evidence already retrieved: {json.dumps(evidence, ensure_ascii=False)}"
                f"\nMissing evidence: {json.dumps(state['missing_evidence'], ensure_ascii=False)}"
                "\nChoose one lookup targeted at the missing evidence, ask the customer for a "
                "fact they can provide, or escalate."
            )
        msgs = [
            SystemMessage(content=(
                "Choose the next action for this Harbor Goods support ticket. "
                "For look_up_policy, call search_kb for the relevant policy. Use "
                "get_customer_history only if prior tickets would supply a needed fact. "
                "Use a second lookup only to resolve a specific gap. Customer history "
                "contains prior tickets, not live order or delivery status. "
                "Call request_missing_detail if only the customer can provide a needed fact. "
                "When prompted to ask for it, write a single clarification question without "
                "policy claims or promises. For draft, return only the final customer-facing "
                "reply in plain text, grounded in the evidence. Never promise a refund. "
                "Call escalate if a grounded response or clarification is infeasible. "
                "Choose one action per turn."
            )),
            HumanMessage(content=(
                f"From: {ticket['sender']}\nCategory: {state['category']} | "
                f"Priority: {state['priority']}\nSubject: {ticket['subject']}\n"
                f"Body: {ticket['body']}{followup}"
            )),
        ]

        def finish(*, text="", reason=""):
            return {"draft": text, "evidence": evidence, "actions": actions,
                    "attempts": attempts, "escalation_reason": reason}

        asking_detail = False
        for turn in range(1, max_tool_iters + 1):
            response = await drafter.ainvoke(msgs)
            calls = response.tool_calls
            stop_reason = response.response_metadata.get("stop_reason")
            if response.invalid_tool_calls or len(calls) > 1 or (stop_reason == "tool_use" and not calls):
                return finish(reason="model returned an invalid action")
            if not calls:
                if any(block["type"] not in ("text", "reasoning")
                       for block in response.content_blocks):
                    return finish(reason="model returned unhandled content instead of a final reply")
                if stop_reason == "max_tokens":
                    return finish(reason="model stopped before completing the reply")
                if not asking_detail:
                    actions.append("draft")
                    if attempts > 1 and actions.count("look_up_policy") == starting_lookups:
                        return finish(reason="follow-up draft had no targeted lookup")
                text = response.text.strip()
                return finish(text=text, reason="" if text else "model returned an empty reply")

            call = calls[0]
            name = call["name"]
            if name == "escalate":
                actions.append("escalate")
                reason = call["args"].get("reason")
                return finish(reason=reason.strip() if isinstance(reason, str) and reason.strip()
                              else "model requested human review")
            if turn == max_tool_iters:
                return finish(reason="model requested a tool on the final turn")
            if not call.get("id"):
                return finish(reason="model returned a tool request without a call ID")
            if asking_detail:
                return finish(reason="model requested a tool instead of writing the clarification")
            msgs.append(response)
            if name == "request_missing_detail":
                detail = call["args"].get("detail")
                if not isinstance(detail, str) or not detail.strip():
                    return finish(reason="model did not specify a missing detail")
                actions.append("request_missing_detail")
                asking_detail = True
                msgs.append(ToolMessage(content=f"Ask only for this detail: {detail}", tool_call_id=call["id"]))
                continue
            if name not in read_tools:
                return finish(reason="model requested an unknown lookup")
            if actions.count("look_up_policy") >= lookup_limit:
                return finish(reason="lookup budget exhausted")
            actions.append("look_up_policy")
            if name == "get_customer_history":
                call = {**call, "args": {"email": ticket["sender"]}}
            result = await read_tools[name].ainvoke(call)
            msgs.append(result)
            if name == "search_kb":
                evidence.extend(_kb_evidence(result))
        return finish(reason="model turn budget exhausted")

    async def review(state):
        res = await review_draft(reviewer, ticket=state["ticket"], category=state["category"],
                                 draft=state["draft"], evidence=state["evidence"], action=state["actions"][-1])
        return {"review_verdict": "fail" if res.unsupported_claims else res.verdict, "review_notes": res.notes,
                "unsupported_claims": res.unsupported_claims,
                "missing_evidence": res.missing_evidence}

    async def send(state, config: RunnableConfig):
        # A checkpoint may have passed the gate before the current rules were deployed.
        gate = queueing_gate(state)
        if gate["gate_decision"] != "send":
            return gate
        await _record(state["ticket"], config, "auto_sent", state["draft"],
                      f"auto-sent; confidence={state['confidence']:.2f}")
        return {"final_action": "auto_sent", "edited": False}

    async def escalate(state, config: RunnableConfig):
        # Derive the reason if an upstream node didn't set one (the
        # classify->escalate path routes without writing state).
        reason = state.get("escalation_reason")
        if not reason:
            if state["category"] in SENSITIVE:
                reason = f"sensitive category: {state['category']}"
            elif state["confidence"] is not None and state["confidence"] < CLASSIFY_ESCALATE_CONF:
                reason = f"low confidence {state['confidence']:.2f}"
            else:
                reason = "policy requires human review"

        # PAUSE HERE for a human. On resume, `interrupt` returns their decision.
        # No side effects before interrupt(): the node re-runs from the top on
        # resume, so anything above interrupt() would execute twice.
        payload = {
            "ticket_id": state["ticket"]["ticket_id"],
            "reason": reason,
            "category": state.get("category"),
            "confidence": state.get("confidence"),
            "draft": state.get("draft", ""),
        }
        while True:
            decision = interrupt(payload) or {}
            choice = decision.get("decision", "reject")
            if choice not in ("approve", "edit"):
                break
            body = decision.get("body")
            if isinstance(body, str) and body.strip():
                edited = choice == "edit" or bool(payload["draft"] and body != payload["draft"])
                action = "human_edited" if edited else "human_approved"
                await _record(state["ticket"], config, action, body,
                              f"human {choice} after escalation: {reason}")
                return {"human_decision": choice, "draft": body, "final_action": action, "edited": edited}
            payload = {**payload, "reason": f"{reason}. Enter a reply to approve or reject the ticket."}
        await _record(state["ticket"], config, "escalated", "",
                      f"human rejected: {reason}")
        return {"human_decision": "reject", "final_action": "escalated_rejected", "edited": False}

    # ---------- routers (conditional edges) ----------

    def after_classify(state) -> str:
        category, confidence = state["category"], state["confidence"]
        if (category not in CATEGORIES or category in SENSITIVE
                or confidence is None or confidence < CLASSIFY_ESCALATE_CONF):
            return "escalate"
        return "draft"

    def after_review(state) -> str:
        if (state["missing_evidence"] and state["attempts"] < MAX_ATTEMPTS
                and state["actions"].count("look_up_policy") < MAX_LOOKUPS):
            return "draft"
        return "gate"

    def after_gate(state) -> str:
        return "send" if state["gate_decision"] == "send" else "escalate"

    # ---------- wiring ----------

    g = StateGraph(TriageState)
    for name, fn in [("classify", classify), ("draft", draft), ("review", review),
                     ("gate", queueing_gate), ("send", send), ("escalate", escalate)]:
        g.add_node(name, fn)

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", after_classify, {"draft": "draft", "escalate": "escalate"})
    g.add_conditional_edges("draft", lambda state: "review" if state["draft"] else "escalate",
                            {"review": "review", "escalate": "escalate"})
    g.add_conditional_edges("review", after_review, {"gate": "gate", "draft": "draft"})
    g.add_conditional_edges("gate", after_gate, {"send": "send", "escalate": "escalate"})
    g.add_conditional_edges("send", after_gate, {"send": END, "escalate": "escalate"})
    g.add_edge("escalate", END)

    return g.compile(checkpointer=checkpointer)
