"""
reimbursement_agent.py
-----------------------
The actual "agent": a tool-calling loop around the LLM.

Flow (this is the architecture, mirrored in your reference diagram):
  1. Claim JSON comes in (intake).
  2. System prompt gives the LLM policy context + the list of tools it can call.
  3. LLM decides which tools to call (limit checks, receipt checks, duplicate
     checks, approver lookup, policy lookup) -- possibly multiple rounds.
  4. We execute each requested tool in Python (deterministic, auditable) and
     feed results back to the LLM.
  5. Once the LLM has enough information, it returns a final structured JSON
     decision instead of another tool call.
  6. We validate/parse that JSON and return it (with a safe fallback to
     Manual Review if anything is malformed/uncertain).
"""

import json
from . import tools
from . import llm_client

MAX_TOOL_ROUNDS = 8

SYSTEM_PROMPT = """You are a Travel Reimbursement Approval Agent for an Indian company.

You evaluate one travel reimbursement claim at a time and must return a single,
final DECISION as strict JSON (schema given below). You have tools available to
check policy text, expense limits, receipt completeness, duplicate claims,
submission window, and the approving authority. ALWAYS use tools to verify facts
-- never compute limit math yourself, never assume a category is eligible without
checking, and never assume there's no duplicate without checking.

Decision rules:
- "Approve": every expense line is within policy and fully reimbursable, no
  missing receipts, no duplicate, submitted within window.
- "Partially Approve": some line items are reimbursable and some are reduced/
  rejected (e.g. over limit, ineligible category like Internet), but there is
  no missing-receipt or duplicate-claim ambiguity blocking a clear decision.
- "Reject": the claim has a disqualifying issue (e.g. purpose not approved,
  explicitly disallowed category like Alcohol making up the bulk of the issue,
  submitted outside window) such that little or nothing should be reimbursed.
- "Manual Review": there is genuine ambiguity -- a missing receipt on an
  otherwise-eligible expense, a possible duplicate claim, or any other policy
  exception you are not confident about. DO NOT force an Approve/Reject/Partial
  decision when information is missing or conflicting -- route to Manual Review
  instead. This is a safety requirement, not optional.

When you have gathered enough tool results, respond with ONLY this JSON object
(no markdown fences, no commentary before/after):

{
  "claim_id": string,
  "decision": "Approve" | "Partially Approve" | "Reject" | "Manual Review",
  "approved_amount": number,
  "deducted_amount": number,
  "breakdown": [
    {"category": string, "claimed": number, "approved": number, "deducted": number, "reason": string}
  ],
  "missing_documents": [string],
  "policy_references": [string],
  "approver_role": string,
  "confidence": number,
  "explanation": string,
  "next_step": string
}
"""

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_policy",
            "description": "Search the travel policy document for text relevant to a keyword (e.g. 'meal', 'internet', 'duplicate', 'flight').",
            "parameters": {
                "type": "object",
                "properties": {"keyword": {"type": "string"}},
                "required": ["keyword"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_expense_limit",
            "description": "Check one expense line item against the per-category limit table and get approved/deducted amounts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "description": "e.g. Flight, Hotel, Meals, Local Conveyance, Internet, Alcohol, Taxi"},
                    "amount": {"type": "number"},
                    "units": {"type": "integer", "description": "nights for Hotel, days for Meals/Local Conveyance, default 1"},
                },
                "required": ["category", "amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_receipt_completeness",
            "description": "Check a list of expense line items for missing receipts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expenses": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "The full expenses array from the claim, as-is.",
                    }
                },
                "required": ["expenses"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_duplicate_claim",
            "description": "Check if this employee already has an overlapping previously-submitted claim.",
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_name": {"type": "string"},
                    "travel_from": {"type": "string", "description": "YYYY-MM-DD"},
                    "travel_to": {"type": "string", "description": "YYYY-MM-DD"},
                },
                "required": ["employee_name", "travel_from", "travel_to"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_submission_window",
            "description": "Check whether the claim was submitted within the allowed 30-day window after travel ended.",
            "parameters": {
                "type": "object",
                "properties": {
                    "travel_to": {"type": "string", "description": "YYYY-MM-DD"},
                    "submitted_date": {"type": "string", "description": "YYYY-MM-DD"},
                },
                "required": ["travel_to", "submitted_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_approver",
            "description": "Look up which approver role should review a claim of a given total amount.",
            "parameters": {
                "type": "object",
                "properties": {"total_amount": {"type": "number"}},
                "required": ["total_amount"],
            },
        },
    },
]


def _safe_parse_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _fallback_manual_review(claim: dict, reason: str) -> dict:
    """Safety net: if the agent loop fails or returns malformed output, never
    silently approve money -- route to Manual Review instead."""
    return {
        "claim_id": claim.get("claim_id", "UNKNOWN"),
        "decision": "Manual Review",
        "approved_amount": 0,
        "deducted_amount": claim.get("total_claimed", 0),
        "breakdown": [],
        "missing_documents": [],
        "policy_references": [],
        "approver_role": "Team Lead",
        "confidence": 0.0,
        "explanation": f"Agent could not produce a confident automated decision ({reason}). Routed to Manual Review.",
        "next_step": "Employee will be notified; claim queued for manual review.",
    }


def evaluate_claim(claim: dict, verbose: bool = False) -> dict:
    """Runs the full tool-calling agent loop for a single claim and returns
    the structured decision dict. `verbose=True` prints the audit trail
    (which tools were called, with what args, and what they returned)."""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Evaluate this claim:\n{json.dumps(claim, indent=2)}"},
    ]

    for round_num in range(MAX_TOOL_ROUNDS):
        message = llm_client.chat(messages, tools=TOOL_SCHEMAS)

        if message.tool_calls:
            # Append the assistant's tool-call request, then each tool's result
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in message.tool_calls
                ],
            })
            for tc in message.tool_calls:
                fn_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                fn = tools.TOOL_REGISTRY.get(fn_name)
                result = fn(**args) if fn else {"error": f"Unknown tool {fn_name}"}
                if verbose:
                    print(f"  [round {round_num+1}] tool={fn_name} args={args}\n            -> {result}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result),
                })
            continue  # let the model see tool results and decide next step

        # No more tool calls -> this should be the final JSON decision
        parsed = _safe_parse_json(message.content or "")
        if parsed is None:
            return _fallback_manual_review(claim, "final response was not valid JSON")
        return parsed

    return _fallback_manual_review(claim, f"exceeded {MAX_TOOL_ROUNDS} tool-call rounds without a final decision")
