"""
tools.py
--------
Deterministic, testable Python functions exposed to the LLM as "tools".

Why deterministic functions instead of letting the LLM compute amounts itself?
Money math (limit checks, deductions, approver routing) must be 100% reliable
and auditable. The LLM's job is to REASON about which tools to call, in what
order, and how to combine/interpret their results -- not to do arithmetic.
This is the core "agentic" pattern: LLM = orchestrator, Python = ground truth.
"""

import json
import os
from datetime import datetime

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def _load_json(filename):
    with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
        return json.load(f)


def _load_text(filename):
    with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------------------
# Tool 1: Policy lookup (context grounding / lightweight RAG)
# ---------------------------------------------------------------------------
def lookup_policy(keyword: str) -> dict:
    """
    Search policy.md for paragraphs/lines relevant to `keyword`.
    Simple keyword retrieval is intentionally used instead of a vector DB --
    the policy doc is small (a handful of sections), so embeddings would be
    over-engineering for this timeboxed assignment.
    """
    text = _load_text("policy.md")
    keyword_lower = keyword.lower()
    matches = []
    for block in text.split("\n\n"):
        if keyword_lower in block.lower():
            matches.append(block.strip())
    if not matches:
        matches = ["No specific policy section matched this keyword. "
                    "Default rule: expense categories not listed in policy are NOT eligible (Section 1.5)."]
    return {"keyword": keyword, "policy_excerpts": matches}


# ---------------------------------------------------------------------------
# Tool 2: Expense limit / per-diem checker
# ---------------------------------------------------------------------------
def check_expense_limit(category: str, amount: float, units: int = 1) -> dict:
    """
    Validate a single expense line item against limits.json.
    `units` = number of nights (Hotel) or days (Meals / Local Conveyance).
    Returns approved_amount, deducted_amount, eligible flag, and a human reason.
    """
    limits = _load_json("limits.json")["categories"]
    cat = limits.get(category)

    if cat is None:
        return {
            "category": category, "claimed": amount, "approved": 0, "deducted": amount,
            "eligible": False, "reason": f"'{category}' is not a recognized expense category (Section 1.5)."
        }

    if not cat["eligible"]:
        return {
            "category": category, "claimed": amount, "approved": 0, "deducted": amount,
            "eligible": False, "reason": cat["rule"]
        }

    if cat["limit_type"] == "actual_capped":
        # e.g. Flight: no fixed cap, reimburse actual amount (Economy assumed)
        return {
            "category": category, "claimed": amount, "approved": amount, "deducted": 0,
            "eligible": True, "reason": "Within policy (Economy fare, no fixed cap)."
        }

    max_unit = cat.get("max_per_night") or cat.get("max_per_day") or 0
    max_allowed = max_unit * max(units, 1)
    approved = min(amount, max_allowed)
    deducted = round(amount - approved, 2)
    reason = "Within policy." if deducted == 0 else f"Exceeds limit of INR {max_unit}/unit x {units} unit(s) = INR {max_allowed}."

    return {
        "category": category, "claimed": amount, "approved": approved, "deducted": deducted,
        "eligible": True, "reason": reason
    }


# ---------------------------------------------------------------------------
# Tool 3: Receipt completeness checker
# ---------------------------------------------------------------------------
def check_receipt_completeness(expenses: list) -> dict:
    """
    Flags any expense line item missing a receipt.
    Per policy Section 2.3, a missing receipt on an otherwise-eligible expense
    should route the claim to Manual Review rather than being silently approved
    or rejected.
    """
    missing = [
        {"category": e.get("category"), "amount": e.get("amount"), "vendor": e.get("vendor")}
        for e in expenses if not e.get("receipt", False)
    ]
    return {"missing_receipt_count": len(missing), "missing_items": missing}


# ---------------------------------------------------------------------------
# Tool 4: Duplicate claim detector
# ---------------------------------------------------------------------------
def check_duplicate_claim(employee_name: str, travel_from: str, travel_to: str) -> dict:
    """
    Compares the incoming claim against a mock store of previously-submitted
    claims (data/previous_claims.json) for the same employee with overlapping
    travel dates.
    """
    previous = _load_json("previous_claims.json")
    f1 = datetime.fromisoformat(travel_from)
    t1 = datetime.fromisoformat(travel_to)

    for p in previous:
        if p["employee_name"].lower() != employee_name.lower():
            continue
        f2 = datetime.fromisoformat(p["travel"]["from"])
        t2 = datetime.fromisoformat(p["travel"]["to"])
        overlap = f1 <= t2 and f2 <= t1
        if overlap:
            return {"duplicate_found": True, "conflicting_claim_id": p["claim_id"]}

    return {"duplicate_found": False, "conflicting_claim_id": None}


# ---------------------------------------------------------------------------
# Tool 5: Submission window checker
# ---------------------------------------------------------------------------
def check_submission_window(travel_to: str, submitted_date: str) -> dict:
    """Policy Section 2.1: claims must be submitted within 30 days of travel end date."""
    limits = _load_json("limits.json")
    window = limits.get("submission_window_days", 30)
    t_to = datetime.fromisoformat(travel_to)
    t_sub = datetime.fromisoformat(submitted_date)
    days_taken = (t_sub - t_to).days
    return {
        "days_after_travel": days_taken,
        "within_window": 0 <= days_taken <= window,
        "window_days": window
    }


# ---------------------------------------------------------------------------
# Tool 6: Approver lookup
# ---------------------------------------------------------------------------
def get_approver(total_amount: float) -> dict:
    """Maps a claimed/approved total to the responsible approver role (approval_matrix.json)."""
    matrix = _load_json("approval_matrix.json")["matrix"]
    for row in matrix:
        lo, hi = row["min"], row["max"]
        if total_amount >= lo and (hi is None or total_amount <= hi):
            return {"approver_role": row["approver_role"], "range_min": lo, "range_max": hi}
    return {"approver_role": "Finance Head", "range_min": None, "range_max": None}


# Registry used by the agent loop to dispatch tool_calls by name
TOOL_REGISTRY = {
    "lookup_policy": lookup_policy,
    "check_expense_limit": check_expense_limit,
    "check_receipt_completeness": check_receipt_completeness,
    "check_duplicate_claim": check_duplicate_claim,
    "check_submission_window": check_submission_window,
    "get_approver": get_approver,
}
