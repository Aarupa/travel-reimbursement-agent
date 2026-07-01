"""
tests/test_agent.py
--------------------
Lightweight evaluation script (not pytest-strict) that runs every sample
claim and checks the agent's decision against the expected outcome.
Run: python tests/test_agent.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv  # noqa: E402
load_dotenv()
from agent.reimbursement_agent import evaluate_claim  # noqa: E402

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_claims")

EXPECTED = {
    "claim_1_approved.json": "Approve",
    "claim_2_partial.json": "Partially Approve",
    "claim_3_rejected.json": "Reject",
    "claim_4_manual_review.json": "Manual Review",
}


def main():
    passed, failed = 0, 0
    for fname, expected_decision in EXPECTED.items():
        path = os.path.join(SAMPLE_DIR, fname)
        with open(path) as f:
            claim = json.load(f)
        result = evaluate_claim(claim, verbose=False)
        actual = result.get("decision")
        ok = actual == expected_decision
        passed += ok
        failed += not ok
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {fname}: expected={expected_decision} actual={actual} "
              f"approved=INR{result.get('approved_amount')}")

    print(f"\n{passed} passed, {failed} failed out of {len(EXPECTED)}")


if __name__ == "__main__":
    main()
