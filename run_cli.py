"""
run_cli.py
----------
Simple command-line runner. Examples:

    python run_cli.py --claim sample_claims/claim_2_partial.json
    python run_cli.py --all          # runs every sample claim, saves outputs/
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from dotenv import load_dotenv  # noqa: E402
load_dotenv()

from agent.reimbursement_agent import evaluate_claim  # noqa: E402

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "sample_claims")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def run_one(path, verbose=True):
    with open(path, "r", encoding="utf-8") as f:
        claim = json.load(f)

    print(f"\n=== Evaluating {os.path.basename(path)} (claim_id={claim.get('claim_id')}) ===")
    decision = evaluate_claim(claim, verbose=verbose)
    print(json.dumps(decision, indent=2))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, os.path.basename(path).replace(".json", "_decision.json"))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2)
    print(f"-> saved to {out_path}")
    return decision


def main():
    parser = argparse.ArgumentParser(description="Travel Reimbursement Approval Agent")
    parser.add_argument("--claim", help="Path to a single claim JSON file")
    parser.add_argument("--all", action="store_true", help="Run all sample claims in sample_claims/")
    parser.add_argument("--quiet", action="store_true", help="Suppress tool-call audit trail")
    args = parser.parse_args()

    if args.all:
        for fname in sorted(os.listdir(SAMPLE_DIR)):
            if fname.endswith(".json"):
                run_one(os.path.join(SAMPLE_DIR, fname), verbose=not args.quiet)
    elif args.claim:
        run_one(args.claim, verbose=not args.quiet)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
