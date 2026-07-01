"""
app_ui.py
---------
Minimal Streamlit UI -- intentionally simple (per assignment guidance):
pick a sample claim or paste your own JSON, click Evaluate, see the
structured decision + the tool-call audit trail.

Run: streamlit run app_ui.py
"""

import io
import json
import os
import contextlib

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agent.reimbursement_agent import evaluate_claim  # noqa: E402

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "sample_claims")

st.set_page_config(page_title="Travel Reimbursement Approval Agent", layout="wide")
st.title("✈️ Travel Reimbursement Approval Agent")
st.caption("GenAI tool-calling agent — evaluates a claim against policy, limits, and approval rules.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Choose a claim")
    sample_files = sorted(f for f in os.listdir(SAMPLE_DIR) if f.endswith(".json"))
    choice = st.selectbox("Sample claims", ["-- paste my own JSON --"] + sample_files)

    if choice == "-- paste my own JSON --":
        default_text = json.dumps({
            "claim_id": "CLM-CUSTOM-001",
            "employee_name": "Test Employee",
            "department": "Engineering",
            "purpose": "Client Meeting",
            "travel": {"from": "2025-06-01", "to": "2025-06-02", "location": "Mumbai"},
            "submitted_date": "2025-06-05",
            "expenses": [
                {"category": "Flight", "date": "2025-06-01", "vendor": "IndiGo", "amount": 5000, "receipt": True}
            ],
            "total_claimed": 5000
        }, indent=2)
        claim_text = st.text_area("Claim JSON", value=default_text, height=350)
    else:
        with open(os.path.join(SAMPLE_DIR, choice)) as f:
            claim_text = f.read()
        st.code(claim_text, language="json")

    run = st.button("Evaluate Claim", type="primary")

with col2:
    st.subheader("2. Agent Decision")
    if run:
        try:
            claim = json.loads(claim_text)
        except json.JSONDecodeError as e:
            st.error(f"Invalid JSON: {e}")
            st.stop()

        if not os.getenv("GROQ_API_KEY"):
            st.error("GROQ_API_KEY not set. Add it to your .env file (see .env.example).")
            st.stop()

        audit_buffer = io.StringIO()
        with st.spinner("Agent is reasoning and calling tools..."):
            with contextlib.redirect_stdout(audit_buffer):
                decision = evaluate_claim(claim, verbose=True)

        badge = {
            "Approve": "✅", "Partially Approve": "🟡", "Reject": "🔴", "Manual Review": "🔵"
        }.get(decision.get("decision"), "⚪")
        st.markdown(f"### {badge} {decision.get('decision', 'Unknown')}")

        c1, c2, c3 = st.columns(3)
        c1.metric("Approved Amount", f"₹{decision.get('approved_amount', 0):,.0f}")
        c2.metric("Deducted Amount", f"₹{decision.get('deducted_amount', 0):,.0f}")
        c3.metric("Confidence", f"{decision.get('confidence', 0):.2f}")

        if decision.get("breakdown"):
            st.table(decision["breakdown"])

        if decision.get("missing_documents"):
            st.warning("Missing documents: " + ", ".join(decision["missing_documents"]))

        if decision.get("policy_references"):
            st.markdown("**Policy references:** " + "; ".join(decision["policy_references"]))

        st.markdown(f"**Approver role:** {decision.get('approver_role', '-')}")
        st.markdown(f"**Explanation:** {decision.get('explanation', '-')}")
        st.markdown(f"**Next step:** {decision.get('next_step', '-')}")

        with st.expander("🔍 Audit trail (tool calls made by the agent)"):
            st.code(audit_buffer.getvalue() or "No tools were called.", language="text")

        with st.expander("Raw JSON output"):
            st.json(decision)
    else:
        st.info("Pick or paste a claim, then click **Evaluate Claim**.")
