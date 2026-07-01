# Travel Reimbursement Approval Agent

A GenAI tool-calling agent that evaluates travel reimbursement claims against
a policy document, expense limit table, and approval matrix, and returns a
structured decision: **Approve / Partially Approve / Reject / Manual Review**.

Built for the *AI Developer Candidate Assignment*. Timeboxed, lightweight,
no heavyweight agent framework — a transparent tool-calling loop in plain
Python so every decision step is easy to read and audit.

---

## 1. Architecture

```
                ┌─────────────────────┐
   Claim JSON → │   System Prompt +    │
                │   Claim (intake)     │
                └──────────┬───────────┘
                           ▼
                ┌─────────────────────┐
                │   LLM (Groq /        │◄────────────┐
                │   Llama-3.3-70B)     │              │
                └──────────┬───────────┘              │
                           │ decides which              │ tool
                           │ tool(s) to call             results
                           ▼                              │
        ┌──────────────────────────────────────────┐     │
        │  Python tool functions (deterministic):    │     │
        │  • lookup_policy            (RAG-lite)      │     │
        │  • check_expense_limit      (per-diem math) │     │
        │  • check_receipt_completeness               │     │
        │  • check_duplicate_claim                    │     │
        │  • check_submission_window                  │     │
        │  • get_approver             (approval matrix)│     │
        └──────────────────────────────────────────┘     │
                           └──────────────────────────────┘
                           (loop repeats until LLM has enough info)
                           ▼
                ┌─────────────────────┐
                │  Final structured    │
                │  JSON decision       │
                └─────────────────────┘
```

This mirrors the reference diagram you provided: claim intake → policy/rule
context → agent reasoning with tools → structured decision output, with
Manual Review as an explicit, first-class outcome (not an error case).

**Why this is "agentic" and not just a single prompt:** the LLM is given six
tools and decides for itself, per claim, which ones to call, in what order,
and how to combine the results (e.g. it might call `check_expense_limit` once
per line item, then `check_receipt_completeness`, then `get_approver`, before
producing a final answer). All dollar-amount math happens in deterministic
Python — the LLM orchestrates and reasons over policy text, it doesn't do
arithmetic.

---

## 2. Project Structure

```
travel-reimbursement-agent/
├── data/
│   ├── policy.md                 # Travel policy (context grounding source)
│   ├── limits.json                # Per-category expense limits
│   ├── approval_matrix.json       # Amount → approver role mapping
│   └── previous_claims.json       # Mock store used by duplicate detector
├── sample_claims/
│   ├── claim_1_approved.json
│   ├── claim_2_partial.json
│   ├── claim_3_rejected.json
│   └── claim_4_manual_review.json
├── agent/
│   ├── tools.py                   # 6 deterministic tool functions
│   ├── llm_client.py              # Thin Groq API wrapper
│   └── reimbursement_agent.py     # System prompt + tool-calling loop
├── outputs/                       # Decision JSONs written here after each run
├── tests/
│   └── test_agent.py              # Runs all sample claims, checks expected decisions
├── run_cli.py                     # CLI entry point
├── app_ui.py                      # Minimal Streamlit UI
├── requirements.txt
├── .env.example
└── README.md
```

---

## 3. Setup

```bash
cd travel-reimbursement-agent
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env and paste a free key from https://console.groq.com/keys
```

## 4. Run

**CLI — single claim:**
```bash
python run_cli.py --claim sample_claims/claim_2_partial.json
```

**CLI — all four sample claims at once:**
```bash
python run_cli.py --all
```
Each run prints the tool-call audit trail + final JSON, and saves a copy to `outputs/`.

**Minimal UI:**
```bash
streamlit run app_ui.py
```
Pick a sample claim (or paste your own JSON) → **Evaluate Claim** → see the
decision, breakdown table, and an expandable audit trail of every tool call.

**Eval script (checks decisions against expected outcomes):**
```bash
python tests/test_agent.py
```

---

## 5. Sample Claims & Expected Outcomes

| File | Scenario | Expected Decision |
|---|---|---|
| `claim_1_approved.json` | All expenses within policy, receipts present | Approve |
| `claim_2_partial.json` | Meal slightly over limit + Internet not eligible + missing internet receipt | Partially Approve |
| `claim_3_rejected.json` | No approval for purpose, Alcohol claimed, missing taxi receipt | Reject |
| `claim_4_manual_review.json` | Missing receipt on an otherwise-eligible Taxi expense | Manual Review |

(`claim_2_partial.json` reproduces the exact numbers from your reference
screenshot: ₹12,719 claimed → ₹11,920 approved / ₹799 deducted.)

---

## 6. Key Design Choices & Trade-offs

- **Groq + raw tool calling instead of LangChain/CrewAI/AutoGen.** A single
  agent with ~6 tools doesn't need multi-agent orchestration or a framework's
  abstraction layers — a plain `while` loop over `chat.completions.create(...,
  tools=...)` is ~80 lines, fully visible, and easy to explain line-by-line in
  an interview. Swapping to OpenAI/Anthropic is a one-file change (`llm_client.py`).
- **Deterministic Python for all money math.** The LLM decides *which* checks
  to run and *how to interpret* ambiguous cases, but `check_expense_limit`,
  `get_approver`, etc. are plain functions with no LLM involvement — so the
  same claim always produces the same arithmetic, and the logic is unit-testable
  independent of the model.
- **Manual Review is a first-class outcome, not a fallback hack.** The system
  prompt explicitly forbids forcing Approve/Reject when a receipt is missing or
  a duplicate is suspected. There's also a code-level safety net
  (`_fallback_manual_review`) if the LLM's final output is malformed or the
  tool-call loop runs too long — it never silently approves money in that case.
- **Policy retrieval is simple keyword search, not a vector DB.** The policy
  doc is a handful of short sections; embeddings/Chroma/FAISS would be
  over-engineering for this scope. `lookup_policy(keyword)` does a substring
  match over paragraphs, which is transparent and sufficient at this scale.
- **No MCP server.** MCP is built for exposing tools across processes/services;
  here the tools are simple in-process Python functions over local JSON files,
  so a same-process tool-calling loop is simpler and faster to run/demo than
  standing up an MCP server for no real benefit. (Noted as an optional next step below.)

## 7. Assumptions & Limitations

- Claims are pre-parsed JSON (intake from PDF/CSV/email is out of scope, but
  any upstream parser could just produce this same JSON shape).
- Receipt validity is simulated via a boolean flag (`"receipt": true/false`)
  rather than actually OCR-reading receipt images/PDFs.
- The duplicate-claim store (`previous_claims.json`) is a small mock dataset,
  not a real database — in production this would be a query against the
  claims DB.
- The LLM (Llama-3.3-70B via Groq) is reliable at tool-call orchestration but,
  like any LLM, is not 100% deterministic — `temperature=0.1` and the
  code-level safety fallback mitigate this for a demo/assignment context.

## 8. What I'd Improve Next

- Real receipt verification via a vision-capable model reading the attached file.
- Persist claims + decisions to a real database with an audit log table instead of flat JSON files.
- Expose the tool functions over an MCP server so other agents/systems (e.g. a Slack approval bot) could reuse them without re-implementing the rule logic.
- Add authentication/role checks so the "approver role" output maps to an actual user who can action the approval.
