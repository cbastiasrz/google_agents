---
name: adapt-blueprint
description: >-
  Step-by-step procedure to adapt this Gemini 4 three-seat agent blueprint
  (Neon + Hydrogen + Carbon) to a specific business or engineering use case
  while preserving all Gemini 4 API guardrails.
---

# Adapt Gemini 4 Agent Team Blueprint

Use this skill whenever the user wants to customize this starter repository for a real use case (e.g., code auditing, document/PDF extraction, SQL/BigQuery analytics, legal/finance review, customer ops, or MCP-backed workflows).

## Step 1: Clarify the target domain (if not already specified)
Confirm these 4 inputs with the user before editing code:
1. **Primary goal & inputs:** What task and files/data enter the agent (repo files, PDFs, database tables, JSON payloads, audio/video)?
2. **Tools required:** What read/write actions must Hydrogen workers or Carbon perform (local files, BigQuery/SQL, HTTP APIs, MCP servers)?
3. **Deep-job role (Carbon):** Which step needs deep architectural/analytical work without direct edits (or whether the use case only needs Neon + Hydrogen)?
4. **Target output contract:** What exact structured JSON fields does the caller/frontend expect in `FinalAnswer`?

## Step 2: Adapt the 3 domain files
1. **`src/gemini4_team/schemas.py`**
   - Update `StepReport`, `DeepJobDesign`, and `FinalAnswer` with domain-specific Pydantic fields.
   - Keep `ExecutionPlan` (3–6 steps), `StateUpdate` (`previous_step`, `plan`, `next_step`), and `VerificationReport` (`pass` / `revise` + `exact_fix`).
2. **`src/gemini4_team/prompts.py`**
   - Tailor `NEON_PLANNER_SYSTEM_PROMPT`, `NEON_VERIFIER_SYSTEM_PROMPT`, `build_hydrogen_worker_prompt`, and `build_carbon_deep_job_prompt` to the new domain and acceptance criteria.
   - Preserve the two-consecutive-failure stop instruction for Hydrogen workers.
3. **`src/gemini4_team/tools.py`** (and wire tools in `src/gemini4_team/orchestrator.py`)
   - Declare each new tool schema and register its handler in `ToolDispatcher`.
   - Ensure all tool outputs return via `ToolExecutionResult.to_interaction_input()` (`type="function_result"`), preserving `call_id`, `name`, and order.
   - Keep the `update` tool intact.

## Step 3: Preserve Gemini 4 API invariants
Double-check you did not violate any rule enforced by `src/gemini4_team/config.py`:
- No `thinking_budget`, no `MINIMAL`, no `temperature`.
- No `XHIGH` on `gemini-4-carbon`.
- `store=True` + `previous_interaction_id=plan.id` preserved across seats.
- `background=True` + `api_version="v1beta1"` preserved for Carbon long decodes, with identical `model`, `system_instruction`, `tools`, and `thinking_level` across continuation segments.

## Step 4: Update mocks, tests, and docs
1. Update `MockInteractionsBackend` in `src/gemini4_team/client.py` so `--mock` and `--simulate-revision` produce realistic responses for the new schemas.
2. Update/add tests in `tests/test_orchestrator.py` covering the new tools, schemas, and revision loop.
3. Update `README.md` with an example command for the adapted use case.

## Step 5: Verify
Run both commands and confirm everything passes:
```powershell
uv run pytest -v
uv run gemini4-team run "<domain sample task>" --mock --simulate-revision
```
