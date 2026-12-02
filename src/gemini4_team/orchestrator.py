"""Three-seat Gemini 4 Agent Team Orchestrator (Fig. 1 architecture).

Flow:
1. Prompt + optional files enter the orchestrator.
2. Seat 1 — Gemini 4 Neon (HIGH): writes a 3–6 step ExecutionPlan (store=True).
3. Fan-out in parallel, each chaining previous_interaction_id=plan.id:
   - Seat 2 — Gemini 4 Hydrogen (MEDIUM on latency turns): parallel workers run scoped steps.
   - Seat 3 — Gemini 4 Carbon (MEDIUM/HIGH, background=True): deep long-horizon job.
4. Join + `update` tool: log previous_step, plan, next_step.
5. Seat 1 — Gemini 4 Neon (HIGH): verifies all results -> pass or revise (looping failed steps
   back to Hydrogen workers up to max_revision_rounds).
6. Return structured FinalAnswer JSON matching response_schema.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from gemini4_team.client import (
    GoogleGenAIInteractionsBackend,
    InteractionsBackend,
    MockInteractionsBackend,
    run_tool_loop_for_schema,
)
from gemini4_team.config import TeamConfig
from gemini4_team.prompts import (
    NEON_PLANNER_SYSTEM_PROMPT,
    NEON_VERIFIER_SYSTEM_PROMPT,
    build_carbon_deep_job_prompt,
    build_hydrogen_worker_prompt,
    build_planner_input,
    build_verifier_input,
)
from gemini4_team.schemas import (
    DeepJobDesign,
    ExecutionPlan,
    FinalAnswer,
    PlanStep,
    StepReport,
    VerificationReport,
)
from gemini4_team.tools import (
    READ_FILE_TOOL_DECLARATION,
    UPDATE_TOOL_DECLARATION,
    ToolDispatcher,
)


class AgentTeamOrchestrator:
    """Coordinates Gemini 4 Neon, Hydrogen, and Carbon on one stored conversation thread."""

    def __init__(
        self,
        config: TeamConfig | None = None,
        *,
        backend: InteractionsBackend | None = None,
        mock: bool = False,
        simulate_revision: bool = False,
        workspace_root: Path | None = None,
    ) -> None:
        self.config = config or TeamConfig.from_env()
        self.workspace_root = workspace_root
        if backend is not None:
            self.backend = backend
        elif mock:
            self.backend = MockInteractionsBackend(simulate_revision=simulate_revision)
        else:
            self.backend = GoogleGenAIInteractionsBackend(self.config)

    async def _run_hydrogen_worker(
        self,
        step: PlanStep,
        *,
        plan_interaction_id: str,
        dispatcher: ToolDispatcher,
        revision_fix: str | None = None,
    ) -> StepReport:
        prompt = build_hydrogen_worker_prompt(step, revision_fix=revision_fix)
        tools = [READ_FILE_TOOL_DECLARATION] if self.workspace_root else None
        _, report = await run_tool_loop_for_schema(
            self.backend,
            dispatcher,
            model=self.config.hydrogen_model,
            input_payload=prompt,
            thinking_level=self.config.hydrogen_worker_thinking,
            response_schema=StepReport,
            previous_interaction_id=plan_interaction_id,
            tools=tools,
            store=True,
        )
        return report

    async def _run_carbon_deep_job(
        self,
        step: PlanStep,
        *,
        plan_interaction_id: str,
        files: dict[str, str] | None = None,
    ) -> DeepJobDesign:
        prompt = build_carbon_deep_job_prompt(step, files=files)
        job = await self.backend.create(
            model=self.config.carbon_model,
            input_payload=prompt,
            thinking_level=self.config.carbon_deep_thinking,
            previous_interaction_id=plan_interaction_id,
            response_schema=DeepJobDesign,
            store=True,
            background=True,
        )
        if job.status.lower() != "completed":
            job = await self.backend.poll_until_complete(
                job.interaction_id,
                poll_interval_seconds=self.config.carbon_poll_interval_seconds,
                timeout_seconds=self.config.carbon_background_timeout_seconds,
            )
        return DeepJobDesign.model_validate_json(job.text)

    async def run(
        self,
        task: str,
        *,
        files: dict[str, str] | None = None,
    ) -> FinalAnswer:
        dispatcher = ToolDispatcher(workspace_root=self.workspace_root)

        # --- Step 1 & 2: Gemini 4 Neon writes the plan (store=True) ---
        plan_result, plan = await run_tool_loop_for_schema(
            self.backend,
            dispatcher,
            model=self.config.neon_model,
            input_payload=build_planner_input(task, files=files),
            thinking_level=self.config.neon_planner_thinking,
            system_instruction=NEON_PLANNER_SYSTEM_PROMPT,
            response_schema=ExecutionPlan,
            tools=[UPDATE_TOOL_DECLARATION],
            store=True,
        )
        plan_id = plan_result.interaction_id

        worker_steps = [s for s in plan.steps if s.owner == "worker"]
        deep_steps = [s for s in plan.steps if s.owner == "deep_job"]

        # --- Step 3: Parallel fan-out (Hydrogen workers + Carbon deep job) ---
        worker_coros = [
            self._run_hydrogen_worker(
                step,
                plan_interaction_id=plan_id,
                dispatcher=dispatcher,
            )
            for step in worker_steps
        ]
        deep_coros = [
            self._run_carbon_deep_job(
                step,
                plan_interaction_id=plan_id,
                files=files,
            )
            for step in deep_steps
        ]

        gathered = await asyncio.gather(*worker_coros, *deep_coros)
        reports_by_step: dict[int, StepReport] = {
            r.step: r for r in gathered[: len(worker_steps)]
        }
        deep_designs: list[DeepJobDesign] = list(gathered[len(worker_steps) :])

        # --- Step 4 & 5: Join + `update` tool -> Neon Verifier (pass / revise loop) ---
        revision_rounds = 0
        verification: VerificationReport | None = None

        while True:
            ordered_reports = [reports_by_step[s.step_number] for s in worker_steps if s.step_number in reports_by_step]
            verifier_input = build_verifier_input(plan, ordered_reports, deep_designs)

            _, verification = await run_tool_loop_for_schema(
                self.backend,
                dispatcher,
                model=self.config.neon_model,
                input_payload=verifier_input,
                thinking_level=self.config.neon_verifier_thinking,
                system_instruction=NEON_VERIFIER_SYSTEM_PROMPT,
                previous_interaction_id=plan_id,
                response_schema=VerificationReport,
                tools=[UPDATE_TOOL_DECLARATION],
                store=True,
            )

            if verification.overall_verdict == "pass":
                break
            if revision_rounds >= self.config.max_revision_rounds:
                break

            # Loop only the steps marked "revise" back to scoped Hydrogen workers.
            fixes_by_step = {
                v.step_number: v.exact_fix
                for v in verification.step_verdicts
                if v.verdict == "revise"
            }
            steps_to_retry = [s for s in worker_steps if s.step_number in fixes_by_step]
            if not steps_to_retry:
                break

            revision_rounds += 1
            retry_reports = await asyncio.gather(
                *[
                    self._run_hydrogen_worker(
                        step,
                        plan_interaction_id=plan_id,
                        dispatcher=dispatcher,
                        revision_fix=fixes_by_step[step.step_number],
                    )
                    for step in steps_to_retry
                ]
            )
            for updated in retry_reports:
                reports_by_step[updated.step] = updated

        assert verification is not None
        final_reports = [
            reports_by_step[s.step_number]
            for s in worker_steps
            if s.step_number in reports_by_step
        ]

        # --- Step 6: Structured output returned to frontend / caller ---
        return FinalAnswer(
            task=task,
            plan_interaction_id=plan_id,
            plan=plan,
            step_reports=final_reports,
            deep_job_designs=deep_designs,
            verification=verification,
            state_log=dispatcher.state_log,
            revision_rounds=revision_rounds,
            final_summary=verification.summary,
        )
