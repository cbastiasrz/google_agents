"""Interactions API client wrapper for Gemini 4 (real google-genai SDK + local mock)."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from gemini4_team.config import (
    TeamConfig,
    ThinkingLevel,
    validate_continuation_invariants,
    validate_generation_config,
)
from gemini4_team.schemas import (
    ApproachComparison,
    DeepJobDesign,
    DeepJobStage,
    ExecutionPlan,
    PlanStep,
    StepReport,
    StepVerification,
    VerificationReport,
)
from gemini4_team.tools import FunctionCallItem, ToolDispatcher

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass
class InteractionResult:
    interaction_id: str
    model: str
    status: str
    text: str
    function_calls: list[FunctionCallItem] = field(default_factory=list)
    raw: Any = None


class InteractionsBackend(Protocol):
    async def create(
        self,
        *,
        model: str,
        input_payload: Any,
        thinking_level: ThinkingLevel,
        system_instruction: str | None = None,
        previous_interaction_id: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_schema: type[BaseModel] | None = None,
        store: bool = True,
        background: bool = False,
    ) -> InteractionResult: ...

    async def poll_until_complete(
        self,
        interaction_id: str,
        *,
        poll_interval_seconds: float,
        timeout_seconds: float,
    ) -> InteractionResult: ...


def _extract_interaction_id(obj: Any) -> str:
    for attr in ("id", "interaction_id"):
        val = getattr(obj, attr, None)
        if val:
            return str(val)
    raise ValueError("Interaction response did not include an interaction id.")


def _extract_text(obj: Any) -> str:
    direct = getattr(obj, "output_text", None)
    if isinstance(direct, str) and direct.strip():
        return direct

    items = getattr(obj, "outputs", None) or getattr(obj, "steps", None) or []
    text_parts: list[str] = []
    for item in items:
        item_type = getattr(item, "type", None)
        if item_type == "text":
            text = getattr(item, "text", None)
            if text:
                text_parts.append(str(text))
    return "\n".join(text_parts)


def _extract_function_calls(obj: Any) -> list[FunctionCallItem]:
    items = getattr(obj, "outputs", None) or getattr(obj, "steps", None) or []
    calls: list[FunctionCallItem] = []
    for item in items:
        if getattr(item, "type", None) == "function_call":
            call_id = str(getattr(item, "id", None) or getattr(item, "call_id", ""))
            name = str(getattr(item, "name", ""))
            raw_args = getattr(item, "arguments", None) or {}
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            calls.append(FunctionCallItem(call_id=call_id, name=name, arguments=args))
    return calls


class GoogleGenAIInteractionsBackend:
    """Production backend powered by `google-genai` Interactions API."""

    def __init__(self, config: TeamConfig) -> None:
        from google import genai

        self.config = config
        if config.use_vertexai:
            if not config.gcp_project:
                raise ValueError(
                    "GOOGLE_CLOUD_PROJECT is required when GOOGLE_GENAI_USE_VERTEXAI=true."
                )
            # Long decodes on Carbon require v1beta1 (Slide 4, rule 03).
            self._client = genai.Client(
                vertexai=True,
                project=config.gcp_project,
                location=config.region,
                http_options={"api_version": "v1beta1"},
            )
        else:
            api_key = config.gemini_api_key
            if not api_key:
                raise ValueError(
                    "GEMINI_API_KEY is missing. Set it in .env or run with --mock."
                )
            self._client = genai.Client(
                api_key=api_key,
                http_options={"api_version": "v1beta1"},
            )
        self._segment_fingerprints: dict[str, dict[str, Any]] = {}

    def _to_result(self, interaction: Any, fallback_model: str) -> InteractionResult:
        return InteractionResult(
            interaction_id=_extract_interaction_id(interaction),
            model=str(getattr(interaction, "model", fallback_model)),
            status=str(getattr(interaction, "status", "completed")),
            text=_extract_text(interaction),
            function_calls=_extract_function_calls(interaction),
            raw=interaction,
        )

    async def create(
        self,
        *,
        model: str,
        input_payload: Any,
        thinking_level: ThinkingLevel,
        system_instruction: str | None = None,
        previous_interaction_id: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_schema: type[BaseModel] | None = None,
        store: bool = True,
        background: bool = False,
    ) -> InteractionResult:
        generation_config = validate_generation_config(
            model,
            {"thinking_level": thinking_level},
        )

        # Track continuation invariants when staying on the same model across turns.
        fingerprint = {
            "model": model,
            "system_instruction": system_instruction,
            "tools": tools,
            "thinking_level": generation_config["thinking_level"],
        }
        if (
            previous_interaction_id
            and previous_interaction_id in self._segment_fingerprints
            and self._segment_fingerprints[previous_interaction_id]["model"] == model
            and isinstance(input_payload, list)
            and any(
                isinstance(x, dict) and x.get("type") == "function_result"
                for x in input_payload
            )
        ):
            validate_continuation_invariants(
                self._segment_fingerprints[previous_interaction_id],
                fingerprint,
            )

        kwargs: dict[str, Any] = {
            "model": model,
            "input": input_payload,
            "store": store,
            "generation_config": generation_config,
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if previous_interaction_id:
            kwargs["previous_interaction_id"] = previous_interaction_id
        if tools:
            kwargs["tools"] = tools
        if response_schema is not None:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_format"] = response_schema.model_json_schema()
        if background:
            kwargs["background"] = True
            kwargs["api_version"] = "v1beta1"

        interaction = await asyncio.to_thread(self._client.interactions.create, **kwargs)
        result = self._to_result(interaction, fallback_model=model)
        self._segment_fingerprints[result.interaction_id] = fingerprint
        return result

    async def poll_until_complete(
        self,
        interaction_id: str,
        *,
        poll_interval_seconds: float,
        timeout_seconds: float,
    ) -> InteractionResult:
        deadline = time.monotonic() + timeout_seconds
        while True:
            interaction = await asyncio.to_thread(
                self._client.interactions.get,
                id=interaction_id,
                api_version="v1beta1",
            )
            status = str(getattr(interaction, "status", "completed")).lower()
            if status in {"completed", "requires_action"}:
                return self._to_result(interaction, fallback_model="gemini-4-carbon")
            if status in {"failed", "cancelled"}:
                raise RuntimeError(
                    f"Background interaction '{interaction_id}' ended with status='{status}'."
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Background interaction '{interaction_id}' timed out after {timeout_seconds}s."
                )
            await asyncio.sleep(poll_interval_seconds)


class MockInteractionsBackend:
    """Deterministic in-memory mock backend for zero-cost local development and tests."""

    def __init__(self, *, simulate_revision: bool = False) -> None:
        self.simulate_revision = simulate_revision
        self.calls: list[dict[str, Any]] = []
        self._background_results: dict[str, InteractionResult] = {}
        self._verify_attempts = 0

    async def create(
        self,
        *,
        model: str,
        input_payload: Any,
        thinking_level: ThinkingLevel,
        system_instruction: str | None = None,
        previous_interaction_id: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_schema: type[BaseModel] | None = None,
        store: bool = True,
        background: bool = False,
    ) -> InteractionResult:
        validate_generation_config(model, {"thinking_level": thinking_level})
        interaction_id = f"mock_{model.replace('-', '_')}_{uuid.uuid4().hex[:8]}"
        self.calls.append(
            {
                "interaction_id": interaction_id,
                "model": model,
                "thinking_level": thinking_level,
                "previous_interaction_id": previous_interaction_id,
                "store": store,
                "background": background,
                "schema": response_schema.__name__ if response_schema else None,
            }
        )

        # 1. Neon Planner
        if response_schema is ExecutionPlan:
            plan = ExecutionPlan(
                goal=str(input_payload).splitlines()[1] if "\n" in str(input_payload) else str(input_payload),
                steps=[
                    PlanStep(
                        step_number=1,
                        title="Scaffold API contracts and schemas",
                        owner="worker",
                        worker_slot="Worker A",
                        allowed_files=["src/api/schemas.py"],
                        instructions="Define request/response Pydantic models.",
                        acceptance_check="pytest tests/api/test_schemas.py passes",
                    ),
                    PlanStep(
                        step_number=2,
                        title="Implement endpoint handlers and tests",
                        owner="worker",
                        worker_slot="Worker B",
                        allowed_files=["src/api/**", "tests/api/**"],
                        instructions="Implement endpoint handlers and unit tests.",
                        acceptance_check="pytest tests/api/ passes with 0 failures",
                    ),
                    PlanStep(
                        step_number=3,
                        title="Add observability and error middleware",
                        owner="worker",
                        worker_slot="Worker C",
                        allowed_files=["src/middleware/**"],
                        instructions="Add structured logging and HTTP 400/500 mapping.",
                        acceptance_check="Health and error routes return structured JSON",
                    ),
                    PlanStep(
                        step_number=4,
                        title="Design storage migration architecture",
                        owner="deep_job",
                        worker_slot="Deep Worker (Carbon)",
                        allowed_files=[],
                        instructions="Map dependencies, compare two approaches, and produce staged rollout.",
                        acceptance_check="At least 2 approaches compared with rollback checks",
                    ),
                ],
                assumptions=[
                    "All workers execute on the same stored interaction thread via previous_interaction_id.",
                    "Carbon does not edit files directly; it outputs a staged architectural design.",
                ],
            )
            return InteractionResult(
                interaction_id=interaction_id,
                model=model,
                status="completed",
                text=plan.model_dump_json(indent=2),
            )

        # 2. Hydrogen Scoped Worker
        if response_schema is StepReport:
            text_in = str(input_payload)
            step_num = 1
            for candidate in (1, 2, 3, 4, 5, 6):
                if f"Do step {candidate} " in text_in:
                    step_num = candidate
                    break
            is_revision = "REVISION REQUIRED BY VERIFIER" in text_in
            report = StepReport(
                step=step_num,
                files_changed=[f"src/step_{step_num}_impl.py", f"tests/test_step_{step_num}.py"],
                commands_run=[f"pytest tests/test_step_{step_num}.py"],
                result="pass",
                notes=(
                    f"Applied verifier revision fix for step {step_num}; all checks pass."
                    if is_revision
                    else f"Completed scoped step {step_num} on {model} ({thinking_level})."
                ),
            )
            return InteractionResult(
                interaction_id=interaction_id,
                model=model,
                status="completed",
                text=report.model_dump_json(indent=2),
            )

        # 3. Carbon Deep Long-Horizon Worker (background=True)
        if response_schema is DeepJobDesign:
            design = DeepJobDesign(
                step=4,
                dependencies=[
                    "src/api/schemas.py (schema contract v2)",
                    "Cloud SQL / BigQuery dual-write adapter",
                    "Backfill worker queue",
                ],
                approaches=[
                    ApproachComparison(
                        name="Expand-and-contract dual-write",
                        pros=["Zero downtime", "Reversible rollback before cutover"],
                        cons=["Temporary double storage cost", "Requires reconciliation job"],
                        risk_level="low",
                    ),
                    ApproachComparison(
                        name="Offline maintenance-window dump & restore",
                        pros=["Simple implementation", "Single schema version"],
                        cons=["Requires write freeze", "High blast radius on large tables"],
                        risk_level="high",
                    ),
                ],
                recommended_approach="Expand-and-contract dual-write",
                stages=[
                    DeepJobStage(
                        stage_number=1,
                        title="Expand schema & enable shadow writes",
                        description="Deploy additive columns/tables and mirror writes asynchronously.",
                        acceptance_check="Parity diff < 0.01% across 24h shadow traffic.",
                    ),
                    DeepJobStage(
                        stage_number=2,
                        title="Backfill historical rows & switch reads",
                        description="Run idempotent backfill chunks, then flip read feature flag.",
                        acceptance_check="P99 read latency stays within 5% of baseline.",
                    ),
                ],
                assumptions_that_change_plan=[
                    "If table size exceeds 5 TB, switch backfill to partitioned BigQuery export.",
                    "If strict linearizable reads are required during cutover, add short write fence.",
                ],
            )
            completed = InteractionResult(
                interaction_id=interaction_id,
                model=model,
                status="completed",
                text=design.model_dump_json(indent=2),
            )
            if background:
                self._background_results[interaction_id] = completed
                return InteractionResult(
                    interaction_id=interaction_id,
                    model=model,
                    status="in_progress",
                    text="",
                )
            return completed

        # 4. Neon Verifier — first emits an `update` tool call, then returns VerificationReport
        if response_schema is VerificationReport:
            if not isinstance(input_payload, list):
                return InteractionResult(
                    interaction_id=interaction_id,
                    model=model,
                    status="requires_action",
                    text="",
                    function_calls=[
                        FunctionCallItem(
                            call_id=f"call_update_{uuid.uuid4().hex[:6]}",
                            name="update",
                            arguments={
                                "previous_step": "Joined parallel Hydrogen workers and Carbon deep job",
                                "plan": "4-step execution plan verified against acceptance checks",
                                "next_step": "Emit VerificationReport (pass or revise)",
                            },
                        )
                    ],
                )

            self._verify_attempts += 1
            if self.simulate_revision and self._verify_attempts == 1:
                report_v = VerificationReport(
                    overall_verdict="revise",
                    step_verdicts=[
                        StepVerification(step_number=1, verdict="pass"),
                        StepVerification(
                            step_number=2,
                            verdict="revise",
                            exact_fix="Add edge-case test for HTTP 422 invalid payload in tests/api/.",
                        ),
                        StepVerification(step_number=3, verdict="pass"),
                        StepVerification(step_number=4, verdict="pass"),
                    ],
                    summary="Step 2 requires one missing edge-case test before final approval.",
                )
            else:
                report_v = VerificationReport(
                    overall_verdict="pass",
                    step_verdicts=[
                        StepVerification(step_number=1, verdict="pass"),
                        StepVerification(step_number=2, verdict="pass"),
                        StepVerification(step_number=3, verdict="pass"),
                        StepVerification(step_number=4, verdict="pass"),
                    ],
                    summary="All worker steps and the Carbon deep design passed verification.",
                )
            return InteractionResult(
                interaction_id=interaction_id,
                model=model,
                status="completed",
                text=report_v.model_dump_json(indent=2),
            )

        return InteractionResult(
            interaction_id=interaction_id,
            model=model,
            status="completed",
            text=json.dumps({"ok": True}),
        )

    async def poll_until_complete(
        self,
        interaction_id: str,
        *,
        poll_interval_seconds: float,
        timeout_seconds: float,
    ) -> InteractionResult:
        await asyncio.sleep(0)
        if interaction_id not in self._background_results:
            raise KeyError(f"Unknown mock background interaction '{interaction_id}'.")
        return self._background_results[interaction_id]


async def run_tool_loop_for_schema(
    backend: InteractionsBackend,
    dispatcher: ToolDispatcher,
    *,
    model: str,
    input_payload: Any,
    thinking_level: ThinkingLevel,
    response_schema: type[TModel],
    system_instruction: str | None = None,
    previous_interaction_id: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    store: bool = True,
    max_tool_turns: int = 4,
) -> tuple[InteractionResult, TModel]:
    """Run an interaction with tool-calling turns until structured output is returned."""
    result = await backend.create(
        model=model,
        input_payload=input_payload,
        thinking_level=thinking_level,
        system_instruction=system_instruction,
        previous_interaction_id=previous_interaction_id,
        tools=tools,
        response_schema=response_schema,
        store=store,
    )

    for _ in range(max_tool_turns):
        if not result.function_calls:
            break
        fn_results, should_stop = dispatcher.execute_parallel_batch(result.function_calls)
        result = await backend.create(
            model=model,
            input_payload=fn_results,
            thinking_level=thinking_level,
            system_instruction=system_instruction,
            previous_interaction_id=result.interaction_id,
            tools=tools,
            response_schema=response_schema,
            store=store,
        )
        if should_stop:
            break

    parsed = response_schema.model_validate_json(result.text)
    return result, parsed
