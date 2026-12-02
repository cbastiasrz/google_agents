"""Structured output schemas (response_schema / response_format) for the Gemini 4 team."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PlanStep(BaseModel):
    step_number: int = Field(..., ge=1, description="1-based step index.")
    title: str = Field(..., description="Short action title for this step.")
    owner: Literal["worker", "deep_job"] = Field(
        ...,
        description="Use 'worker' for scoped Hydrogen execution, 'deep_job' for Carbon.",
    )
    worker_slot: str = Field(
        default="Worker A",
        description="Assigned seat label, e.g. 'Worker A', 'Worker B', or 'Deep Worker (Carbon)'.",
    )
    allowed_files: list[str] = Field(
        default_factory=list,
        description="File paths or globs this step is allowed to touch.",
    )
    instructions: str = Field(..., description="Scoped instructions for this step only.")
    acceptance_check: str = Field(
        ..., description="Concrete check that proves this step is done."
    )


class ExecutionPlan(BaseModel):
    goal: str = Field(..., description="Restated user task goal.")
    steps: list[PlanStep] = Field(
        ...,
        min_length=3,
        max_length=6,
        description="Numbered plan of 3 to 6 steps.",
    )
    assumptions: list[str] = Field(default_factory=list)


class StepReport(BaseModel):
    """Exact worker return contract from Slide 3 (Gemini 4 Hydrogen)."""

    step: int = Field(..., ge=1, description="Step number executed.")
    files_changed: list[str] = Field(default_factory=list)
    commands_run: list[str] = Field(default_factory=list)
    result: Literal["pass", "fail"]
    notes: str = Field(..., description="Concise summary of outcome or failure details.")


class ApproachComparison(BaseModel):
    name: str
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)
    risk_level: Literal["low", "medium", "high"] = "medium"


class DeepJobStage(BaseModel):
    stage_number: int = Field(..., ge=1)
    title: str
    description: str
    acceptance_check: str


class DeepJobDesign(BaseModel):
    """Exact deep-worker return contract from Slide 4 (Gemini 4 Carbon)."""

    step: int = Field(..., ge=1)
    dependencies: list[str] = Field(default_factory=list)
    approaches: list[ApproachComparison] = Field(..., min_length=2)
    recommended_approach: str
    stages: list[DeepJobStage] = Field(..., min_length=1)
    assumptions_that_change_plan: list[str] = Field(default_factory=list)


class StateUpdate(BaseModel):
    """Structured state-log payload recorded via the `update` tool (Slide 2, rule 04)."""

    previous_step: str
    plan: str
    next_step: str


class StepVerification(BaseModel):
    step_number: int = Field(..., ge=1)
    verdict: Literal["pass", "revise"]
    exact_fix: str = Field(
        default="",
        description="If verdict is 'revise', the exact fix required by the worker.",
    )


class VerificationReport(BaseModel):
    overall_verdict: Literal["pass", "revise"]
    step_verdicts: list[StepVerification]
    summary: str


class FinalAnswer(BaseModel):
    """Top-level structured output returned by the orchestrator (Slide 1, step 5)."""

    task: str
    plan_interaction_id: str
    plan: ExecutionPlan
    step_reports: list[StepReport]
    deep_job_designs: list[DeepJobDesign]
    verification: VerificationReport
    state_log: list[StateUpdate]
    revision_rounds: int = 0
    final_summary: str
