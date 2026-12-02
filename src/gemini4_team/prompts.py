"""Official role prompts adapted directly from the Gemini 4 Agents guide (Slides 2-4)."""

from __future__ import annotations

from gemini4_team.schemas import DeepJobDesign, ExecutionPlan, PlanStep, StepReport

NEON_PLANNER_SYSTEM_PROMPT = (
    "You are the planner. Read the task and the attached files, then write a numbered plan "
    "of 3 to 6 steps. For each step name the owner (worker or deep_job), the files it may "
    "touch and the check that proves it done. When workers report, verify each step and "
    "answer pass or revise with the exact fix."
)

NEON_VERIFIER_SYSTEM_PROMPT = (
    "You are the verifier (Gemini 4 Neon). You receive the original plan, the state updates, "
    "all Hydrogen worker StepReports, and any Carbon DeepJobDesigns. "
    "Verify each step strictly against its acceptance_check. "
    "Answer 'pass' only when every check is satisfied, or 'revise' with the exact fix for "
    "each failing step. Before finalizing, record your transition via the `update` tool."
)


def build_planner_input(task: str, files: dict[str, str] | None = None) -> str:
    sections = [f"Task:\n{task}"]
    if files:
        file_blocks = [
            f"### File: {path}\n```\n{content}\n```" for path, content in files.items()
        ]
        sections.append("Attached files:\n" + "\n\n".join(file_blocks))
    sections.append(
        "Produce a structured ExecutionPlan JSON with 3 to 6 steps. "
        "Assign routine scoped implementation/testing steps to owner='worker' (Hydrogen) "
        "and the single hardest architectural/long-horizon step (if any) to owner='deep_job' (Carbon)."
    )
    return "\n\n".join(sections)


def build_hydrogen_worker_prompt(
    step: PlanStep,
    revision_fix: str | None = None,
) -> str:
    """Slide 3 'Try this · worker prompt' template."""
    allowed = ", ".join(step.allowed_files) if step.allowed_files else "(read-only / no file edits)"
    lines = [
        f"You are {step.worker_slot}. Do step {step.step_number} ({step.title}) of the plan and nothing else.",
        f"You may edit: {allowed}.",
        f"Instructions: {step.instructions}",
        f"Acceptance check: {step.acceptance_check}",
        (
            "Return JSON matching StepReport with step, files_changed, commands_run, "
            "result (pass or fail) and notes. "
            "If a tool call fails twice, stop and report what failed."
        ),
    ]
    if revision_fix:
        lines.append(f"REVISION REQUIRED BY VERIFIER — apply this exact fix:\n{revision_fix}")
    return "\n".join(lines)


def build_carbon_deep_job_prompt(step: PlanStep, files: dict[str, str] | None = None) -> str:
    """Slide 4 'Try this · deep-job prompt' template."""
    lines = [
        f"You are the deep worker. Use the repository files and the plan to design step {step.step_number}, {step.title}.",
        f"Instructions: {step.instructions}",
        f"Acceptance criteria: {step.acceptance_check}",
        (
            "Map dependencies, compare at least two approaches and return stages with an "
            "acceptance check for each. List every assumption that would change the plan. "
            "Do not edit files."
        ),
    ]
    if files:
        file_list = ", ".join(files.keys())
        lines.append(f"Reference files in context: {file_list}")
    return "\n".join(lines)


def build_verifier_input(
    plan: ExecutionPlan,
    step_reports: list[StepReport],
    deep_job_designs: list[DeepJobDesign],
) -> str:
    reports_json = "\n".join(r.model_dump_json(indent=2) for r in step_reports) or "[]"
    deep_json = "\n".join(d.model_dump_json(indent=2) for d in deep_job_designs) or "[]"
    return (
        f"Original plan:\n{plan.model_dump_json(indent=2)}\n\n"
        f"Worker StepReports:\n{reports_json}\n\n"
        f"Carbon DeepJobDesigns:\n{deep_json}\n\n"
        "First call the `update` tool to log previous_step, plan, and next_step. "
        "Then return the VerificationReport JSON with pass or revise (plus exact_fix) for every step."
    )
