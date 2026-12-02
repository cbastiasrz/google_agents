"""Rich CLI entrypoint for running the Gemini 4 three-seat Agent Team."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from gemini4_team.config import MODEL_REGISTRY, TeamConfig
from gemini4_team.orchestrator import AgentTeamOrchestrator
from gemini4_team.schemas import FinalAnswer

console = Console()


def _load_files(paths: list[str]) -> dict[str, str]:
    loaded: dict[str, str] = {}
    for raw_path in paths:
        p = Path(raw_path)
        if not p.is_file():
            raise FileNotFoundError(f"Attached file not found: {raw_path}")
        loaded[str(p)] = p.read_text(encoding="utf-8")
    return loaded


def _render_result(answer: FinalAnswer) -> None:
    console.print(
        Panel.fit(
            f"[bold cyan]Task:[/bold cyan] {answer.task}\n"
            f"[bold]Plan Interaction ID:[/bold] {answer.plan_interaction_id}\n"
            f"[bold]Overall Verdict:[/bold] [green]{answer.verification.overall_verdict.upper()}[/green] "
            f"(revision rounds: {answer.revision_rounds})",
            title="Gemini 4 Agent Team · Result",
        )
    )

    plan_table = Table(title="Execution Plan (Gemini 4 Neon)")
    plan_table.add_column("#", justify="right", style="cyan")
    plan_table.add_column("Seat", style="magenta")
    plan_table.add_column("Step", style="white")
    plan_table.add_column("Allowed Files", style="dim")
    for step in answer.plan.steps:
        plan_table.add_row(
            str(step.step_number),
            f"{step.worker_slot} ({step.owner})",
            step.title,
            ", ".join(step.allowed_files) or "(no edits)",
        )
    console.print(plan_table)

    if answer.step_reports:
        rep_table = Table(title="Worker StepReports (Gemini 4 Hydrogen)")
        rep_table.add_column("Step", justify="right")
        rep_table.add_column("Result")
        rep_table.add_column("Files Changed")
        rep_table.add_column("Notes")
        for rep in answer.step_reports:
            color = "green" if rep.result == "pass" else "red"
            rep_table.add_row(
                str(rep.step),
                f"[{color}]{rep.result}[/{color}]",
                ", ".join(rep.files_changed),
                rep.notes,
            )
        console.print(rep_table)

    if answer.deep_job_designs:
        for design in answer.deep_job_designs:
            console.print(
                Panel(
                    f"[bold]Recommended approach:[/bold] {design.recommended_approach}\n"
                    f"[bold]Dependencies:[/bold] {', '.join(design.dependencies)}\n"
                    f"[bold]Stages:[/bold] {len(design.stages)}\n"
                    f"[bold]Assumptions that change plan:[/bold]\n- "
                    + "\n- ".join(design.assumptions_that_change_plan),
                    title=f"Deep Worker Design (Gemini 4 Carbon · Step {design.step})",
                    border_style="red",
                )
            )

    if answer.state_log:
        log_table = Table(title="State Log (`update` tool)")
        log_table.add_column("Previous Step")
        log_table.add_column("Plan")
        log_table.add_column("Next Step")
        for item in answer.state_log:
            log_table.add_row(item.previous_step, item.plan, item.next_step)
        console.print(log_table)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemini4-team",
        description="Run the Gemini 4 three-seat AI Agent Team (Neon + Hydrogen + Carbon).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Execute a task through the three-seat orchestrator.")
    run_cmd.add_argument("task", help="Task prompt for Gemini 4 Neon to plan and coordinate.")
    run_cmd.add_argument(
        "--files",
        nargs="*",
        default=[],
        help="Optional local files to attach to the task context.",
    )
    run_cmd.add_argument(
        "--mock",
        action="store_true",
        help="Run with the local deterministic mock backend (no API key or tokens used).",
    )
    run_cmd.add_argument(
        "--simulate-revision",
        action="store_true",
        help="With --mock, simulate Neon requesting one revision round from Hydrogen.",
    )
    run_cmd.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Print raw FinalAnswer JSON instead of Rich tables.",
    )

    sub.add_parser("models", help="Show the configured Gemini 4 three-seat model specs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "models":
        table = Table(title="Gemini 4 Three-Seat Registry")
        table.add_column("Model ID", style="cyan")
        table.add_column("Role")
        table.add_column("Default Thinking")
        table.add_column("Allowed Levels")
        table.add_column("Cost / 1M (in / out)")
        for spec in MODEL_REGISTRY.values():
            table.add_row(
                spec.model_id,
                spec.role,
                spec.default_thinking,
                " -> ".join(spec.allowed_thinking),
                f"${spec.input_cost_per_1m_usd:.2f} / ${spec.output_cost_per_1m_usd:.2f}",
            )
        console.print(table)
        return 0

    files = _load_files(args.files) if args.files else None
    config = TeamConfig.from_env()
    orchestrator = AgentTeamOrchestrator(
        config=config,
        mock=args.mock,
        simulate_revision=args.simulate_revision,
        workspace_root=Path.cwd(),
    )
    answer = asyncio.run(orchestrator.run(args.task, files=files))

    if args.output_json:
        print(answer.model_dump_json(indent=2))
    else:
        _render_result(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
