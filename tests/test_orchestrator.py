"""Automated tests for Gemini 4 guardrails, tools, and the three-seat orchestrator."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from gemini4_team.client import MockInteractionsBackend
from gemini4_team.config import (
    TeamConfig,
    validate_continuation_invariants,
    validate_generation_config,
    validate_thinking_level,
)
from gemini4_team.orchestrator import AgentTeamOrchestrator
from gemini4_team.server import app
from gemini4_team.tools import FunctionCallItem, ToolDispatcher


def test_thinking_level_guardrails() -> None:
    assert validate_thinking_level("gemini-4-neon", "XHIGH") == "XHIGH"
    assert validate_thinking_level("gemini-4-hydrogen", "MEDIUM") == "MEDIUM"
    assert validate_thinking_level("gemini-4-carbon", "HIGH") == "HIGH"

    # Carbon has no XHIGH (Slide 4, rule 02)
    with pytest.raises(ValueError, match="does not support thinking_level='XHIGH'"):
        validate_thinking_level("gemini-4-carbon", "XHIGH")

    # MINIMAL returns HTTP 400 on all Gemini 4 models (Slide 1)
    for model in ("gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon"):
        with pytest.raises(ValueError, match="forbidden"):
            validate_thinking_level(model, "MINIMAL")


def test_generation_config_rejects_deprecated_fields() -> None:
    with pytest.raises(ValueError, match="thinking_budget"):
        validate_generation_config("gemini-4-hydrogen", {"thinking_budget": 1024})

    with pytest.raises(ValueError, match="temperature"):
        validate_generation_config("gemini-4-neon", {"temperature": 0.2})

    valid = validate_generation_config("gemini-4-hydrogen", {"thinking_level": "MEDIUM"})
    assert valid == {"thinking_level": "medium"}


def test_continuation_invariants_reject_drift() -> None:
    base = {
        "model": "gemini-4-carbon",
        "system_instruction": "deep worker",
        "tools": None,
        "thinking_level": "medium",
    }
    validate_continuation_invariants(base, dict(base))

    drifted = {**base, "thinking_level": "high"}
    with pytest.raises(ValueError, match="Continuation segment changed"):
        validate_continuation_invariants(base, drifted)


def test_parallel_tool_dispatcher_preserves_order_and_stops_after_two_failures() -> None:
    dispatcher = ToolDispatcher(max_consecutive_failures=2)
    calls = [
        FunctionCallItem(
            call_id="c1",
            name="update",
            arguments={
                "previous_step": "plan",
                "plan": "3 steps",
                "next_step": "run workers",
            },
        ),
        FunctionCallItem(call_id="c2", name="missing_tool", arguments={}),
        FunctionCallItem(call_id="c3", name="missing_tool", arguments={}),
    ]
    results, should_stop = dispatcher.execute_parallel_batch(calls)

    assert [r["call_id"] for r in results] == ["c1", "c2", "c3"]
    assert [r["name"] for r in results] == ["update", "missing_tool", "missing_tool"]
    assert all(r["type"] == "function_result" for r in results)
    assert len(dispatcher.state_log) == 1
    assert should_stop is True


async def test_orchestrator_three_seat_happy_path() -> None:
    backend = MockInteractionsBackend(simulate_revision=False)
    orchestrator = AgentTeamOrchestrator(
        config=TeamConfig(),
        backend=backend,
    )
    answer = await orchestrator.run("Build billing API and design storage migration")

    assert answer.verification.overall_verdict == "pass"
    assert answer.revision_rounds == 0
    assert len(answer.plan.steps) == 4
    assert len(answer.step_reports) == 3
    assert len(answer.deep_job_designs) == 1
    assert len(answer.state_log) == 1

    # Verify every Hydrogen and Carbon call chained previous_interaction_id = plan_id
    worker_and_carbon_calls = [
        c for c in backend.calls if c["model"] in {"gemini-4-hydrogen", "gemini-4-carbon"}
    ]
    assert len(worker_and_carbon_calls) == 4
    assert all(c["previous_interaction_id"] == answer.plan_interaction_id for c in worker_and_carbon_calls)

    # Verify Carbon ran in background=True mode (Slide 4, rule 03)
    carbon_calls = [c for c in backend.calls if c["model"] == "gemini-4-carbon"]
    assert len(carbon_calls) == 1
    assert carbon_calls[0]["background"] is True


async def test_orchestrator_revision_loop_retries_only_failed_step() -> None:
    backend = MockInteractionsBackend(simulate_revision=True)
    orchestrator = AgentTeamOrchestrator(
        config=TeamConfig(max_revision_rounds=2),
        backend=backend,
    )
    answer = await orchestrator.run("Build billing API with strict validation")

    assert answer.verification.overall_verdict == "pass"
    assert answer.revision_rounds == 1
    step2 = next(r for r in answer.step_reports if r.step == 2)
    assert "Applied verifier revision fix" in step2.notes
    # 3 initial Hydrogen calls + 1 targeted revision retry = 4 Hydrogen calls
    hydrogen_calls = [c for c in backend.calls if c["model"] == "gemini-4-hydrogen"]
    assert len(hydrogen_calls) == 4


def test_fastapi_endpoints_in_mock_mode() -> None:
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert "gemini-4-neon" in health.json()["models"]

    resp = client.post(
        "/run",
        json={"task": "Test cloud run frontend", "mock": True, "simulate_revision": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["verification"]["overall_verdict"] == "pass"
    assert body["revision_rounds"] == 1
