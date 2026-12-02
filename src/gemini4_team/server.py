"""FastAPI frontend service ready for Google Cloud Run (Fig. 1: Frontend · Cloud Run service)."""

from __future__ import annotations

import os

from fastapi import FastAPI
from pydantic import BaseModel, Field

from gemini4_team.config import MODEL_REGISTRY, TeamConfig
from gemini4_team.orchestrator import AgentTeamOrchestrator
from gemini4_team.schemas import FinalAnswer

app = FastAPI(
    title="Gemini 4 Agent Team Service",
    version="0.1.0",
    description="Three-seat AI agent orchestrator: Gemini 4 Neon + Hydrogen + Carbon.",
)


class RunTaskRequest(BaseModel):
    task: str = Field(..., min_length=3, description="High-level task prompt.")
    files: dict[str, str] | None = Field(
        default=None,
        description="Optional map of filename -> UTF-8 content attached to the prompt.",
    )
    mock: bool = Field(
        default=False,
        description="Set true to test the orchestration pipeline without calling the Gemini API.",
    )
    simulate_revision: bool = Field(
        default=False,
        description="Only used when mock=true; simulates a Neon revise -> Hydrogen retry loop.",
    )


@app.get("/health")
async def health() -> dict[str, object]:
    config = TeamConfig.from_env()
    return {
        "status": "ok",
        "region": config.region,
        "models": list(MODEL_REGISTRY.keys()),
    }


@app.post("/run", response_model=FinalAnswer)
async def run_task(req: RunTaskRequest) -> FinalAnswer:
    config = TeamConfig.from_env()
    use_mock = req.mock or os.getenv("GEMINI4_FORCE_MOCK", "false").lower() == "true"
    orchestrator = AgentTeamOrchestrator(
        config=config,
        mock=use_mock,
        simulate_revision=req.simulate_revision,
    )
    return await orchestrator.run(req.task, files=req.files)
