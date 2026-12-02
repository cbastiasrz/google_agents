"""Three-seat Gemini 4 Agent Team package (Neon + Hydrogen + Carbon)."""

from gemini4_team.config import MODEL_REGISTRY, TeamConfig
from gemini4_team.orchestrator import AgentTeamOrchestrator

__all__ = ["AgentTeamOrchestrator", "MODEL_REGISTRY", "TeamConfig"]
