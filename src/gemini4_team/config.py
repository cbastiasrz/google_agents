"""Gemini 4 three-seat agent configuration and API guardrails.

Encodes the official rules from Google Cloud's Gemini 4 Agents guide:
- Shared 1,048,576 token input+output budget across Neon, Hydrogen, and Carbon
- Implicit caching triggers on prefixes >= 4,096 tokens
- `thinking_budget` and `MINIMAL` thinking_level return HTTP 400
- `temperature` and sampling overrides are ignored/rejected (shape with response_schema)
- Carbon has no `XHIGH` thinking level; long decodes (>65,536 tokens) require v1beta1 + background=True
- Supported regions: global, us, eu
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

from dotenv import load_dotenv

load_dotenv()

ThinkingLevel = Literal["LOW", "MEDIUM", "HIGH", "XHIGH"]
Region = Literal["global", "us", "eu"]

SHARED_CONTEXT_BUDGET_TOKENS = 1_048_576
IMPLICIT_CACHE_MIN_PREFIX_TOKENS = 4_096
VALID_REGIONS: tuple[Region, ...] = ("global", "us", "eu")
FORBIDDEN_THINKING_LEVELS = frozenset({"MINIMAL"})
FORBIDDEN_CONFIG_KEYS = frozenset({"thinking_budget", "temperature"})


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    role: str
    default_thinking: ThinkingLevel
    allowed_thinking: tuple[ThinkingLevel, ...]
    input_cost_per_1m_usd: float
    output_cost_per_1m_usd: float
    cached_input_cost_per_1m_usd: float | None
    foreground_output_limit_streaming: int
    foreground_output_limit_non_streaming: int
    supports_background_long_decode: bool = False


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "gemini-4-neon": ModelSpec(
        model_id="gemini-4-neon",
        role="planner_and_verifier",
        default_thinking="HIGH",
        allowed_thinking=("LOW", "MEDIUM", "HIGH", "XHIGH"),
        input_cost_per_1m_usd=3.00,
        output_cost_per_1m_usd=15.00,
        cached_input_cost_per_1m_usd=0.15,
        foreground_output_limit_streaming=65_536,
        foreground_output_limit_non_streaming=65_536,
    ),
    "gemini-4-hydrogen": ModelSpec(
        model_id="gemini-4-hydrogen",
        role="parallel_worker",
        default_thinking="HIGH",
        allowed_thinking=("LOW", "MEDIUM", "HIGH", "XHIGH"),
        input_cost_per_1m_usd=1.50,
        output_cost_per_1m_usd=7.50,
        cached_input_cost_per_1m_usd=None,
        foreground_output_limit_streaming=65_536,
        foreground_output_limit_non_streaming=65_536,
    ),
    "gemini-4-carbon": ModelSpec(
        model_id="gemini-4-carbon",
        role="deep_long_horizon_worker",
        default_thinking="MEDIUM",
        allowed_thinking=("LOW", "MEDIUM", "HIGH"),  # Carbon has NO XHIGH
        input_cost_per_1m_usd=4.00,
        output_cost_per_1m_usd=20.00,
        cached_input_cost_per_1m_usd=None,
        foreground_output_limit_streaming=65_536,
        foreground_output_limit_non_streaming=32_768,
        supports_background_long_decode=True,
    ),
}


def validate_thinking_level(model_id: str, thinking_level: str) -> ThinkingLevel:
    """Validate that a thinking level is supported by the target Gemini 4 model."""
    normalized = thinking_level.strip().upper()
    if normalized in FORBIDDEN_THINKING_LEVELS:
        raise ValueError(
            f"thinking_level='{normalized}' is forbidden on Gemini 4 (returns HTTP 400)."
        )
    spec = MODEL_REGISTRY.get(model_id)
    if spec is None:
        raise ValueError(
            f"Unknown model '{model_id}'. Expected one of: {', '.join(MODEL_REGISTRY)}"
        )
    if normalized not in spec.allowed_thinking:
        raise ValueError(
            f"Model '{model_id}' does not support thinking_level='{normalized}'. "
            f"Allowed levels: {', '.join(spec.allowed_thinking)}."
        )
    return normalized  # type: ignore[return-value]


def validate_generation_config(model_id: str, config: dict[str, Any]) -> dict[str, Any]:
    """Reject deprecated/unsupported Gemini 4 parameters before hitting the API."""
    for forbidden in FORBIDDEN_CONFIG_KEYS:
        if forbidden in config:
            raise ValueError(
                f"Parameter '{forbidden}' is not allowed on Gemini 4 "
                "(ignored or returns HTTP 400). Use thinking_level and response_schema instead."
            )
    if "thinking_level" in config and config["thinking_level"] is not None:
        validated = validate_thinking_level(model_id, str(config["thinking_level"]))
        config = {**config, "thinking_level": validated.lower()}
    return config


def validate_continuation_invariants(
    original: dict[str, Any],
    continuation: dict[str, Any],
) -> None:
    """Ensure model, system_instruction, tools, and thinking_level do not change across segments.

    Changing any of these between continuation segments returns HTTP 400.
    """
    locked_keys = ("model", "system_instruction", "tools", "thinking_level")
    for key in locked_keys:
        if original.get(key) != continuation.get(key):
            raise ValueError(
                f"Continuation segment changed '{key}'. "
                "Gemini 4 requires keeping model, system_instruction, tools, "
                "and thinking_level identical across continuation segments (otherwise HTTP 400)."
            )


@dataclass(frozen=True)
class TeamConfig:
    neon_model: str = "gemini-4-neon"
    hydrogen_model: str = "gemini-4-hydrogen"
    carbon_model: str = "gemini-4-carbon"

    neon_planner_thinking: ThinkingLevel = "HIGH"
    neon_verifier_thinking: ThinkingLevel = "HIGH"
    hydrogen_worker_thinking: ThinkingLevel = "MEDIUM"
    carbon_deep_thinking: ThinkingLevel = "MEDIUM"

    max_revision_rounds: int = 2
    carbon_poll_interval_seconds: float = 3.0
    carbon_background_timeout_seconds: float = 600.0
    region: Region = "global"

    use_vertexai: bool = False
    gcp_project: str | None = None
    gemini_api_key: str | None = None

    def __post_init__(self) -> None:
        validate_thinking_level(self.neon_model, self.neon_planner_thinking)
        validate_thinking_level(self.neon_model, self.neon_verifier_thinking)
        validate_thinking_level(self.hydrogen_model, self.hydrogen_worker_thinking)
        validate_thinking_level(self.carbon_model, self.carbon_deep_thinking)
        if self.region not in VALID_REGIONS:
            raise ValueError(
                f"Invalid region '{self.region}'. Expected one of: {', '.join(VALID_REGIONS)}"
            )

    @classmethod
    def from_env(cls) -> TeamConfig:
        region_raw = os.getenv("GOOGLE_CLOUD_LOCATION", "global").strip().lower()
        return cls(
            neon_model=os.getenv("GEMINI_NEON_MODEL", "gemini-4-neon"),
            hydrogen_model=os.getenv("GEMINI_HYDROGEN_MODEL", "gemini-4-hydrogen"),
            carbon_model=os.getenv("GEMINI_CARBON_MODEL", "gemini-4-carbon"),
            neon_planner_thinking=os.getenv("NEON_PLANNER_THINKING", "HIGH").upper(),  # type: ignore[arg-type]
            neon_verifier_thinking=os.getenv("NEON_VERIFIER_THINKING", "HIGH").upper(),  # type: ignore[arg-type]
            hydrogen_worker_thinking=os.getenv("HYDROGEN_WORKER_THINKING", "MEDIUM").upper(),  # type: ignore[arg-type]
            carbon_deep_thinking=os.getenv("CARBON_DEEP_THINKING", "MEDIUM").upper(),  # type: ignore[arg-type]
            max_revision_rounds=int(os.getenv("MAX_REVISION_ROUNDS", "2")),
            carbon_poll_interval_seconds=float(
                os.getenv("CARBON_POLL_INTERVAL_SECONDS", "3.0")
            ),
            carbon_background_timeout_seconds=float(
                os.getenv("CARBON_BACKGROUND_TIMEOUT_SECONDS", "600.0")
            ),
            region=region_raw,  # type: ignore[arg-type]
            use_vertexai=os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "false").lower()
            in {"1", "true", "yes"},
            gcp_project=os.getenv("GOOGLE_CLOUD_PROJECT"),
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
        )
