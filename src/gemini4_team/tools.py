"""Tool declarations and clean parallel function-result dispatcher.

Implements the Gemini 4 function-calling rules from Slides 1-3:
1. Log state through the `update` tool (`previous_step`, `plan`, `next_step`) instead of loose text.
2. Return tool outputs inside `function_result` (never as a new user turn).
3. Keep parallel calls clean: preserve matching `call_id`, `name`, and order in one turn.
4. Track consecutive tool failures per worker and stop after 2 failures (Slide 3 worker prompt).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gemini4_team.schemas import StateUpdate

UPDATE_TOOL_DECLARATION: dict[str, Any] = {
    "type": "function",
    "name": "update",
    "description": (
        "Log structured orchestrator state transitions (previous_step, plan, next_step) "
        "before invoking downstream actions or verifying results."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "previous_step": {
                "type": "string",
                "description": "What just finished in the previous turn or stage.",
            },
            "plan": {
                "type": "string",
                "description": "Current active plan summary or revision status.",
            },
            "next_step": {
                "type": "string",
                "description": "The immediate next action to take.",
            },
        },
        "required": ["previous_step", "plan", "next_step"],
    },
}


READ_FILE_TOOL_DECLARATION: dict[str, Any] = {
    "type": "function",
    "name": "read_workspace_file",
    "description": "Read a UTF-8 text file inside the configured workspace root.",
    "parameters": {
        "type": "object",
        "properties": {
            "relative_path": {
                "type": "string",
                "description": "Path relative to the workspace root.",
            }
        },
        "required": ["relative_path"],
    },
}


@dataclass
class FunctionCallItem:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolExecutionResult:
    """Result payload formatted strictly as an Interactions API `function_result`."""

    call_id: str
    name: str
    payload: dict[str, Any]
    is_error: bool = False

    def to_interaction_input(self) -> dict[str, Any]:
        return {
            "type": "function_result",
            "name": self.name,
            "call_id": self.call_id,
            "is_error": self.is_error,
            "result": [{"type": "text", "text": json.dumps(self.payload, ensure_ascii=False)}],
        }


@dataclass
class ToolDispatcher:
    """Executes declared tools while preserving call order, IDs, and failure limits."""

    workspace_root: Path | None = None
    max_consecutive_failures: int = 2
    state_log: list[StateUpdate] = field(default_factory=list)
    _handlers: dict[str, Callable[..., dict[str, Any]]] = field(default_factory=dict)
    _consecutive_failures: int = 0

    def __post_init__(self) -> None:
        self._handlers["update"] = self._handle_update
        self._handlers["read_workspace_file"] = self._handle_read_file

    def register(self, name: str, handler: Callable[..., dict[str, Any]]) -> None:
        self._handlers[name] = handler

    def _handle_update(
        self,
        previous_step: str,
        plan: str,
        next_step: str,
    ) -> dict[str, Any]:
        entry = StateUpdate(
            previous_step=previous_step,
            plan=plan,
            next_step=next_step,
        )
        self.state_log.append(entry)
        return {"recorded": True, "state_log_length": len(self.state_log)}

    def _handle_read_file(self, relative_path: str) -> dict[str, Any]:
        if self.workspace_root is None:
            raise RuntimeError("No workspace_root configured for read_workspace_file.")
        root = self.workspace_root.resolve()
        target = (root / relative_path).resolve()
        if root not in target.parents and target != root:
            raise PermissionError(f"Path '{relative_path}' escapes workspace root.")
        if not target.is_file():
            raise FileNotFoundError(f"File not found: '{relative_path}'.")
        return {"path": relative_path, "content": target.read_text(encoding="utf-8")}

    def execute_parallel_batch(
        self,
        calls: list[FunctionCallItem],
    ) -> tuple[list[dict[str, Any]], bool]:
        """Execute all calls from a model turn, preserving exact id, name, and order.

        Returns:
            (function_result_blocks, should_stop_due_to_failures)
        """
        results: list[dict[str, Any]] = []
        should_stop = False

        for call in calls:
            handler = self._handlers.get(call.name)
            if handler is None:
                self._consecutive_failures += 1
                item = ToolExecutionResult(
                    call_id=call.call_id,
                    name=call.name,
                    payload={"error": f"Unknown tool '{call.name}'"},
                    is_error=True,
                )
            else:
                try:
                    output = handler(**call.arguments)
                    self._consecutive_failures = 0
                    item = ToolExecutionResult(
                        call_id=call.call_id,
                        name=call.name,
                        payload=output,
                        is_error=False,
                    )
                except Exception as exc:  # noqa: BLE001
                    self._consecutive_failures += 1
                    item = ToolExecutionResult(
                        call_id=call.call_id,
                        name=call.name,
                        payload={"error": str(exc)},
                        is_error=True,
                    )

            results.append(item.to_interaction_input())
            if self._consecutive_failures >= self.max_consecutive_failures:
                should_stop = True

        return results, should_stop
