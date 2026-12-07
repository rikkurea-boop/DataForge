from __future__ import annotations

from dataforge_workbench.diagnostics.catalog import make_finding

_PLUGIN_OPERATION_PHASES = frozenset({
    "SPAWN", "REQUEST_WRITE", "RESPONSE_READ", "RESPONSE_VALIDATE",
    "OPERATION_COMPLETE", "TEARDOWN", "REAP",
})
_PLUGIN_PROTOCOL_STAGES = frozenset({
    "MANIFEST_VALIDATION", "REGISTRY_VERIFICATION", "CHILD_SPAWN",
    "READY_REQUEST_WRITE", "READY_RESPONSE_READ", "READY_RESPONSE_VALIDATE",
    "HEALTH_REQUEST_WRITE", "HEALTH_RESPONSE_READ", "HEALTH_RESPONSE_VALIDATE",
    "OPERATION_REQUEST_WRITE", "OPERATION_RESPONSE_READ", "OPERATION_RESPONSE_VALIDATE",
    "STDIN_EOF", "STDOUT_DRAIN", "CHILD_REAP",
})
_PLUGIN_TEARDOWN_CLASSES = frozenset({
    "CLEAN_EXIT", "PEER_ALREADY_EXITED_CLEANLY", "PEER_EXITED_NONZERO",
    "PEER_CLOSED_DURING_EOF", "FORCED_REAP",
})
_PLUGIN_TIMEOUT_STAGES = frozenset({
    "HANDSHAKE_WRITE", "HANDSHAKE_READ", "REQUEST_WRITE", "RESPONSE_READ",
    "STDIN_CLOSE", "STDOUT_DRAIN", "STDERR_DRAIN", "WAIT", "TERM", "KILL", "REAP",
})
_PLUGIN_FAILURE_CLASSES = frozenset({
    "TIMEOUT", "PROTOCOL", "CHILD_EXIT", "IO", "OUTPUT_LIMIT", "CANCELLED",
})


class ProtocolFault(Exception):
    """A safe, stable protocol failure with no untrusted detail attached."""

    __slots__ = ("_plugin_details", "code")

    def __init__(self, code: str, *, plugin_details: dict[str, object] | None = None) -> None:
        self.code = code
        self._plugin_details = self._safe_plugin_details(plugin_details) if code == "DF910" else None
        super().__init__(code)

    @staticmethod
    def _safe_plugin_details(details: dict[str, object] | None) -> dict[str, object] | None:
        if not isinstance(details, dict):
            return None
        exit_code = details.get("child_exit_code")
        operation_phase = details.get("operation_phase")
        protocol_stage = details.get("protocol_stage")
        teardown_class = details.get("teardown_class")
        timeout_stage = details.get("timeout_stage")
        failure_class = details.get("failure_class")
        safe = {
            "response_received": details.get("response_received") is True,
            "response_valid": details.get("response_valid") is True,
            "operation_completed": details.get("operation_completed") is True,
            "operation_phase": (
                operation_phase
                if type(operation_phase) is str and operation_phase in _PLUGIN_OPERATION_PHASES else None
            ),
            "protocol_stage": (
                protocol_stage
                if type(protocol_stage) is str and protocol_stage in _PLUGIN_PROTOCOL_STAGES else None
            ),
            "child_spawn_attempted": details.get("child_spawn_attempted") is True,
            "child_exit_code": (
                exit_code
                if type(exit_code) is int and -255 <= exit_code <= 65535 else None
            ),
            "teardown_class": (
                teardown_class
                if type(teardown_class) is str and teardown_class in _PLUGIN_TEARDOWN_CLASSES else None
            ),
        }
        if type(timeout_stage) is str and timeout_stage in _PLUGIN_TIMEOUT_STAGES:
            safe["timeout_stage"] = timeout_stage
        if type(failure_class) is str and failure_class in _PLUGIN_FAILURE_CLASSES:
            safe["failure_class"] = failure_class
        return safe

    def diagnostic(self) -> dict[str, object]:
        finding = make_finding(self.code)
        diagnostic: dict[str, object] = {
            "code": finding.code,
            "severity": finding.severity.name,
            "summary": finding.safe_summary,
        }
        if self._plugin_details is not None:
            diagnostic["details"] = self._plugin_details
        return diagnostic
