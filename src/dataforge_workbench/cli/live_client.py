"""Stdlib-only client for the DataForge Desktop Live Sync IPC server (`dataforge.live.v1`)."""

from __future__ import annotations

import json
import os
import socket
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

LIVE_PROTOCOL = "dataforge.live.v1"

_JOB_DONE_OK = frozenset({"COMPLETE", "SUCCEEDED", "COMPLETED", "PARTIAL"})
_JOB_DONE_ERR = frozenset({"FAILED", "ERROR"})
_JOB_DONE_CANCEL = frozenset({"CANCELLED", "CANCELED", "ABORTED"})

_RUN_DONE_OK = frozenset(
    {"completed", "succeeded", "ready_for_colab_notebook", "pending_colab_execution"}
)
_RUN_DONE_ERR = frozenset({"failed", "error"})
_RUN_DONE_CANCEL = frozenset({"cancelled", "canceled"})

_INSTALL_DONE_OK = frozenset({"READY", "INSTALLED", "COMPLETED", "SUCCEEDED"})
_INSTALL_DONE_ERR = frozenset({"FAILED", "ERROR"})
_INSTALL_DONE_CANCEL = frozenset({"CANCELLED", "CANCELED"})


class LiveSyncError(RuntimeError):
    """Raised when the Desktop Live IPC server is unreachable or returns an error."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        category: str | None = None,
        hint: str | None = None,
        retryable: bool = False,
        exit_code: int = 1,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.category = category
        self.hint = hint
        self.retryable = retryable
        self.exit_code = exit_code

    @classmethod
    def from_reply(cls, reply: dict[str, Any]) -> LiveSyncError:
        detail = reply.get("errorDetail")
        if isinstance(detail, dict):
            message = str(detail.get("message") or reply.get("error") or "Live IPC request failed")
            raw_code = detail.get("code")
            raw_cat = detail.get("category")
            raw_hint = detail.get("hint")
            raw_exit = detail.get("exitCode")
            exit_code = (
                int(raw_exit)
                if isinstance(raw_exit, int) and not isinstance(raw_exit, bool)
                else 1
            )
            return cls(
                message,
                code=str(raw_code) if raw_code is not None else None,
                category=str(raw_cat) if raw_cat is not None else None,
                hint=str(raw_hint) if raw_hint is not None else None,
                retryable=bool(detail.get("retryable", False)),
                exit_code=exit_code,
            )
        return cls(str(reply.get("error") or "Live IPC request failed"))

    def to_detail(self) -> dict[str, Any]:
        detail: dict[str, Any] = {
            "code": self.code or "DF_LIVE_ERROR",
            "category": self.category or "backend",
            "message": str(self),
            "retryable": self.retryable,
            "exitCode": self.exit_code,
        }
        if self.hint is not None:
            detail["hint"] = self.hint
        return detail


def live_discovery_path() -> Path:
    custom = os.environ.get("DATAFORGE_LIVE_FILE", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".dataforge" / "live.json"


def discover_live_endpoint() -> dict[str, Any] | None:
    """Return active Desktop Live IPC coordinates from `~/.dataforge/live.json`, if available."""
    if os.environ.get("DATAFORGE_LIVE_IPC", "").strip() == "0":
        return None
    path = live_discovery_path()
    try:
        raw = path.read_text(encoding="utf-8")
        info = json.loads(raw)
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict):
        return None
    if info.get("protocol") != LIVE_PROTOCOL:
        return None
    host = info.get("host")
    port = info.get("port")
    token = info.get("token")
    if (
        not isinstance(host, str)
        or not host
        or isinstance(port, bool)
        or not isinstance(port, int)
        or port <= 0
        or not isinstance(token, str)
        or not token
    ):
        return None
    return info


class LiveClient:
    """Line-delimited JSON TCP client for real-time DataForge CLI <-> Desktop sync."""

    def __init__(self, endpoint: dict[str, Any] | None = None, *, timeout: float = 30.0):
        resolved = endpoint or discover_live_endpoint()
        if resolved is None:
            raise LiveSyncError(
                "DataForge Desktop Live IPC is not active (~/.dataforge/live.json not found).",
                code="DF_IPC_OFFLINE",
                category="ipc",
                hint="Open DataForge.app or use headless mode.",
                retryable=True,
                exit_code=4,
            )
        self.host = str(resolved["host"])
        self.port = int(resolved["port"])
        self.token = str(resolved["token"])
        self.default_timeout = timeout

    def request(
        self,
        op: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        req = {
            "protocol": LIVE_PROTOCOL,
            "id": str(uuid.uuid4()),
            "token": self.token,
            "op": op,
            "payload": payload or {},
        }
        line = json.dumps(req, separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\n"
        eff_timeout = self.default_timeout if timeout is None else timeout
        deadline = time.monotonic() + eff_timeout

        def remaining() -> float:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("Live IPC request deadline expired")
            return left

        try:
            with socket.create_connection((self.host, self.port), timeout=remaining()) as sock:
                sock.settimeout(remaining())
                sock.sendall(line)
                chunks = bytearray()
                while b"\n" not in chunks:
                    sock.settimeout(remaining())
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    chunks.extend(chunk)
                reply_raw = bytes(chunks).split(b"\n", 1)[0].decode("utf-8")
        except OSError as exc:
            raise LiveSyncError(
                f"failed communicating with DataForge Live IPC: {exc}",
                code="DF_IPC_OFFLINE",
                category="ipc",
                retryable=True,
                exit_code=4,
            ) from exc

        if not reply_raw.strip():
            raise LiveSyncError("empty reply from DataForge Live IPC")
        try:
            reply = json.loads(reply_raw)
        except ValueError as exc:
            raise LiveSyncError(f"invalid JSON from DataForge Live IPC: {exc}") from exc
        if not isinstance(reply, dict):
            raise LiveSyncError("unexpected reply shape from DataForge Live IPC")
        if reply.get("ok") is not True:
            raise LiveSyncError.from_reply(reply)
        result = reply.get("result")
        return result if isinstance(result, dict) else {"value": result}

    def status(self) -> dict[str, Any]:
        return self.request("live.status")

    def navigate(
        self,
        route: str | None = None,
        *,
        query: str | None = None,
        split: str | None = None,
        actor: str = "agent",
        label: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"actor": actor}
        if route:
            payload["route"] = route
        if query:
            payload["query"] = query
        if split is not None:
            payload["split"] = split
        if label:
            payload["label"] = label
        return self.request("live.ui.navigate", payload)

    def gpu(
        self,
        power: str = "toggle",
        *,
        target: str | None = None,
        follow: bool = True,
        actor: str = "agent",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "power": power,
            "follow": follow,
            "actor": actor,
        }
        if target:
            payload["target"] = target
        return self.request("live.ui.gpu", payload)

    def rpc(
        self,
        method: str,
        payload: dict[str, Any] | None = None,
        *,
        workspace: str | None = None,
        follow: bool = True,
        dry_run: bool = False,
        confirm: bool = False,
        enforce_confirm: bool = False,
        actor: str = "agent",
        timeout: float = 910.0,
    ) -> dict[str, Any]:
        req_payload: dict[str, Any] = {
            "method": method,
            "payload": payload or {},
            "follow": follow,
            "actor": actor,
        }
        if workspace:
            req_payload["workspace"] = workspace
        if dry_run:
            req_payload["dryRun"] = True
        if confirm:
            req_payload["confirm"] = True
        if enforce_confirm:
            req_payload["enforceConfirm"] = True
        return self.request("live.rpc", req_payload, timeout=timeout)

    def batch(
        self,
        ops: list[dict[str, Any]],
        *,
        workspace: str | None = None,
        stop_on_error: bool = False,
        dry_run: bool = False,
        confirm: bool = False,
        enforce_confirm: bool = False,
        actor: str = "agent",
        timeout: float = 910.0,
    ) -> dict[str, Any]:
        req_payload: dict[str, Any] = {
            "ops": ops,
            "stopOnError": stop_on_error,
            "actor": actor,
        }
        if workspace:
            req_payload["workspace"] = workspace
        if dry_run:
            req_payload["dryRun"] = True
        if confirm:
            req_payload["confirm"] = True
        if enforce_confirm:
            req_payload["enforceConfirm"] = True
        return self.request("live.batch", req_payload, timeout=timeout)

    def schema(
        self,
        *,
        filter: str | None = None,
        include_params: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if filter:
            payload["filter"] = filter
        if include_params:
            payload["includeParams"] = True
        return self.request("live.schema", payload or None)

    def _poll_until(
        self,
        kind: str,
        target_id: str,
        fetch_item: Callable[[float], dict[str, Any]],
        classify_status: Callable[[dict[str, Any]], tuple[str, int | None]],
        *,
        interval_s: float = 1.0,
        timeout_s: float = 600.0,
        on_tick: Callable[[dict[str, Any]], None] | None = None,
        raise_on_failure: bool = False,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + max(0.0, timeout_s)
        status = "UNKNOWN"

        def wait_timeout() -> LiveSyncError:
            return LiveSyncError(
                f"DF_WAIT_TIMEOUT: timed out after {timeout_s:g}s waiting for {kind} '{target_id}' (last status: {status})",
                code="DF_WAIT_TIMEOUT",
                category="timeout",
                hint="Increase timeout_s or inspect status before retrying.",
                retryable=True,
                exit_code=5,
            )

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise wait_timeout()
            try:
                item = fetch_item(remaining)
            except (LiveSyncError, TimeoutError):
                if time.monotonic() >= deadline:
                    raise wait_timeout() from None
                raise
            if time.monotonic() >= deadline:
                raise wait_timeout()
            status, exit_code = classify_status(item)
            if exit_code is not None:
                if exit_code != 0 and raise_on_failure:
                    raise LiveSyncError(
                        f"{kind} '{target_id}' ended with status '{status}'",
                        code="DF_WAIT_CANCELLED" if exit_code == 5 else "DF_JOB_FAILED",
                        category="timeout" if exit_code == 5 else "backend",
                        retryable=False,
                        exit_code=exit_code,
                    )
                return item
            if on_tick is not None:
                on_tick(item)
            now = time.monotonic()
            if now >= deadline:
                raise wait_timeout()
            time.sleep(min(max(0.01, interval_s), deadline - now))

    def wait_job(
        self,
        job_id: str,
        *,
        workspace: str | None = None,
        interval_s: float = 1.0,
        timeout_s: float = 600.0,
        on_tick: Callable[[dict[str, Any]], None] | None = None,
        raise_on_failure: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"job_id": job_id}
        if workspace:
            payload["workspace"] = workspace

        def _classify(item: dict[str, Any]) -> tuple[str, int | None]:
            raw = str(item.get("state") or item.get("status") or "UNKNOWN").strip().upper()
            if raw in _JOB_DONE_OK:
                return raw, 0
            if raw in _JOB_DONE_ERR:
                return raw, 1
            if raw in _JOB_DONE_CANCEL:
                return raw, 5
            return raw, None

        return self._poll_until(
            "job",
            job_id,
            lambda remaining: self.rpc("job.status", payload, follow=False, timeout=remaining),
            _classify,
            interval_s=interval_s,
            timeout_s=timeout_s,
            on_tick=on_tick,
            raise_on_failure=raise_on_failure,
        )

    def wait_run(
        self,
        run_id: str,
        *,
        workspace: str | None = None,
        interval_s: float = 1.0,
        timeout_s: float = 600.0,
        on_tick: Callable[[dict[str, Any]], None] | None = None,
        raise_on_failure: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if workspace:
            payload["workspace"] = workspace

        def _fetch(remaining: float) -> dict[str, Any]:
            res = self.rpc("studio.runs.list", payload, follow=False, timeout=remaining)
            runs = res.get("runs")
            if isinstance(runs, list):
                for item in runs:
                    if isinstance(item, dict) and item.get("run_id") == run_id:
                        return item
            raise LiveSyncError(
                f"DF_NOT_FOUND: studio run '{run_id}' not found",
                code="DF_NOT_FOUND",
                category="state",
                hint="Call studio.runs.list to inspect existing run IDs.",
                retryable=False,
                exit_code=3,
            )

        def _classify(item: dict[str, Any]) -> tuple[str, int | None]:
            raw = str(item.get("status") or "unknown").strip().lower()
            if raw in _RUN_DONE_OK:
                return raw, 0
            if raw in _RUN_DONE_ERR:
                return raw, 1
            if raw in _RUN_DONE_CANCEL:
                return raw, 5
            return raw, None

        return self._poll_until(
            "studio_run",
            run_id,
            _fetch,
            _classify,
            interval_s=interval_s,
            timeout_s=timeout_s,
            on_tick=on_tick,
            raise_on_failure=raise_on_failure,
        )

    def wait_plugin_install(
        self,
        install_id: str,
        *,
        interval_s: float = 1.0,
        timeout_s: float = 600.0,
        on_tick: Callable[[dict[str, Any]], None] | None = None,
        raise_on_failure: bool = False,
    ) -> dict[str, Any]:
        def _classify(item: dict[str, Any]) -> tuple[str, int | None]:
            raw = str(item.get("state") or item.get("status") or "UNKNOWN").strip().upper()
            if raw in _INSTALL_DONE_OK:
                return raw, 0
            if raw in _INSTALL_DONE_ERR:
                return raw, 1
            if raw in _INSTALL_DONE_CANCEL:
                return raw, 5
            return raw, None

        return self._poll_until(
            "plugin_install",
            install_id,
            lambda remaining: self.rpc("plugin.install.status", {"install_id": install_id}, follow=False, timeout=remaining),
            _classify,
            interval_s=interval_s,
            timeout_s=timeout_s,
            on_tick=on_tick,
            raise_on_failure=raise_on_failure,
        )

    def notify(
        self,
        method: str,
        *,
        route: str | None = None,
        query: str | None = None,
        scopes: list[str] | None = None,
        summary: str | None = None,
        phase: str = "completed",
        actor: str = "python-cli",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "method": method,
            "phase": phase,
            "actor": actor,
        }
        if route:
            payload["route"] = route
        if query:
            payload["query"] = query
        if scopes is not None:
            payload["scopes"] = scopes
        if summary:
            payload["summary"] = summary
        return self.request("live.notify", payload, timeout=1.0)

    def watch(self, *, connect_timeout: float = 5.0) -> Iterator[dict[str, Any]]:
        req = {
            "protocol": LIVE_PROTOCOL,
            "id": str(uuid.uuid4()),
            "token": self.token,
            "op": "live.subscribe",
        }
        line = json.dumps(req, separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\n"
        sock = socket.create_connection((self.host, self.port), timeout=connect_timeout)
        try:
            sock.settimeout(None)
            sock.sendall(line)
            with sock.makefile("r", encoding="utf-8") as reader:
                for raw in reader:
                    text = raw.strip()
                    if not text:
                        continue
                    try:
                        parsed = json.loads(text)
                    except ValueError:
                        continue
                    if isinstance(parsed, dict):
                        yield parsed
        finally:
            sock.close()


def notify_live_best_effort(
    method: str,
    *,
    route: str | None = None,
    query: str | None = None,
    scopes: list[str] | None = None,
    summary: str | None = None,
    actor: str = "python-cli",
    enabled: bool = True,
) -> bool:
    """Push a non-blocking sync event to the running Desktop App if connected."""
    if not enabled:
        return False
    endpoint = discover_live_endpoint()
    if endpoint is None:
        return False
    try:
        client = LiveClient(endpoint, timeout=0.5)
        client.notify(
            method,
            route=route,
            query=query,
            scopes=scopes,
            summary=summary,
            actor=actor,
        )
        return True
    except (LiveSyncError, OSError):
        return False
