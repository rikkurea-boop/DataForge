from __future__ import annotations

from dataforge_workbench.plugins.sdk import serve


def process(operation: str, payload: dict[str, object]) -> dict[str, object]:
    if operation != "process" or not isinstance(payload.get("text"), str):
        raise ValueError("expected a process operation with text")
    return {"text": payload["text"].upper()}


if __name__ == "__main__":
    raise SystemExit(serve(process, capabilities={"transform"}))
