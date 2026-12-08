from __future__ import annotations

import argparse
import json
import sys


def _live_command(args: argparse.Namespace) -> int:
    from .live_client import LiveClient, LiveSyncError

    op = args.live_command
    compact = bool(getattr(args, "compact", False))

    def dump(val: object) -> None:
        if compact:
            print(json.dumps(val, ensure_ascii=False, separators=(",", ":")))
        else:
            print(json.dumps(val, ensure_ascii=False, indent=2))

    if op == "completions":
        shell = args.shell
        if shell == "zsh":
            print(
                "#compdef dataforge dforge\n"
                "_arguments '*:arg:(status go gpu rpc batch watch schema completions)'"
            )
        elif shell == "bash":
            print("complete -W 'status go gpu rpc batch watch schema completions' dataforge dforge")
        else:
            print("complete -c dataforge -f -a 'status go gpu rpc batch watch schema completions'")
        return 0

    try:
        if op == "status":
            dump(LiveClient().status())
            return 0
        if op == "go":
            dump(
                LiveClient().navigate(
                    args.route,
                    query=args.query,
                    split=args.split,
                    actor=args.actor,
                )
            )
            return 0
        if op == "gpu":
            dump(
                LiveClient().gpu(
                    args.power,
                    target=args.target,
                    follow=not args.no_follow,
                    actor=args.actor,
                )
            )
            return 0
        if op == "rpc":
            raw_json = sys.stdin.read() if args.payload_json == "-" else args.payload_json
            payload = json.loads(raw_json) if raw_json.strip() else {}
            if not isinstance(payload, dict):
                raise ValueError("rpc payload must be a JSON object")
            ws_str = str(args.ws.expanduser().resolve()) if args.ws is not None else None
            dump(
                LiveClient().rpc(
                    args.method,
                    payload,
                    workspace=ws_str,
                    follow=not args.no_follow,
                    dry_run=bool(getattr(args, "dry_run", False)),
                    confirm=bool(getattr(args, "yes", False)),
                    enforce_confirm=True,
                    actor=args.actor,
                )
            )
            return 0
        if op == "batch":
            raw_batch = (
                args.file.read_text(encoding="utf-8")
                if args.file is not None
                else sys.stdin.read()
            ).strip()
            if not raw_batch:
                raise LiveSyncError("batch input is empty")
            if raw_batch.startswith("["):
                ops = json.loads(raw_batch)
            else:
                ops = [json.loads(line) for line in raw_batch.splitlines() if line.strip()]
            if not isinstance(ops, list):
                raise LiveSyncError("batch ops must be a JSON array or NDJSON")
            ws_arg = getattr(args, "ws", None)
            ws_str = str(ws_arg.expanduser().resolve()) if ws_arg is not None else None
            res = LiveClient().batch(
                ops,
                workspace=ws_str,
                stop_on_error=args.stop_on_error,
                dry_run=bool(getattr(args, "dry_run", False)),
                confirm=bool(getattr(args, "yes", False)),
                enforce_confirm=True,
                actor=args.actor,
            )
            dump(res)
            if res.get("allOk") is False:
                for step in res.get("results") or ():
                    if isinstance(step, dict) and step.get("ok") is False:
                        detail = step.get("errorDetail")
                        if isinstance(detail, dict):
                            raw_exit = detail.get("exitCode")
                            if isinstance(raw_exit, int) and not isinstance(raw_exit, bool):
                                return raw_exit
                        return 1
                return 1
            return 0
        if op == "schema":
            dump(
                LiveClient().schema(
                    filter=getattr(args, "filter", None),
                    include_params=bool(getattr(args, "full", False)),
                )
            )
            return 0
        if op == "watch":
            for event in LiveClient().watch():
                print(json.dumps(event, ensure_ascii=False, separators=(",", ":")), flush=True)
            return 0
    except (LiveSyncError, ValueError, OSError) as exc:
        err_body: dict[str, object] = {"ok": False, "error": str(exc)}
        exit_code = 2 if isinstance(exc, ValueError) else 1
        if isinstance(exc, ValueError):
            err_body["hint"] = "Provide valid JSON: an object for live rpc, or an array of operations for live batch."
        if isinstance(exc, LiveSyncError) and exc.code is not None:
            err_body["errorDetail"] = exc.to_detail()
            exit_code = exc.exit_code
        print(json.dumps(err_body, ensure_ascii=False))
        return exit_code
    return 2
