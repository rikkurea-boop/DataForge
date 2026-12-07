"""End-to-end framed IPC protocol + DesktopAdapter tests for v0.5.0 multimodal RPCs."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import encode_frame, parse_request, read_frame


def _make_png_bytes(width: int, height: int, payload: bytes = b"px") -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", len(ihdr))
        + b"IHDR"
        + ihdr
        + b"\x00\x00\x00\x00"
        + payload
    )


def _send(adapter: DesktopAdapter, req_id: str, method: str, payload: dict[str, str]) -> dict:
    raw = json.dumps(
        {
            "protocol": "dataforge.desktop.v1",
            "type": "request",
            "id": req_id,
            "method": method,
            "payload": payload,
        }
    ).encode("utf-8")
    frame = encode_frame(raw)
    unframed = read_frame(io.BytesIO(frame))
    assert unframed is not None
    req = parse_request(unframed)
    return adapter.dispatch(req)


def test_v050_multimodal_ipc_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATAFORGE_ALLOW_FILE_VAULT_FALLBACK", "1")
    ws = tmp_path / "ws"
    ws.mkdir()
    init_workspace(ws)

    img = tmp_path / "sample.png"
    img.write_bytes(_make_png_bytes(32, 32, b"ipc"))

    uid = "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
    adapter = DesktopAdapter(start_workers=False)
    try:
        recipes = _send(adapter, uid, "studio.recipes.list", {"workspace": str(ws)})
        assert recipes["count"] >= 4
        assert any(r["recipe_id"] == "vlm.trl_sft.v1" for r in recipes["recipes"])

        asset_resp = _send(
            adapter,
            uid,
            "studio.bundles.register_asset",
            {
                "workspace": str(ws),
                "source_path": str(img),
                "media_type": "image/png",
                "metadata": json.dumps({"origin": "ipc-test"}),
                "rights": json.dumps({"license": "Apache-2.0"}),
            },
        )
        asset_digest = asset_resp["asset"]["asset_digest"]

        samples_payload = [
            {
                "sample_id": "s-ipc-1",
                "split": "train",
                "split_group": "doc-1",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "rel_path": "images/sample.png", "asset_digest": asset_digest},
                            {"type": "text", "text": "Read label"},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": "Label ok"}]},
                ],
            }
        ]
        built = _send(
            adapter,
            uid,
            "studio.bundles.build",
            {
                "workspace": str(ws),
                "modality": "vlm",
                "samples": json.dumps(samples_payload),
            },
        )
        bundle_id = built["bundle"]["bundle_id"]
        assert bundle_id.startswith("mmb-")

        listed = _send(
            adapter,
            uid,
            "studio.bundles.list",
            {"workspace": str(ws), "modality": "vlm", "limit": "50"},
        )
        assert [b["bundle_id"] for b in listed["bundles"]] == [bundle_id]

        fetched = _send(
            adapter,
            uid,
            "studio.bundles.get",
            {"workspace": str(ws), "bundle_id": bundle_id, "verify": "true"},
        )
        assert fetched["bundle"]["bundle_digest"] == built["bundle"]["bundle_digest"]
        assert fetched["verification"]["ok"] is True

        launched = _send(
            adapter,
            uid,
            "studio.vlm.finetune.launch",
            {
                "workspace": str(ws),
                "bundle_id": bundle_id,
                "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
                "output_name": "ipc_vlm_nb",
                "execution_mode": "notebook_fallback",
                "async_mode": "false",
            },
        )
        assert launched["run"]["status"] == "ready_for_colab_notebook"
        assert launched["run"]["config_summary"]["recipe_id"] == "vlm.trl_sft.v1"
        assert launched["plan_digest"].startswith("sha256:")
    finally:
        adapter.close()


@pytest.mark.parametrize(
    "method,payload",
    [
        (
            "studio.bundles.list",
            {"workspace": "/tmp/ws", "modality": "unknown", "limit": "10"},
        ),
        (
            "studio.bundles.list",
            {"workspace": "/tmp/ws", "limit": "201"},
        ),
        (
            "studio.bundles.get",
            {"workspace": "/tmp/ws", "bundle_id": "b1", "verify": "yes"},
        ),
        (
            "studio.bundles.register_asset",
            {"workspace": "/tmp/ws", "source_path": "relative/img.png", "media_type": "image/png"},
        ),
        (
            "studio.bundles.register_asset",
            {"workspace": "/tmp/ws", "source_path": "/tmp/../etc/passwd", "media_type": "image/png"},
        ),
        (
            "studio.bundles.register_asset",
            {
                "workspace": "/tmp/ws",
                "source_path": "/tmp/img.png",
                "media_type": "image/png",
                "metadata": "[1, 2]",
            },
        ),
        (
            "studio.bundles.build",
            {"workspace": "/tmp/ws", "modality": "vlm", "samples": "[]"},
        ),
        (
            "studio.bundles.build",
            {"workspace": "/tmp/ws", "modality": "video", "samples": '[{"sample_id":"a"}]'},
        ),
        (
            "studio.vlm.finetune.launch",
            {
                "workspace": "/tmp/ws",
                "bundle_id": "b1",
                "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
                "output_name": "../escape",
            },
        ),
        (
            "studio.vlm.finetune.launch",
            {
                "workspace": "/tmp/ws",
                "bundle_id": "b1",
                "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
                "load_in_4bit": "maybe",
            },
        ),
        (
            "studio.vlm.finetune.launch",
            {
                "workspace": "/tmp/ws",
                "bundle_id": "b1",
                "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
                "epochs": "99",
            },
        ),
    ],
)
def test_v050_multimodal_ipc_rejects_invalid_payloads(
    tmp_path: Path, method: str, payload: dict[str, str]
) -> None:
    resolved_payload = {
        k: (
            str(tmp_path / "ws")
            if v == "/tmp/ws"
            else str(tmp_path / "img.png")
            if v == "/tmp/img.png"
            else f"{tmp_path}/../etc/passwd"
            if v == "/tmp/../etc/passwd"
            else v
        )
        for k, v in payload.items()
    }
    raw = json.dumps(
        {
            "protocol": "dataforge.desktop.v1",
            "type": "request",
            "id": "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
            "method": method,
            "payload": resolved_payload,
        }
    ).encode("utf-8")
    with pytest.raises(ProtocolFault) as exc:
        parse_request(raw)
    assert exc.value.code == "DF618"
