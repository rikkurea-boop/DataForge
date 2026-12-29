"""Small deterministic layout fixtures, not inference or real hardware evidence."""

import argparse
import hashlib
import io
import json
import os
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dataforge_workbench.cli.cmd_hf import _hf_command
from dataforge_workbench.cli.parser import _add_hf_commands
from dataforge_workbench.desktop import __main__ as sidecar
from dataforge_workbench.studio.gguf_library import import_gguf
from dataforge_workbench.studio.huggingface import HuggingFaceHubClient
from dataforge_workbench.studio.models import StudioError

SHA = "a" * 40
REPO = "org/demo"
FILENAME = "demo-Q4_K_M.gguf"


def fixture() -> bytes:
    # One legitimate F32 tensor with four values and no model architecture.
    header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, 6) + b"weight"
    header += struct.pack("<IQIQ", 1, 4, 0, 0)
    return header.ljust((len(header) + 31) // 32 * 32, b"\0") + bytes(16)


def chat_fixture(entries, version=3):
    # Inert strings and a single layout-only tensor, not a runnable model.
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    values = list(entries)
    body = struct.pack("<4sIQQ", b"GGUF", version, 1, len(values))
    for key, value in values:
        body += string(key)
        if isinstance(value, list):
            body += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(map(string, value))
        else:
            body += struct.pack("<I", 8) + string(value)
    body += string("weight") + struct.pack("<IQIQ", 1, 4, 0, 0)
    return body.ljust((len(body) + 31) // 32 * 32, b"\0") + bytes(16)


class TestGgufLibrary(unittest.TestCase):
    def test_ptq1_block_extent(self):
        from dataforge_workbench.studio.gguf_library import _layout

        header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, 6) + b"weight"
        header += struct.pack("<IQIQ", 1, 128, 143, 0)
        model = header.ljust(64, b"\0") + bytes(28)
        _layout(io.BytesIO(model), len(model), standalone=True)
        with self.assertRaisesRegex(ValueError, "truncated"):
            _layout(io.BytesIO(model[:-1]), len(model) - 1, standalone=True)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.home = self.root / "home"
        self.home.mkdir()
        self.shared_store = self.root / "shared-models"
        env_patch = patch.dict(
            os.environ,
            {
                "HOME": str(self.home),
                "USERPROFILE": str(self.home),
                "LOCALAPPDATA": str(self.home / "Local"),
                "DATAFORGE_MODEL_STORE_DIR": str(self.shared_store),
            },
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)
        self.src = self.root / FILENAME
        self.src.write_bytes(fixture())
        self.library = self.root / "studio" / "hf"
        self.client = HuggingFaceHubClient(opener=lambda *_: self.fail("unexpected network"))

    def _write_store_entry(
        self,
        base: Path,
        folder_name: str,
        repo_id: str,
        revision: str,
        filename: str,
        body: bytes,
    ) -> tuple[Path, str]:
        folder = base / folder_name
        folder.mkdir(parents=True)
        path = folder / filename
        path.write_bytes(body)
        digest = hashlib.sha256(body).hexdigest()
        manifest = {
            "repo_id": repo_id,
            "revision": revision,
            "kind": "model",
            "gguf_origin": {"source": "hub"},
            "files": [{"path": filename, "sha256": digest, "size": len(body)}],
            "total_bytes": len(body),
        }
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return folder, digest

    def cli(self, *args: str) -> dict:
        parser = argparse.ArgumentParser()
        _add_hf_commands(parser.add_subparsers())
        command = parser.parse_args(["hf", *args, "--workspace", str(self.root), "--json"])
        output = io.StringIO()
        with redirect_stdout(output):
            status = _hf_command(command, True)
        self.assertEqual(status, 0, output.getvalue())
        return json.loads(output.getvalue())

    def worker(self, action: str, value: str, expected=0) -> dict:
        argv = ["dataforge-sidecar", "--gguf-library", action, str(self.root), value]
        output = io.StringIO()
        with patch("sys.argv", argv), redirect_stdout(output):
            self.assertEqual(sidecar.main(), expected)
        return json.loads(output.getvalue()) if output.getvalue() else {}

    def test_chat_check_requires_real_metadata_and_never_trusts_manifest_hints(self):
        self.worker("import", str(self.src))
        item = self.cli("downloads")["pulled_models"][0]
        self.assertNotIn("chat_preflight", item)
        path = Path(item["local_dir"]) / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["chat_preflight"] = {"result": "compatible"}
        path.write_text(json.dumps(manifest), encoding="utf-8")
        checked = self.cli("downloads")["pulled_models"][0]
        self.assertNotIn("chat_preflight", checked)
        result = self.worker("verify", checked["gguf_verify_id"])["pulled_models"][0]
        self.assertEqual(result["chat_preflight"]["result"], "unknown_architecture")
        self.assertEqual(result["base_model_path"], item["base_model_path"])

    def test_chat_check_matrix_and_exact_artifact_binding(self):
        from dataforge_workbench.studio import gguf_chat

        fields = {
            "general.architecture": "llama",
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.pre": "smollm",
            "tokenizer.ggml.tokens": ["a", "b"],
            "tokenizer.ggml.merges": ["a b"],
            "tokenizer.chat_template": "fixture template",
        }

        def check(entries, version=3, *, known=False):
            body = chat_fixture(entries, version)
            self.src.write_bytes(body)
            self.worker("import", str(self.src))
            digest = hashlib.sha256(body).hexdigest()
            item = next(x for x in self.cli("downloads")["pulled_models"]
                        if x["gguf_origin"]["files"][0]["sha256"] == digest)
            got = self.worker("verify", item["gguf_verify_id"])["pulled_models"][0]
            self.assertEqual(got["artifact_path"], item["artifact_path"])
            report = got["chat_preflight"]
            self.assertEqual(report["model_sha256"], digest)
            self.assertNotIn("fixture template", json.dumps(report))
            if known:
                self.assertEqual(report["result"], "compatible")
            return report["result"]

        body = chat_fixture(fields.items())
        self.assertEqual(check(fields.items()), "unsupported_tokenizer")
        # The profile is trusted code, not a parameter from the renderer or manifest.
        preset = replace(gguf_chat.REFERENCE, model_sha256=hashlib.sha256(body).hexdigest(),
                         model_bytes=len(body), vocab=2, merges=1,
                         template_sha256=hashlib.sha256(b"fixture template").hexdigest())
        with patch.object(gguf_chat, "REFERENCE", preset):
            check(fields.items(), known=True)
            self.assertEqual(check(fields.items(), 2), "unsupported_version")
            for key, reason in [
                ("general.architecture", "architecture"), ("tokenizer.ggml.model", "tokenizer"),
                ("tokenizer.ggml.pre", "tokenizer"), ("tokenizer.ggml.tokens", "tokenizer"),
                ("tokenizer.ggml.merges", "tokenizer"), ("tokenizer.chat_template", "template"),
            ]:
                with self.subTest(key=key):
                    missing = {k: v for k, v in fields.items() if k != key}
                    self.assertEqual(check(missing.items()), "unknown_" + reason)
                    self.assertEqual(check([*fields.items(), (key, fields[key])]), "unknown_" + reason)
                    other = fields[key] + (["x"] if isinstance(fields[key], list) else " ")
                    self.assertEqual(check({**fields, key: other}.items()), "unsupported_" + reason)
            self.assertEqual(check({**fields, "general.name": "different"}.items()), "unknown_artifact")
            # Even same-size, same-count token tables with different bytes are not a profile match.
            self.assertEqual(check({**fields, "tokenizer.ggml.tokens": ["b", "a"]}.items()), "unknown_artifact")
            self.assertEqual(check({**fields, "tokenizer.chat_template": " "}.items()), "unknown_template")
            self.assertEqual(check({**fields, "general.architecture": ["llama"]}.items()), "unknown_architecture")
            check(fields.items(), known=True)

    def test_chat_pins_match_the_reviewed_runtime_profile(self):
        from dataforge_workbench.local_serving_v11.entrypoint import review_plan
        from dataforge_workbench.studio.gguf_chat import REFERENCE

        plan = review_plan(config_sha256="1" * 64)
        self.assertEqual((plan.model_sha256, plan.model_bytes, plan.template_sha256),
                         (REFERENCE.model_sha256, REFERENCE.model_bytes, REFERENCE.template_sha256))
        self.assertEqual((plan.runtime_build, plan.platform, plan.arch, plan.backend),
                         ("b13171", "linux", "x86_64", "cpu"))

    def test_worker_is_closed_to_arbitrary_actions_and_paths(self):
        self.worker("exec", "some-value", expected=2)
        self.worker("verify", str(self.src), expected=2)
        self.worker("import", "relative.gguf", expected=2)
        self.assertEqual(self.cli("downloads")["pulled_models"], [])

    def test_import_reuse_after_source_is_gone(self):
        first = self.worker("import", str(self.src))
        self.assertFalse(first["reused"])
        alias = self.root / "alias.gguf"
        self.src.rename(alias)
        self.assertTrue(self.worker("import", str(alias))["reused"])
        alias.unlink()
        items = self.cli("downloads")["pulled_models"]
        self.assertEqual(len(items), 1)
        self.assertEqual(Path(items[0]["artifact_path"]).read_bytes(), fixture())

    def test_reopen_manifest_and_distinguish_parent_from_source(self):
        key = b"general.base_model.0.repo_url"
        repo = b"https://huggingface.co/owner/base"
        kv = struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(repo)) + repo
        raw = fixture()[:16] + struct.pack("<Q", 1) + kv + fixture()[24:62]
        self.src.write_bytes(raw.ljust((len(raw) + 31) // 32 * 32, b"\0") + bytes(16))
        self.worker("import", str(self.src))
        local = self.cli("downloads")["pulled_models"][0]["gguf_origin"]
        self.assertEqual(local["source"], "unknown")
        self.assertIsNone(local["revision"])
        self.assertIsNone(local["repo_id"])
        self.assertEqual(local["base_models"], ["owner/base"])
        self.assertEqual(local["files"][0]["sha256"], hashlib.sha256(self.src.read_bytes()).hexdigest())

    def test_pinned_hub_source_after_restart(self):
        with patch.object(self.client, "list_tree", return_value=[{"path": FILENAME}]), \
                patch.object(self.client, "_download_one_file", side_effect=self.download):
            result = self.pull()
        saved = self.cli("downloads")["pulled_models"][0]["gguf_origin"]
        self.assertEqual((saved["source"], saved["repo_id"], saved["revision"]), ("hub", REPO, SHA))
        self.assertEqual(saved["files"], [{"filename": FILENAME, "sha256": result["files"][0]["sha256"]}])

    def test_origin_display_is_redacted_without_mutating_file_identity(self):
        marker = "hf_" + "S" * 24
        folder = self.library / "models" / "entry"
        folder.mkdir(parents=True)
        name = f"{marker}.gguf"
        path = folder / name
        path.write_bytes(fixture())
        digest = hashlib.sha256(fixture()).hexdigest()
        manifest = folder / "manifest.json"
        original = json.dumps({
            "repo_id": f"org/{marker}", "revision": SHA, "kind": "model",
            "gguf_origin": {"source": "hub", "base_models": [f"parent/{marker}"]},
            "files": [{"path": name, "sha256": digest, "size": len(fixture())}],
            "total_bytes": len(fixture()),
        })
        manifest.write_text(original)
        item = self.cli("downloads")["pulled_models"][0]
        self.assertNotIn(marker, json.dumps(item["gguf_origin"]))
        self.assertEqual(item["gguf_origin"]["files"][0]["sha256"], digest)
        self.assertEqual(item["base_model_path"], str(path))
        self.assertEqual(manifest.read_text(), original)

    def test_verify_is_offline_and_rejects_changed_file_or_replaced_manifest(self):
        self.worker("import", str(self.src))
        item = self.cli("downloads")["pulled_models"][0]
        check = item["gguf_verify_id"]
        self.assertEqual(self.worker("verify", check)["verified_gguf"], check)
        target = Path(item["base_model_path"])
        target.write_bytes(fixture()[:-1] + b"1")
        self.assertEqual(self.worker("verify", check, expected=1)["code"], "DF618")
        target.write_bytes(fixture())
        manifest = target.parent / "manifest.json"
        raw = json.loads(manifest.read_text())
        raw.update(repo_id=REPO, revision=SHA)
        manifest.write_text(json.dumps(raw))
        self.assertEqual(self.worker("verify", check, expected=1)["code"], "DF618")

    def test_verify_requires_same_manifest_snapshot_through_report(self):
        from dataforge_workbench.studio import gguf_library

        self.worker("import", str(self.src))
        selected = self.cli("downloads")["pulled_models"][0]
        raw = (Path(selected["local_dir"]) / "manifest.json").read_bytes()
        other = raw + b"\n"
        self.assertEqual(json.loads(raw), json.loads(other))
        verify_id = selected["gguf_verify_id"]

        reply = self.worker("verify", verify_id)
        self.assertEqual(reply["verified_gguf"], verify_id)
        self.assertEqual(reply["pulled_models"][0]["chat_preflight"]["model_sha256"],
                         hashlib.sha256(fixture()).hexdigest())

        # Inject distinct but equivalent snapshots at the read boundary;
        # don't mutate the file or rely on concurrent timing.
        for snapshots in ((other,), (raw, other)):
            with self.subTest(read_count=len(snapshots)), patch.object(
                gguf_library, "_read_manifest", side_effect=snapshots
            ) as read:
                self.assertEqual(self.worker("verify", verify_id, expected=1),
                                 {"ok": False, "code": "DF618"})
                self.assertEqual(read.call_count, len(snapshots))


    def test_explicit_verify_rechecks_file_version_before_reporting(self):
        from dataforge_workbench.studio import gguf_library

        self.worker("import", str(self.src))
        selection = self.cli("downloads")["pulled_models"][0]
        verify_id = selection["gguf_verify_id"]
        target = Path(selection["base_model_path"])
        current = gguf_library._named_file_version
        with patch.object(gguf_library, "_named_file_version", wraps=current) as named:
            reply = self.worker("verify", verify_id)
            self.assertEqual(reply["verified_gguf"], verify_id)
            self.assertEqual(reply["pulled_models"][0]["chat_preflight"]["model_sha256"],
                             hashlib.sha256(fixture()).hexdigest())
            named.assert_called_once_with(target)

        # Only vary the returned stat identity or version. The named file,
        # manifest, and model bytes remain unchanged throughout the test.
        original = current(target)
        for field in (1, 4):
            different = tuple(value + (i == field) for i, value in enumerate(original))
            with self.subTest(field=field), patch.object(
                gguf_library, "_named_file_version", return_value=different
            ) as named:
                self.assertEqual(self.worker("verify", verify_id, expected=1),
                                 {"ok": False, "code": "DF618"})
                named.assert_called_once_with(target)

    def test_explicit_file_version_requires_usable_identity(self):
        from dataforge_workbench.studio import gguf_library

        available = dict(st_dev=1, st_ino=9, st_mode=0o100644,
                         st_size=64, st_mtime_ns=2, st_ctime_ns=3)
        self.assertEqual(gguf_library._file_version(SimpleNamespace(**available)),
                         (1, 9, 0o100644, 64, 2, 3))
        for field in ("st_dev", "st_ino"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "file identity"):
                gguf_library._file_version(SimpleNamespace(**{**available, field: 0}))


    def test_chat_recheck_tracks_manifest_line_endings_not_just_model_bytes(self):
        tree = [{"path": FILENAME, "size": len(fixture())}]
        with patch.object(self.client, "list_tree", return_value=tree), \
                patch.object(self.client, "_download_one_file", side_effect=self.download):
            self.pull()
            first = self.cli("downloads")["pulled_models"][0]
            self.assertTrue(self.pull()["reused"])
        self.assertEqual(self.cli("downloads")["pulled_models"], [first])
        old = first["gguf_verify_id"]
        self.assertEqual(self.worker("verify", old)["verified_gguf"], old)

        # Simulate LF/CRLF conversion of the temporary Hub manifest during an
        # offline transfer. Ordinary cache reuse above does not rewrite it.
        path = (Path(first["local_dir"]) / "manifest.json").resolve(strict=True)
        self.assertTrue(path.is_relative_to(self.library / "models"))
        raw = path.read_bytes()
        changed = raw.replace(b"\r\n", b"\n") if b"\r\n" in raw else raw.replace(b"\n", b"\r\n")
        self.assertNotEqual(raw, changed)
        self.assertEqual(json.loads(raw), json.loads(changed))
        path.write_bytes(changed)

        self.assertEqual(self.worker("verify", old, expected=1)["code"], "DF618")
        current = self.cli("downloads")["pulled_models"][0]
        fresh = current["gguf_verify_id"]
        self.assertNotEqual(old, fresh)
        self.assertEqual(current, {**first, "gguf_verify_id": fresh})
        self.assertNotIn("chat_preflight", current)
        checked = self.worker("verify", fresh)
        self.assertEqual(checked["verified_gguf"], fresh)
        report = checked["pulled_models"][0]["chat_preflight"]
        self.assertEqual(report["model_sha256"], hashlib.sha256(fixture()).hexdigest())
        self.assertEqual(report["result"], "unknown_architecture")
        self.assertEqual(self.cli("downloads")["pulled_models"], [current])

    def test_verify_rechecks_every_shard_and_rejects_mixed_variants(self):
        folder = self.library / "models" / "shards"
        folder.mkdir(parents=True)
        files = []
        for index in (3, 2, 1):
            name = f"demo-Q4_K_M-{index:05}-of-00003.gguf"
            (folder / name).write_bytes(fixture())
            files.append({"path": name, "size": len(fixture()), "sha256": hashlib.sha256(fixture()).hexdigest()})
        manifest = folder / "manifest.json"
        saved = {"repo_id": REPO, "kind": "model", "revision": SHA, "files": files, "total_bytes": 3 * len(fixture())}
        manifest.write_text(json.dumps(saved))
        row = self.cli("downloads")["pulled_models"][0]
        check = row["gguf_verify_id"]
        self.assertEqual(row["gguf_origin"]["files"][0]["filename"], files[-1]["path"])
        verified = self.worker("verify", check)
        self.assertEqual(verified["verified_gguf"], check)
        self.assertEqual(verified["pulled_models"][0]["chat_preflight"]["result"], "unsupported_shards")
        (folder / files[0]["path"]).write_bytes(fixture()[:-1] + b"1")
        self.assertEqual(self.worker("verify", check, expected=1)["code"], "DF618")
        files[0]["path"] = "demo-Q8_0-00003-of-00003.gguf"
        manifest.write_text(json.dumps(saved))
        self.assertNotIn("gguf_verify_id", self.cli("downloads")["pulled_models"][0])

    def test_reject_incomplete_and_shard_sources(self):
        for body in (b"GGUF", fixture()[:-1], b"bad!" + fixture()[4:]):
            self.src.write_bytes(body)
            with self.assertRaises(StudioError):
                import_gguf(self.library, self.src)
        shard = self.root / "part-00001-of-00002.gguf"
        shard.write_bytes(fixture())
        with self.assertRaises(StudioError):
            import_gguf(self.library, shard)
        self.assertEqual(self.cli("downloads")["pulled_models"], [])

    def test_import_rejects_link(self):
        link = self.root / "link.gguf"
        try:
            link.symlink_to(self.src)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaises(StudioError):
            import_gguf(self.library, link)

    def test_link_resolves_once_and_does_not_retarget(self):
        info = {"id": REPO, "sha": SHA, "siblings": [{"rfilename": FILENAME}]}
        with patch.object(self.client, "_request_json", return_value=info) as request:
            result = self.client.search(f"https://huggingface.co/{REPO}/resolve/main/{FILENAME}?download=true",
                                        safetensors_only=False)
            self.assertEqual(result["results"][0]["linked_file"], FILENAME)
            self.assertEqual(result["results"][0]["sha"], SHA)
            request.assert_called_once_with(f"https://huggingface.co/api/models/{REPO}/revision/main?blobs=true")
            with self.assertRaises(StudioError):
                self.client.search(f"https://huggingface.co/{REPO}/tree/" + "b" * 40)
            request.reset_mock()
            for url in ("https://example.com/org/demo", "https://huggingface.co/org/demo?token=hidden",
                        "https://huggingface.co/org/demo/resolve/main/%2e%2e/test.gguf"):
                with self.assertRaises(StudioError):
                    self.client.search(url)
            request.assert_not_called()

    def pull(self):
        return self.client.pull(REPO, SHA, self.library, selected_files=[FILENAME])

    def download(self, **kwargs):
        body = fixture()
        kwargs["dest_path"].write_bytes(body)
        return {"path": FILENAME, "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}

    def test_offline_reuse_and_same_size_damage(self):
        tree = [{"path": FILENAME, "size": len(fixture())}]
        with patch.object(self.client, "list_tree", return_value=tree) as listing, \
                patch.object(self.client, "_download_one_file", side_effect=self.download) as download:
            item = self.pull()
            self.assertTrue(self.pull()["reused"])
            path = Path(item["local_dir"]) / FILENAME
            path.write_bytes(fixture()[:-1] + b"1")
            with self.assertRaisesRegex(StudioError, "incomplete or changed"):
                self.pull()
            self.assertEqual(listing.call_count, 1)
            self.assertEqual(download.call_count, 1)

    def test_truncated_download_never_published(self):
        tree = [{"path": FILENAME, "size": len(fixture()) + 1}]
        with patch.object(self.client, "list_tree", return_value=tree), \
                patch.object(self.client, "_download_one_file", side_effect=self.download):
            with self.assertRaises(StudioError):
                self.pull()
        self.assertEqual(self.cli("downloads")["pulled_models"], [])

    def test_disk_shortage_never_opens_transport(self):
        tree = [{"path": FILENAME, "size": len(fixture())}]
        with patch.object(self.client, "list_tree", return_value=tree), \
                patch.object(self.client, "_download_one_file") as download, \
                patch("dataforge_workbench.studio.huggingface.free_disk_bytes", return_value=0):
            with self.assertRaisesRegex(StudioError, "Insufficient free space"):
                self.pull()
            download.assert_not_called()

    def test_unknown_disk_and_memory_are_not_zero(self):
        from dataforge_workbench.studio.gguf_library import free_disk_bytes
        from dataforge_workbench.studio.hf_catalog import estimate_model_hardware_fit

        with patch("shutil.disk_usage", side_effect=OSError):
            self.assertIsNone(free_disk_bytes(self.library))
        self.assertEqual(estimate_model_hardware_fit(10**9)["fit_tier"], "UNKNOWN")
        self.assertEqual(estimate_model_hardware_fit(10**9, ram_bytes=1024**2)["fit_tier"], "TOO_LARGE")

    def test_empty_shared_store_with_workspace_store(self):
        from dataforge_workbench.studio.model_store import model_store_get_config

        self.shared_store.mkdir(parents=True)
        self.assertEqual(model_store_get_config()["directory"], str(self.shared_store))
        self.assertEqual(self.cli("downloads")["pulled_models"], [])

        self.worker("import", str(self.src))
        items = self.cli("downloads")["pulled_models"]
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertTrue(Path(item["local_dir"]).is_relative_to(self.library / "models"))
        self.assertEqual(item["gguf_origin"]["source"], "unknown")
        self.assertIsNone(item["gguf_origin"]["repo_id"])
        self.assertEqual(item["gguf_origin"]["files"][0]["sha256"], hashlib.sha256(fixture()).hexdigest())
        self.assertEqual(list(self.shared_store.iterdir()), [])

    def test_shared_store_merges_with_workspace_store(self):
        shared_one_body = chat_fixture([("general.name", "shared-one")])
        shared_two_body = chat_fixture([("general.name", "shared-two")])
        shared_one_dir, shared_one_sha = self._write_store_entry(
            self.shared_store,
            "org--shared-one--bbbbbbbbbbbb",
            "org/shared-one",
            "b" * 40,
            "shared-one-Q4_K_M.gguf",
            shared_one_body,
        )
        shared_two_dir, shared_two_sha = self._write_store_entry(
            self.shared_store,
            "org--shared-two--cccccccccccc",
            "org/shared-two",
            "c" * 40,
            "shared-two-Q8_0.gguf",
            shared_two_body,
        )
        self.worker("import", str(self.src))
        ws_sha = hashlib.sha256(fixture()).hexdigest()

        items = self.cli("downloads")["pulled_models"]
        self.assertEqual(len(items), 3)

        workspace_item = items[0]
        self.assertTrue(Path(workspace_item["local_dir"]).is_relative_to(self.library / "models"))
        self.assertEqual(workspace_item["gguf_origin"]["source"], "unknown")
        self.assertIsNone(workspace_item["gguf_origin"]["repo_id"])
        self.assertEqual(workspace_item["gguf_origin"]["files"][0]["sha256"], ws_sha)

        shared_items = items[1:]
        for item in shared_items:
            self.assertTrue(Path(item["local_dir"]).is_relative_to(self.shared_store))
        by_repo = {item["repo_id"]: item for item in shared_items}
        self.assertEqual(set(by_repo), {"org/shared-one", "org/shared-two"})

        one = by_repo["org/shared-one"]
        self.assertEqual(one["local_dir"], str(shared_one_dir))
        self.assertEqual(one["artifact_path"], str(shared_one_dir / "shared-one-Q4_K_M.gguf"))
        self.assertEqual(
            (one["gguf_origin"]["source"], one["gguf_origin"]["repo_id"], one["gguf_origin"]["revision"]),
            ("hub", "org/shared-one", "b" * 40),
        )
        self.assertEqual(
            one["gguf_origin"]["files"],
            [{"filename": "shared-one-Q4_K_M.gguf", "sha256": shared_one_sha}],
        )

        two = by_repo["org/shared-two"]
        self.assertEqual(two["local_dir"], str(shared_two_dir))
        self.assertEqual(two["artifact_path"], str(shared_two_dir / "shared-two-Q8_0.gguf"))
        self.assertEqual(
            (two["gguf_origin"]["source"], two["gguf_origin"]["repo_id"], two["gguf_origin"]["revision"]),
            ("hub", "org/shared-two", "c" * 40),
        )
        self.assertEqual(
            two["gguf_origin"]["files"],
            [{"filename": "shared-two-Q8_0.gguf", "sha256": shared_two_sha}],
        )

        verified = self.worker("verify", one["gguf_verify_id"])
        self.assertEqual(verified["verified_gguf"], one["gguf_verify_id"])
        self.assertEqual(verified["pulled_models"][0]["chat_preflight"]["model_sha256"], shared_one_sha)
