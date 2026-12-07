import os

import pytest

from dataforge_workbench.security.secrets import (
    FileFallbackSecretBackend, InMemorySecretBackend, SECRET_HF_TOKEN, WorkspaceSecretVault, secure_wipe_file,
)


SERVICE = "com.dataforge.desktop"
ACCOUNT = "ws:hf_token"


def test_get_and_delete_reject_symlinked_secret_directory(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    backend = FileFallbackSecretBackend(workspace)
    victim = outside / backend.slot_path(ACCOUNT).name
    victim.write_text("keep-fixture")
    (workspace / ".secrets").symlink_to(outside, target_is_directory=True)
    assert backend.get(SERVICE, ACCOUNT) is None
    assert backend.delete(SERVICE, ACCOUNT) is False
    assert victim.read_text() == "keep-fixture"
    with pytest.raises(OSError, match="symlink"):
        secure_wipe_file(backend.slot_path(ACCOUNT))


def test_secret_file_symlink_is_not_read_or_wiped(tmp_path):
    backend = FileFallbackSecretBackend(tmp_path)
    backend.secrets_dir.mkdir()
    victim = tmp_path / "outside"
    victim.write_text("keep-fixture")
    backend.slot_path(ACCOUNT).symlink_to(victim)
    assert backend.get(SERVICE, ACCOUNT) is None
    assert backend.delete(SERVICE, ACCOUNT) is True
    assert victim.read_text() == "keep-fixture"


def test_legacy_migration_does_not_read_through_symlinked_secret_directory(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "hf_token.secret"
    victim.write_text("keep-fixture")
    (workspace / ".secrets").symlink_to(outside, target_is_directory=True)
    vault = WorkspaceSecretVault(workspace, backend=InMemorySecretBackend())
    assert vault.migrate_legacy_file(SECRET_HF_TOKEN, workspace / ".secrets" / victim.name) is False
    assert vault.get_secret(SECRET_HF_TOKEN) is None
    assert victim.read_text() == "keep-fixture"


@pytest.mark.skipif(os.name != "posix", reason="directory descriptors")
@pytest.mark.parametrize("operation", ["get", "set", "delete"])
@pytest.mark.parametrize("swap_component", ["workspace", "secrets"])
def test_secret_operations_pin_parent_before_directory_swap(tmp_path, monkeypatch, operation, swap_component):
    backend = FileFallbackSecretBackend(tmp_path / "workspace")
    backend.set(SERVICE, ACCOUNT, "original-fixture")
    outside_root = tmp_path / "outside"
    outside = outside_root / ".secrets" if swap_component == "workspace" else outside_root
    outside.mkdir(parents=True)
    victim = outside / backend.slot_path(ACCOUNT).name
    victim.write_text("outside-fixture")
    parked = tmp_path / "parked"
    opened = os.open
    swapped = False

    def swap_parent(path, flags, *args, **kwargs):
        nonlocal swapped
        fd = opened(path, flags, *args, **kwargs)
        at_workspace = swap_component == "workspace" and path == backend.workspace
        at_secrets = swap_component == "secrets" and path == backend.secrets_dir.name and kwargs.get("dir_fd") is not None
        if not swapped and (at_workspace or at_secrets):
            swapped = True
            directory = backend.workspace if swap_component == "workspace" else backend.secrets_dir
            directory.rename(parked)
            directory.symlink_to(outside_root, target_is_directory=True)
        return fd

    monkeypatch.setattr(os, "open", swap_parent)
    parked_secrets = parked / ".secrets" if swap_component == "workspace" else parked
    if operation == "get":
        assert backend.get(SERVICE, ACCOUNT) == "original-fixture"
    elif operation == "set":
        backend.set(SERVICE, ACCOUNT, "replacement-fixture")
        assert (parked_secrets / victim.name).read_text() == "replacement-fixture"
    else:
        assert backend.delete(SERVICE, ACCOUNT) is True
        assert not (parked_secrets / victim.name).exists()
    assert swapped
    assert victim.read_text() == "outside-fixture"


def test_normal_secret_delete_wipes_open_inode_before_unlink(tmp_path):
    backend = FileFallbackSecretBackend(tmp_path)
    backend.set(SERVICE, ACCOUNT, "fixture")
    if os.name == "nt":
        assert backend.delete(SERVICE, ACCOUNT) is True
        assert not backend.slot_path(ACCOUNT).exists()
    else:
        with backend.slot_path(ACCOUNT).open("rb") as original:
            assert backend.delete(SERVICE, ACCOUNT) is True
            assert original.read() == b"\0" * len("fixture")
    assert backend.get(SERVICE, ACCOUNT) is None
    assert backend.delete(SERVICE, ACCOUNT) is False
