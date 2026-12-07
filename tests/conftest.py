import os

import pytest


@pytest.fixture
def local_worker_on_windows(monkeypatch):
    """Exercise trusted test scripts on Windows using Studio's explicit override."""
    if os.name == "nt":
        monkeypatch.setenv("DATAFORGE_SANDBOX_MODE", "off")


@pytest.fixture
def community_plugin_worker_on_windows(monkeypatch):
    """Exercise the real child protocol with controlled fixture plugins on Windows."""
    if os.name == "nt":
        from dataforge_workbench.plugins import host
        from dataforge_workbench.security.sandbox import SandboxedLaunch

        def prepare_fixture(command, policy):
            assert policy.mode == "enforce"
            return SandboxedLaunch(argv=command)

        monkeypatch.setattr(host, "prepare_sandboxed_command", prepare_fixture)
