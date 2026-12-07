from dataforge_workbench.diagnostics.catalog import CATALOG, make_finding
from dataforge_workbench.domain import DiagnosticSeverity


def test_desktop_diagnostics_are_exact_and_additive() -> None:
    expected = {
        "DF614": "DESKTOP_PROTOCOL_VERSION_UNSUPPORTED",
        "DF615": "DESKTOP_FRAME_INVALID",
        "DF616": "DESKTOP_FRAME_TOO_LARGE",
        "DF617": "DESKTOP_JSON_INVALID",
        "DF618": "DESKTOP_REQUEST_INVALID",
        "DF619": "DESKTOP_METHOD_UNSUPPORTED",
        "DF620": "DESKTOP_SIDECAR_UNAVAILABLE",
        "DF621": "DESKTOP_SIDECAR_START_FAILED",
        "DF622": "DESKTOP_HANDSHAKE_FAILED",
        "DF623": "DESKTOP_HANDSHAKE_TIMEOUT",
        "DF624": "DESKTOP_SIDECAR_CRASHED",
        "DF625": "DESKTOP_CHANNEL_CLOSED",
        "DF626": "DESKTOP_REQUEST_TIMEOUT",
        "DF627": "DESKTOP_RESPONSE_INVALID",
        "DF628": "DESKTOP_SHUTDOWN_FAILED",
        "DF629": "DESKTOP_INTERNAL_ERROR",
    }
    assert {code: CATALOG[code].safe_summary for code in expected} == expected
    assert all(CATALOG[code].severity == DiagnosticSeverity.ERROR for code in expected)
    assert not any(f"DF{code}" in CATALOG for code in range(630, 700))
    assert all(not CATALOG[code].auto_fixable for code in expected)


def test_desktop_diagnostic_finding_uses_existing_domain_contract() -> None:
    finding = make_finding("DF623")
    assert finding.code == "DF623"
    assert finding.safe_summary == "DESKTOP_HANDSHAKE_TIMEOUT"
    assert finding.severity == DiagnosticSeverity.ERROR
    assert finding.evidence == {}
