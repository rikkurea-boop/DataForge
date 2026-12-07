import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any


def compute_stage_signature(
    *,
    stage_class: str,
    stage_version: str,
    non_secret_config: Mapping[str, Any],
    schema_version: str,
    input_dependency_hashes: Sequence[str],
) -> str:
    canonical = json.dumps(
        {
            "stage_class": stage_class,
            "stage_version": stage_version,
            "non_secret_config": non_secret_config,
            "schema_version": schema_version,
            "input_dependency_hashes": list(input_dependency_hashes),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"
