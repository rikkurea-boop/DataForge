import hashlib
import json
from collections.abc import Sequence


def compute_batch_identity(
    *,
    item_identities: Sequence[str],
    batch_contract_version: str,
) -> str:
    canonical = json.dumps(
        {
            "batch_contract_version": batch_contract_version,
            "item_identities": list(item_identities),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"
