from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
def canonical_json(value: Any) -> str:
    def clean(item: Any) -> Any:
        if isinstance(item, np.generic):
            return clean(item.item())
        if isinstance(item, np.ndarray):
            return clean(item.tolist())
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, float) and not np.isfinite(item):
            return None
        if isinstance(item, dict):
            return {str(key): clean(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(value) for value in item]
        return item

    return json.dumps(clean(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def digest(*values: Any) -> str:
    payload = hashlib.sha256()
    for value in values:
        payload.update(canonical_json(value).encode("utf-8"))
        payload.update(b"\0")
    return payload.hexdigest()


def bytes_digest(*arrays: np.ndarray) -> str:
    payload = hashlib.sha256()
    for source in arrays:
        array = np.ascontiguousarray(source)
        payload.update(str(array.dtype).encode("ascii"))
        payload.update(str(array.shape).encode("ascii"))
        if array.dtype.kind in "OUS":
            payload.update("\n".join(map(str, array.reshape(-1))).encode("utf-8"))
        elif array.size:
            payload.update(memoryview(array).cast("B"))
        payload.update(b"\0")
    return payload.hexdigest()


