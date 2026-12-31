# SPDX-License-Identifier: MIT
"""Count individual pandas writes by LPF output. Does not measure elapsed time."""

from __future__ import annotations

import json
import logging
from collections import Counter
from unittest.mock import patch

from bench import progress, require
from measure import fingerprint, result_frames, set_options, stack
from networks import ring
from pandas.core.indexing import _iLocIndexer, _LocIndexer


def trace(size: int, mode: str) -> dict[str, object]:
    """Count column updates and record row selectors for a single LPF solve."""
    n = ring(size, 24, kind="period" if mode != "plain" else "hour")
    n.lpf(n.snapshots[:1])
    select = {
        "plain": n.snapshots,
        "period": n.snapshots,
        "reversed": n.snapshots[::-1],
        "subset": n.snapshots[[1, 0, 3]],
    }[mode]
    frames = result_frames(n)
    targets = {id(f): k for k, f in frames.items()}
    calls = Counter(dict.fromkeys(frames, 0))
    assignments = []
    one = _iLocIndexer._setitem_single_column
    put = _LocIndexer.__setitem__

    def count(self: _iLocIndexer, *args: object, **kwargs: object) -> None:
        frame = targets.get(id(self.obj))
        if frame:
            calls[frame] += 1
        return one(self, *args, **kwargs)

    def assign(self: _LocIndexer, key: object, value: object) -> None:
        frame = targets.get(id(self.obj))
        if frame and isinstance(key, tuple):
            row_type = type(key[0]).__name__
            assignments.append([frame, row_type, type(value).__name__])
        return put(self, key, value)

    with (
        patch.object(_iLocIndexer, "_setitem_single_column", count),
        patch.object(_LocIndexer, "__setitem__", assign),
    ):
        n.lpf(select, skip_pre=True)
    outputs = result_frames(n)
    require(outputs.keys() == frames.keys(), "LPF output names changed during tracing")
    require(
        all(id(v) in targets for v in outputs.values()),
        "LPF replaced a traced data frame",
    )
    return {
        "mode": mode,
        "size": size,
        "calls": dict(calls),
        "assignments": assignments,
        "frames": fingerprint(n),
    }


if __name__ == "__main__":
    if not __debug__:
        msg = "Run without -O"
        raise RuntimeError(msg)
    logging.getLogger("pypsa").setLevel(logging.ERROR)
    set_options()
    progress(json.dumps({"stack": stack()}))
    for mode in ["plain", "period", "subset", "reversed"]:
        progress(json.dumps(trace(250, mode)))
