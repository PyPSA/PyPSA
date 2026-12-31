# SPDX-License-Identifier: MIT
"""Count individual pandas writes by LPF output. Does not measure elapsed time."""

from __future__ import annotations

import json
import logging
from collections import Counter
from unittest.mock import patch

from pandas.core.indexing import _iLocIndexer, _LocIndexer

from measure import fingerprint, result_frames, set_options, stack
from networks import ring


def trace(size, mode):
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
    calls = Counter({name: 0 for name in frames})
    assignments = []
    one = _iLocIndexer._setitem_single_column
    put = _LocIndexer.__setitem__

    def count(self, *args, **kwargs):
        frame = targets.get(id(self.obj))
        if frame:
            calls[frame] += 1
        return one(self, *args, **kwargs)

    def assign(self, key, value):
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
    assert result_frames(n).keys() == frames.keys()
    assert all(id(v) in targets for v in result_frames(n).values())
    return {
        "mode": mode,
        "size": size,
        "calls": dict(calls),
        "assignments": assignments,
        "frames": fingerprint(n),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    logging.getLogger("pypsa").setLevel(logging.ERROR)
    set_options()
    print(json.dumps({"stack": stack()}), flush=True)
    for mode in ["plain", "period", "subset", "reversed"]:
        print(json.dumps(trace(250, mode)), flush=True)
