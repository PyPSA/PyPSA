# SPDX-License-Identifier: MIT
"""One Python environment per variant. Read benchmark requests from stdin."""

from __future__ import annotations

import gc
import json
import logging
import sys
import time
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.core.indexing import _iLocIndexer, _LocIndexer

from measure import (
    balance,
    fingerprint,
    result_frames,
    set_options,
    stack,
    write_record,
)
from networks import ring


@contextmanager
def paths(n):
    """Count pandas writes to Bus.p without adding overhead to timed trials."""
    original = _LocIndexer.__setitem__
    original_one = _iLocIndexer._setitem_single_column
    setter_counts = []

    def write(self, key, value):
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[1], pd.Index)
            and self.obj is n.c.buses.dynamic.p
        ):
            info = {
                "rhs": type(value).__name__,
                "rhs_blocks": value._mgr.nblocks
                if isinstance(value, pd.DataFrame)
                else None,
                "lhs_blocks": self.obj._mgr.nblocks,
                "single_column_calls": 0,
                "multi_index": isinstance(self.obj.index, pd.MultiIndex),
            }
            if isinstance(value, pd.DataFrame):
                rows = key[0]
                if isinstance(rows, slice):
                    assert rows == slice(None)
                    rows = self.obj.index
                assert value.index.equals(rows) and value.columns.equals(key[1])
            setter_counts.append(info)

            def count_one(indexer, *args, **kwargs):
                if indexer.obj is self.obj:
                    info["single_column_calls"] += 1
                return original_one(indexer, *args, **kwargs)

            with patch.object(_iLocIndexer, "_setitem_single_column", count_one):
                return original(self, key, value)
        return original(self, key, value)

    with patch.object(_LocIndexer, "__setitem__", write):
        yield setter_counts
    assert len(setter_counts) == 1


def sample(case, profile=False):
    size, steps, density, mode, kind = case
    n = ring(size, steps, density=density, kind=kind)
    selection = n.snapshots
    if mode != "full":
        n.lpf(selection[:1])
    if mode == "fragmented":
        p = n.c.buses.dynamic.p
        p["b0"] = p["b0"].copy()
        assert p._mgr.nblocks > 1
    if mode == "reversed":
        selection = selection[::-1]
    if mode == "partial":
        selection = selection[1::2]
    solve = n.lpf
    if mode == "sub":
        solve = n.c.sub_networks.static.obj.iloc[0].lpf
    assert mode in ["full", "warm", "fragmented", "reversed", "partial", "sub"]
    gc.collect()
    with paths(n) if profile else nullcontext() as records:
        begin = time.perf_counter_ns()
        solve(selection, skip_pre=mode != "full")
        elapsed = time.perf_counter_ns() - begin
    residue = balance(n)
    assert residue < 1e-7
    for f in result_frames(n).values():
        assert np.isfinite(f.to_numpy()).all()
    return {
        "case": case,
        "ns": None if profile else elapsed,
        "profile": records[0] if profile else None,
        "imbalance_MW": residue,
        "frames": fingerprint(n),
    }


def main():
    assert __debug__
    logging.getLogger("pypsa").setLevel(logging.ERROR)
    set_options()
    write_record(sys.stdout, stack())
    for line in sys.stdin:
        request = json.loads(line)
        if request == "stop":
            break
        result = sample(**request)
        gc.collect()
        write_record(sys.stdout, result)


if __name__ == "__main__":
    main()
