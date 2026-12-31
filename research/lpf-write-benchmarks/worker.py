# SPDX-License-Identifier: MIT
"""One Python environment per variant. Read benchmark requests from stdin."""

from __future__ import annotations

import gc
import json
import logging
import sys
import time
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pandas as pd
from bench import require
from measure import (
    balance,
    fingerprint,
    result_frames,
    set_options,
    stack,
    write_record,
)
from networks import ring
from pandas.core.indexing import _iLocIndexer, _LocIndexer

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    import pypsa


@contextmanager
def paths(n: pypsa.Network) -> Iterator[list[dict[str, Any]]]:
    """Count pandas writes to Bus.p without adding overhead to timed trials."""
    original = _LocIndexer.__setitem__
    original_one = _iLocIndexer._setitem_single_column
    setter_counts = []

    def write(self: _LocIndexer, key: object, value: object) -> None:
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[1], pd.Index)
            and self.obj is n.c.buses.dynamic.p
        ):
            info: dict[str, Any] = {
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
                    require(rows == slice(None), "Expected a full row slice")
                    rows = self.obj.index
                require(value.index.equals(rows), "Injection row labels differ")
                require(value.columns.equals(key[1]), "Injection bus labels differ")
            setter_counts.append(info)

            def count_one(
                indexer: _iLocIndexer, *args: object, **kwargs: object
            ) -> None:
                if indexer.obj is self.obj:
                    info["single_column_calls"] += 1
                return original_one(indexer, *args, **kwargs)

            with patch.object(_iLocIndexer, "_setitem_single_column", count_one):
                return original(self, key, value)
        return original(self, key, value)

    with patch.object(_LocIndexer, "__setitem__", write):
        yield setter_counts
    require(len(setter_counts) == 1, "Expected one assignment to bus injections")


def sample(case: list[int | str], profile: bool = False) -> dict[str, object]:
    """Solve a fresh network and return its timing or pandas write profile."""
    size, steps, density, mode, kind = case
    if not (
        isinstance(size, int)
        and isinstance(steps, int)
        and isinstance(density, str)
        and isinstance(mode, str)
        and isinstance(kind, str)
    ):
        msg = f"Invalid benchmark case {case}"
        raise TypeError(msg)
    n = ring(size, steps, density=density, kind=kind)
    selection = n.snapshots
    if mode != "full":
        n.lpf(selection[:1])
    if mode == "fragmented":
        p = n.c.buses.dynamic.p
        p["b0"] = p["b0"].copy()
        require(p._mgr.nblocks > 1, "Injection frame did not fragment")
    if mode == "reversed":
        selection = selection[::-1]
    if mode == "partial":
        selection = selection[1::2]
    solve = n.lpf
    if mode == "sub":
        solve = n.c.sub_networks.static.obj.iloc[0].lpf
    require(
        mode in ["full", "warm", "fragmented", "reversed", "partial", "sub"],
        f"Unknown benchmark mode {mode}",
    )
    gc.collect()
    with paths(n) if profile else nullcontext() as records:
        begin = time.perf_counter_ns()
        solve(selection, skip_pre=mode != "full")
        elapsed = time.perf_counter_ns() - begin
    residue = balance(n)
    require(residue < 1e-7, f"Island imbalance of {residue} MW for {case}")
    for key, frame in result_frames(n).items():
        require(np.isfinite(frame.to_numpy()).all(), f"Non-finite values in {key}")
    return {
        "case": case,
        "ns": None if profile else elapsed,
        "profile": records[0] if records is not None else None,
        "imbalance_MW": residue,
        "frames": fingerprint(n),
    }


def main() -> None:
    """Serve newline-delimited JSON requests until the parent closes the pipe."""
    require(__debug__, "Run without -O")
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
