# SPDX-License-Identifier: MIT
"""Exercise snapshots, bus order, ports and public examples. Timings are separate."""

from __future__ import annotations

import argparse
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pandas as pd
from bench import progress, require
from measure import (
    balance,
    fingerprint,
    result_frames,
    set_options,
    stack,
    write_record,
)
from networks import bare, check_radial, islands, radial, ring, tree
from pandas.core.indexing import _LocIndexer

import pypsa

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import Any

    Mode = str | tuple[pd.Index, Callable[[], None]]


@contextmanager
def capture(n: pypsa.Network) -> Iterator[list[dict[str, Any]]]:
    """Observe the selected bus writing operation only, outside benchmark runs."""
    assignments = []
    setter = _LocIndexer.__setitem__

    def check(self: _LocIndexer, key: object, value: Any) -> None:
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[0], (pd.Index, slice))
            and isinstance(key[1], pd.Index)
            and self.obj is n.c.buses.dynamic.p
        ):
            rows, columns = key
            if isinstance(rows, slice):
                require(rows == slice(None), "Expected a full row slice")
                rows = self.obj.index
            info: dict[str, Any] = {"shape": [len(rows), len(columns)]}
            if isinstance(value, pd.DataFrame):
                require(value.index.equals(rows), "Injection row labels differ")
                require(value.columns.equals(columns), "Injection bus labels differ")
                info.update(kind="frame", blocks=int(value._mgr.nblocks))
            elif np.ndim(value) == 0:
                require(value == 0, "Expected a zero scalar injection")
                info.update(kind="scalar", ndim=int(np.ndim(value)))
            else:
                require(isinstance(value, np.ndarray), "Expected an injection array")
                require(
                    list(value.shape) == info["shape"], "Injection array shape differs"
                )
                info.update(kind="array")
            assignments.append(info)
        return setter(self, key, value)

    with patch.object(_LocIndexer, "__setitem__", check):
        yield assignments
    require(bool(assignments), "No bus assignment observed")


def cases(seeds: int, examples: bool) -> Iterator[tuple[str, pypsa.Network, Mode]]:
    """Yield named networks, snapshot selections and any independent checks."""
    for kind in ["period", "integer", "labels", "hour"]:
        for carrier in ["AC", "DC"]:
            for mode in ["full", "partial", "steps", "subnetwork", "reuse"]:
                yield (f"radial/{kind}/{carrier}/{mode}", radial(kind, carrier), mode)
        for connected in [False, True]:
            yield (f"bare/{kind}/{connected}", bare(kind, connected), "partial")
        for component in ["Link", "Process"]:
            for mode in ["full", "partial", "reuse"]:
                yield (
                    f"islands/{kind}/{component}/{mode}",
                    islands(kind, component),
                    mode,
                )
    for density in ["one", "middle", "none", "all"]:
        for kind in ["hour", "period"]:
            yield (
                f"ring/{density}/{kind}",
                ring(100, 6, density=density, kind=kind),
                "partial",
            )
    if examples:
        for name in ["scigrid_de", "ac_dc_meshed"]:
            for mode in ["full", "partial", "reuse"]:
                yield (f"example/{name}/{mode}", getattr(pypsa.examples, name)(), mode)
        for mode in ["full", "partial", "reuse"]:
            n = pypsa.examples.ac_dc_meshed()
            # Supply distinct, known schedules to the four unscheduled links.
            schedules = pd.DataFrame(
                np.arange(len(n.snapshots) * len(n.c.links.static)).reshape(
                    len(n.snapshots), -1
                )
                / 8,
                index=n.snapshots,
                columns=n.c.links.static.index,
            )
            n.c.links.dynamic.p_set = schedules
            yield (f"scheduled/ac_dc_meshed/{mode}", n, mode)
    for seed in range(seeds):
        n, sel, oracle = tree(seed)
        yield (f"tree/{seed}", n, (sel, oracle))


def solve(name: str, n: pypsa.Network, mode: Mode) -> dict[str, object]:
    """Solve and validate one case before recording its output fingerprints."""
    oracle = None
    before = None
    if isinstance(mode, tuple):
        sel, oracle = mode
        how = "tree"
    else:
        how = mode
        sel = n.snapshots if mode == "full" else n.snapshots[[5, 1, 3]]
    if how == "subnetwork":
        n.determine_network_topology()
        require(len(n.c.sub_networks.static) == 1, "Expected a single subnetwork")
    if how == "reuse":
        n.lpf()
        # Make stale outputs detectable on both axes. Leave unselected rows intact.
        before = {k: v.copy() for k, v in result_frames(n).items()}
        keep = n.snapshots[~n.snapshots.isin(sel)]
        n.c.buses.dynamic.p.loc[sel, :] = 12345.0
    with capture(n) as assignments:
        if how == "subnetwork":
            n.c.sub_networks.static.obj.iloc[0].lpf(sel)
        elif how == "steps":
            for i in (5, 1, 3):
                n.lpf(n.snapshots[[i]], skip_pre=(i != 5))
        else:
            n.lpf(sel, skip_pre=(how == "reuse"))
    if before is not None:
        for k, v in result_frames(n).items():
            pd.testing.assert_frame_equal(
                v.loc[keep], before[k].loc[keep], check_exact=True
            )
            pd.testing.assert_frame_equal(
                v.loc[sel], before[k].loc[sel], check_exact=True
            )
    if name.startswith("radial/"):
        check_radial(n, range(6) if how in ("full", "reuse") else (5, 1, 3))
    elif name.startswith("bare/"):
        require(
            (n.c.buses.dynamic.p == 0).all().all(),
            "Bare network has nonzero injections",
        )
    elif name.startswith("islands/"):
        require((n.c.lines.dynamic.p0["off"] == 0).all(), "Inactive line carries power")
        expected = pd.DataFrame(
            {
                "p": -np.array([2.0, 3, 5, 7, 11, 13])
                + np.array([2.0, -1, 1, 0, 3, 2])
                + 0.7 * np.arange(1, 7),
                "v": -np.array([1.0, 4, 0, 7, 5, 6]) - np.arange(1, 7),
                "z": np.array([-3.0, -2, -1, 1, 2, 3]) - 0.02,
            },
            index=n.snapshots,
        )
        np.testing.assert_allclose(
            n.c.buses.dynamic.p.loc[sel, expected.columns],
            expected.loc[sel],
            rtol=1e-12,
            atol=1e-12,
        )
    if oracle:
        oracle()
    missing = {}
    raw_links = name.startswith("example/ac_dc_meshed/")
    if raw_links:
        require(n.c.links.dynamic.p_set.empty, "Expected no dynamic link schedules")
        require(
            n.c.links.static.p_set.isna().all(),
            "Expected missing static link schedules",
        )
    if name.startswith("scheduled/"):
        pd.testing.assert_frame_equal(
            n.c.links.dynamic.p0.loc[sel],
            n.c.links.dynamic.p_set.loc[sel],
            check_exact=True,
        )
    for key, frame in result_frames(n).items():
        if raw_links and key in ("Link.p0", "Link.p1"):
            touched = n.snapshots if how == "reuse" else sel
            require(
                frame.loc[touched].isna().all().all(),
                f"Expected missing values in {key}",
            )
            untouched = frame.loc[~frame.index.isin(touched)]
            require((untouched == 0).all().all(), f"Unselected rows in {key} changed")
            missing[key] = int(frame.isna().sum().sum())
        else:
            require(
                np.isfinite(frame.to_numpy()).all(),
                f"Non-finite values in {name} {key}",
            )
    residue = balance(n)
    require(residue < 1e-7, f"Island imbalance of {residue} MW for {name}")
    return {
        "case": name,
        "assignments": assignments,
        "frames": fingerprint(n),
        "expected_missing": missing,
        "imbalance_MW": residue,
    }


def main() -> None:
    """Run the correctness matrix and save one JSON record per case."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--examples", action="store_true")
    p.add_argument(
        "--future",
        action="store_true",
        help="Opt into future index order and string behavior",
    )
    args = p.parse_args()
    if not __debug__ or args.seeds < 0:
        msg = "Run without -O and specify a nonnegative number of seeds"
        raise ValueError(msg)
    logging.getLogger("pypsa").setLevel(logging.ERROR)
    set_options(args.future)
    with args.out.open("x") as out:
        write_record(
            out,
            {
                "stack": stack(),
                "examples": args.examples,
                "future": args.future,
                "seeds": args.seeds,
            },
        )
        for i, (name, n, mode) in enumerate(cases(args.seeds, args.examples), start=1):
            try:
                write_record(out, solve(name, n, mode))
            except Exception as e:
                e.add_note(name)
                raise
            if i % 20 == 0:
                progress(f"{i} {name}")
    progress(f"Passed {i}")


if __name__ == "__main__":
    main()
