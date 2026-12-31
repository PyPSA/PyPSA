# SPDX-License-Identifier: MIT
"""Exercise snapshots, bus order, ports and public examples. Timings are separate."""

from __future__ import annotations

import argparse
import logging
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pypsa
from pandas.core.indexing import _LocIndexer

from measure import (
    balance,
    fingerprint,
    result_frames,
    set_options,
    stack,
    write_record,
)
from networks import bare, check_radial, islands, radial, ring, tree


@contextmanager
def capture(n):
    """Observe the selected bus writing operation only, outside benchmark runs."""
    assignments = []
    setter = _LocIndexer.__setitem__

    def check(self, key, value):
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[0], (pd.Index, slice))
            and isinstance(key[1], pd.Index)
            and self.obj is n.c.buses.dynamic.p
        ):
            rows, columns = key
            if isinstance(rows, slice):
                assert rows == slice(None)
                rows = self.obj.index
            info = {"shape": [len(rows), len(columns)]}
            if isinstance(value, pd.DataFrame):
                assert value.index.equals(rows)
                assert value.columns.equals(columns)
                info.update(kind="frame", blocks=int(value._mgr.nblocks))
            elif np.ndim(value) == 0:
                assert value == 0
                info.update(kind="scalar", ndim=int(np.ndim(value)))
            else:
                assert isinstance(value, np.ndarray)
                assert list(value.shape) == info["shape"]
                info.update(kind="array")
            assignments.append(info)
        return setter(self, key, value)

    with patch.object(_LocIndexer, "__setitem__", check):
        yield assignments
    assert assignments, "No bus assignment observed"


def cases(seeds, examples):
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


def solve(name, n, mode):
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
        assert len(n.c.sub_networks.static) == 1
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
        assert (n.c.buses.dynamic.p == 0).all().all()
    elif name.startswith("islands/"):
        assert (n.c.lines.dynamic.p0["off"] == 0).all()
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
        assert n.c.links.dynamic.p_set.empty
        assert n.c.links.static.p_set.isna().all()
    if name.startswith("scheduled/"):
        pd.testing.assert_frame_equal(
            n.c.links.dynamic.p0.loc[sel],
            n.c.links.dynamic.p_set.loc[sel],
            check_exact=True,
        )
    for key, frame in result_frames(n).items():
        if raw_links and key in ("Link.p0", "Link.p1"):
            touched = n.snapshots if how == "reuse" else sel
            assert frame.loc[touched].isna().all().all()
            untouched = frame.loc[~frame.index.isin(touched)]
            assert (untouched == 0).all().all()
            missing[key] = int(frame.isna().sum().sum())
        else:
            assert np.isfinite(frame.to_numpy()).all(), (name, key)
    residue = balance(n)
    assert residue < 1e-7, (name, residue)
    return {
        "case": name,
        "assignments": assignments,
        "frames": fingerprint(n),
        "expected_missing": missing,
        "imbalance_MW": residue,
    }


def main():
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
        raise ValueError("Run without -O and specify a nonnegative number of seeds")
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
                print(i, name, flush=True)
    print("Passed", i, flush=True)


if __name__ == "__main__":
    main()
