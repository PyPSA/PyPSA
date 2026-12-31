# SPDX-License-Identifier: MIT
"""Record LPF results without serialising models or storing network inputs."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

import pypsa
from pypsa.network import power_flow


def set_options(future=False):
    """Keep current behavior on 1.4.0, which predates these two options."""
    opts = getattr(pypsa.options, "future", None)
    for flag in ("inds_order", "string_dtype"):
        if hasattr(opts, flag):
            setattr(opts, flag, future)
        elif future:
            raise ValueError(f"PyPSA {pypsa.__version__} lacks future.{flag}")


def stack():
    source = Path(power_flow.__file__).read_bytes()
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "pypsa": pypsa.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "power_flow_sha256": hashlib.sha256(source).hexdigest(),
    }


def result_frames(n):
    """Select every nonempty time series populated by linear power flow."""
    result = {}
    names = {
        "Bus": ("p", "v_ang", "v_mag_pu"),
        **dict.fromkeys(n.one_port_components, ("p",)),
    }
    for c in n.components:
        keys = names.get(c.name, ())
        if c.name in n.branch_components:
            keys = tuple("p" + p for p in c.ports)
        for key in keys:
            if key in c.dynamic and not c.dynamic[key].empty:
                result[f"{c.name}.{key}"] = c.dynamic[key]
    assert {"Bus.p", "Bus.v_ang", "Bus.v_mag_pu"} <= result.keys()
    return dict(sorted(result.items()))


def label_token(axis):
    return (
        type(axis).__name__,
        axis.names,
        [str(level.dtype) for level in axis.levels]
        if axis.nlevels > 1
        else [str(axis.dtype)],
        axis.tolist(),
    )


def token(obj):
    return json.dumps(
        obj, sort_keys=True, default=str, separators=(",", ":"), allow_nan=False
    ).encode()


def fingerprint(n):
    """Hash ordered axis metadata, column dtypes and exact in-memory numeric bits."""
    result = {}
    for key, frame in result_frames(n).items():
        a = frame.to_numpy(copy=False)
        if a.dtype.kind not in "biufc":
            raise TypeError((key, a.dtype))
        meta = [
            a.shape,
            a.dtype.str,
            label_token(frame.index),
            label_token(frame.columns),
            [str(t) for t in frame.dtypes],
        ]
        h = hashlib.sha256(token(meta))
        # A Fortran layout is frequent. Bound the size of each contiguous copy.
        for start in range(0, len(frame), 128):
            h.update(np.ascontiguousarray(a[start : start + 128]).view(np.uint8))
        result[key] = {"shape": list(a.shape), "digest": h.hexdigest()}
    return result


def balance(n):
    """Largest absolute bus injection sum over each AC/DC island and snapshot."""
    cols = n.c.buses.static.sub_network
    return max(
        float(n.c.buses.dynamic.p[group].sum(axis=1).abs().max())
        for group in cols.groupby(cols).groups.values()
    )


def write_record(out, record):
    out.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    out.flush()
