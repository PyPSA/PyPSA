# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Time the OGS composite library on a synthetic document of about 100k components.

    cd /tmp && /home/user/venv/bin/python /home/user/pypsa/test/benchmarks/ogs_timing.py

A synthetic network (20k AC buses, 20k loads with a series, 20k lines, 15k
gas and 15k wind generators, 5k extendable generators, 5k storage units, 24
hourly snapshots) is written with `test/ogs_writer.py` (timed apart, not part
of the measurement). `lib.build` then runs in a fresh process per setting,
with validation on and off, and the phases of `n.ogs_data.timings` are
printed with the components per second of each. A further process profiles
`lib.build(validate=False)` and checks that `n.add` gets frames of one block.
Last, a variant at a tenth of the size is built and solved with HiGHS.

Options: `--scale 0.5` shrinks the document, `--opt-scale 0` skips the solve,
`--keep DIR` writes the documents to DIR and keeps them.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TEST = HERE.parent
#: The counts at scale 1.
COUNTS = {
    "buses": 20_000,
    "loads": 20_000,
    "lines": 20_000,
    "gas": 15_000,
    "wind": 15_000,
    "extendable": 5_000,
    "storage": 5_000,
}
SNAPSHOTS = 24


def synthetic(scale: float = 1.0, seed: int = 0):
    """Return a synthetic pypsa.Network of about `100k * scale` components."""
    import pypsa  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    k = {key: max(int(v * scale), 2) for key, v in COUNTS.items()}
    nb = k["buses"]
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2030-01-01", periods=SNAPSHOTS, freq="h"))
    hours = np.arange(SNAPSHOTS)
    n.add(
        "Carrier", ["AC", "gas", "wind", "battery"], co2_emissions=[0.0, 0.2, 0.0, 0.0]
    )
    buses = pd.Index([f"bus{i}" for i in range(nb)])
    n.add("Bus", buses, v_nom=380.0, carrier="AC")

    # loads: a daily profile, every bus one load
    loads = pd.Index([f"load{i}" for i in range(k["loads"])])
    base = rng.uniform(5, 15, len(loads))
    shape = 1 + 0.3 * np.sin(2 * np.pi * (hours - 6) / 24)
    p_set = pd.DataFrame(np.outer(shape, base), index=n.snapshots, columns=loads)
    n.add("Load", loads, bus=buses[np.arange(len(loads)) % nb], p_set=p_set)

    # lines: a ring, x/r in ohm, ample capacity
    lines = pd.Index([f"line{i}" for i in range(k["lines"])])
    i = np.arange(len(lines))
    n.add(
        "Line",
        lines,
        bus0=buses[i % nb],
        bus1=buses[(i + 1) % nb],
        x=rng.uniform(5, 20, len(lines)),
        r=rng.uniform(0.5, 2, len(lines)),
        s_nom=rng.uniform(500, 1500, len(lines)),
    )

    # fixed gas on the first buses, fixed wind on the last ones
    gas = pd.Index([f"gas{i}" for i in range(k["gas"])])
    n.add(
        "Generator",
        gas,
        bus=buses[np.arange(len(gas)) % nb],
        carrier="gas",
        p_nom=rng.uniform(20, 40, len(gas)),
        marginal_cost=rng.uniform(30, 80, len(gas)),
        efficiency=rng.uniform(0.35, 0.6, len(gas)),
    )
    wind = pd.Index([f"wind{i}" for i in range(k["wind"])])
    p_max_pu = pd.DataFrame(
        rng.uniform(0, 1, (SNAPSHOTS, len(wind))), index=n.snapshots, columns=wind
    )
    n.add(
        "Generator",
        wind,
        bus=buses[(nb - 1 - np.arange(len(wind))) % nb],
        carrier="wind",
        p_nom=rng.uniform(5, 20, len(wind)),
        marginal_cost=0.0,
        p_max_pu=p_max_pu,
    )

    # extendable gas, no existing capacity
    ext = pd.Index([f"extgas{i}" for i in range(k["extendable"])])
    n.add(
        "Generator",
        ext,
        bus=buses[(nb - 1 - np.arange(len(ext))) % nb],
        carrier="gas",
        p_nom_extendable=True,
        p_nom_max=200.0,
        capital_cost=rng.uniform(4e4, 8e4, len(ext)),
        marginal_cost=rng.uniform(40, 90, len(ext)),
        efficiency=0.5,
    )

    su = pd.Index([f"battery{i}" for i in range(k["storage"])])
    n.add(
        "StorageUnit",
        su,
        bus=buses[(np.arange(len(su)) * 4) % nb],
        carrier="battery",
        p_nom=rng.uniform(5, 20, len(su)),
        max_hours=4.0,
        efficiency_store=0.95,
        efficiency_dispatch=0.95,
        marginal_cost=0.1,
        cyclic_state_of_charge=False,
    )
    return n


def components(n) -> int:
    """Return the number of components a network holds, carriers left out."""
    return sum(
        len(c.static) for c in n.components if c.name not in ("Carrier", "SubNetwork")
    )


def peak_mb() -> float:
    """Return the peak resident memory of this process in MB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def write(scale: float, directory: Path) -> dict:
    """Build the synthetic network and write it as OGS documents; time both."""
    sys.path.insert(0, str(TEST))
    from ogs_writer import Writer  # noqa: PLC0415

    t0 = time.perf_counter()
    n = synthetic(scale)
    t1 = time.perf_counter()
    w = Writer(n)
    prof = cProfile.Profile()
    prof.enable()
    path = w.write(directory)
    prof.disable()
    t2 = time.perf_counter()
    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(6)
    return {
        "path": str(path),
        "network": t1 - t0,
        "writer": t2 - t1,
        "components": components(n),
        "writer_profile": s.getvalue(),
    }


def child(args: list[str]) -> None:
    """Build in this process and print the timings as JSON (`_build <path> <validate> <mode>`)."""
    from pypsa.composite_lib.ogs import OGSchemas  # noqa: PLC0415

    path, validate, mode = args[0], args[1] == "1", args[2]
    lib = OGSchemas()
    out: dict = {}
    blocks: list = []
    if mode == "profile":
        import pypsa  # noqa: PLC0415

        add = pypsa.Network.add

        def spy(self, class_name, *a, **kw):
            for p, v in kw.items():
                if isinstance(v, pd.DataFrame):
                    blocks.append((str(class_name), p, v._mgr.nblocks, list(v.shape)))
            return add(self, class_name, *a, **kw)

        prof = cProfile.Profile()
        setattr(pypsa.Network, "add", spy)  # noqa: B010
        prof.enable()
        n = lib.build(path, validate=validate)
        prof.disable()
        setattr(pypsa.Network, "add", add)  # noqa: B010
        stats = pstats.Stats(prof)
        rows = []
        for (file, line, fn), (_, _, tt, ct, _) in stats.stats.items():  # type: ignore[attr-defined]
            if "composite_lib" in file or file.endswith("pypsa/composites.py"):
                rows.append((ct, tt, f"{Path(file).name}:{line} {fn}"))
        rows.sort(reverse=True)
        out["hot"] = rows[:15]
        s = io.StringIO()
        stats.stream = s  # type: ignore[attr-defined]
        stats.sort_stats("tottime").print_stats(15)
        out["tottime"] = s.getvalue()
        # what `data.get` returns, per type (translations are cached)
        data = n.ogs_data  # type: ignore[attr-defined]
        out["get_blocks"] = {
            t: {
                p: v._mgr.nblocks
                for p, v in data.get(t).items()
                if isinstance(v, pd.DataFrame)
            }
            for t in data.component_types + data.composite_types
        }
        out["add_blocks"] = blocks
    else:
        t0 = time.perf_counter()
        n = lib.build(path, validate=validate)
        out["total"] = time.perf_counter() - t0
    data = n.ogs_data  # type: ignore[attr-defined]
    out["timings"] = data.timings
    out["rows"] = {t: len(r) for t, r in data.rows.items()}
    out["components"] = components(n)
    out["peak_mb"] = peak_mb()
    if mode == "optimize":
        t0 = time.perf_counter()
        status = n.optimize(solver_name="highs", log_to_console=False)
        out["optimize"] = time.perf_counter() - t0
        out["status"] = list(status)
        out["objective"] = float(n.objective or 0.0)
    print("@@JSON" + json.dumps(out))


def run(path: str, validate: bool, mode: str = "time") -> dict:
    """Run one build in a fresh process (from /tmp, so the checkout does not shadow pypsa)."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "_build",
        path,
        str(int(validate)),
        mode,
    ]
    p = subprocess.run(
        cmd, capture_output=True, text=True, cwd=tempfile.gettempdir(), check=False
    )
    line = next((x for x in p.stdout.splitlines() if x.startswith("@@JSON")), None)
    if p.returncode or line is None:
        sys.stderr.write(p.stdout[-3000:] + p.stderr[-5000:])
        msg = f"{' '.join(cmd)} failed"
        raise RuntimeError(msg)
    return json.loads(line[len("@@JSON") :])


def phases(timings: dict) -> dict[str, float]:
    """Return the timings summed into the phases of the report."""
    out = {k: timings.get(k, 0.0) for k in ("parse", "validate", "index")}
    out["translate"] = sum(v for k, v in timings.items() if k.startswith("translate "))
    out["n.add"] = sum(v for k, v in timings.items() if k.startswith("n.add "))
    out["register"] = timings.get("register", 0.0)
    out["groups and overrides"] = timings.get("groups and overrides", 0.0)
    out["sum of phases"] = sum(out.values())
    return out


def main() -> None:
    """Write the document, time the builds, profile, solve the small variant."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--opt-scale", type=float, default=0.1)
    ap.add_argument("--keep", type=Path)
    a = ap.parse_args()
    tmp = tempfile.TemporaryDirectory()
    root = a.keep or Path(tmp.name)

    w = write(a.scale, root / "big")
    size = sum(f.stat().st_size for f in (root / "big").iterdir()) / 2**20
    print(
        f"network {w['network']:.1f} s, writer {w['writer']:.1f} s (not measured), "
        f"{w['components']} PyPSA components, documents {size:.0f} MB"
    )
    print(
        "writer profile, by own time:\n"
        + "\n".join(w["writer_profile"].splitlines()[-10:])
    )

    res = {v: run(w["path"], v) for v in (True, False)}
    n_ogs = sum(res[False]["rows"].values())
    print(f"\nOGS rows {n_ogs}, PyPSA components built {res[False]['components']}")
    print(
        f"{'phase':<22}{'validate on':>12}{'comp/s':>12}{'validate off':>14}{'comp/s':>12}"
    )
    p_on, p_off = phases(res[True]["timings"]), phases(res[False]["timings"])
    for k in p_on:
        cells = []
        for p in (p_on, p_off):
            rate = f"{n_ogs / p[k]:,.0f}" if p[k] > 1e-9 else "-"
            cells.append((p[k], rate))
        print(
            f"{k:<22}{cells[0][0]:>12.2f}{cells[0][1]:>12}{cells[1][0]:>14.2f}{cells[1][1]:>12}"
        )
    print(
        f"{'build wall':<22}{res[True]['total']:>12.2f}{'':>12}{res[False]['total']:>14.2f}"
    )
    print(
        f"{'peak RSS MB':<22}{res[True]['peak_mb']:>12.0f}{'':>12}{res[False]['peak_mb']:>14.0f}"
    )
    print("\nper type (validate off): rows, translate s, n.add s")
    for t, nrows in res[False]["rows"].items():
        tm = res[False]["timings"]
        print(
            f"  {t:<28}{nrows:>8}{tm.get(f'translate {t}', 0):>9.2f}{tm.get(f'n.add {t}', 0):>9.2f}"
        )

    prof = run(w["path"], False, "profile")
    print(
        "\ncProfile of lib.build(validate=False), composite_lib and composites.py by cumulative time:"
    )
    for ct, tt, name in prof["hot"]:
        print(f"  {ct:8.2f} cum {tt:8.2f} own  {name}")
    print(
        "\nall functions by own time:\n" + "\n".join(prof["tottime"].splitlines()[-18:])
    )
    print("\nframes from data.get, blocks per frame:", prof["get_blocks"])
    multi = [b for b in prof["add_blocks"] if b[2] != 1]
    print(
        f"frames n.add received: {len(prof['add_blocks'])}, of more than one block: {multi}"
    )

    if a.opt_scale > 0:
        ws = write(a.opt_scale, root / "small")
        r = run(ws["path"], True, "optimize")
        print(
            f"\nsmall variant: {r['components']} components, build {r['total']:.1f} s, "
            f"optimize {r['optimize']:.1f} s, status {r['status']}, objective {r['objective']:.4g}"
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_build":
        child(sys.argv[2:])
    else:
        main()
