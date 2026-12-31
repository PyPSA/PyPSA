<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: MIT
-->

# When can PyPSA rebuild `p1` from `p0`?

A check for [PyPSA #2322](https://github.com/PyPSA/PyPSA/issues/2322) at [`715ffe8`](https://github.com/PyPSA/PyPSA/commit/715ffe853adb176d95b4e0f955997d8e32e9c6df). This experiment runs outside the importer and exporter. All reduced files are temporary.

**Check the branch labels in their stored order before reusing them.** PyPSA [filters all-default columns separately for each series](https://github.com/PyPSA/PyPSA/blob/715ffe853adb176d95b4e0f955997d8e32e9c6df/pypsa/network/io.py#L1475-L1495). The resulting NetCDF arrays have [their own branch coordinates](https://github.com/PyPSA/PyPSA/blob/715ffe853adb176d95b4e0f955997d8e32e9c6df/pypsa/network/io.py#L1213-L1239). Comparing only the values with `np.array_equal(p1, -p0)` discards this distinction.

## A two-line example

These are deliberately edited results for testing serialization. Each row covers two snapshots.

| Line | Original `p0` | Original `p1` | `p1` after ordinary import | `p1` if rebuilt with `p0` labels |
| --- | --- | --- | --- | --- |
| A | 15, 25 | 0, 0 | 0, 0 | −15, −25 |
| B | 0, 0 | −15, −25 | −15, −25 | 0, 0 |

The file contains `p0[A]` and `p1[B]`. Their values pass the positional check, but assigning the reconstructed series to A moves both readings off B. Reversing the column order can also swap readings when both columns survive. Keeping the original `p1` coordinate separately would be a different design.

[Seven small examples](examples.py) compare ordinary PyPSA reimport with an experimental reconstruction. Five are edited fixtures. A linear power flow and a resistive AC power flow are solved. Only the linear result and the identical fixture pass the strict check. The other cases cover membership, ordering, a one-step floating-point difference, signed zero and the AC result. All seven preserve the baseline values with the strict check.

## Four weeks of SciGRID

Using the issue's seed, scales and line changes, all 28 daily windows ended with `ok / optimal`. The export covers 672 hours, 852 lines and 96 transformers. The file sizes below are bytes on disk.

| File | Bytes | Change from full rewrite | What was removed |
| --- | ---: | ---: | --- |
| PyPSA export | 28,941,092 | +25,449 (0.09%) | None |
| Full xarray rewrite | 28,915,643 | 0 | None |
| Issue size comparison | 24,449,177 | -4,466,466 (-15.45%) | `lines_t_p1`, `transformers_t_p1` |
| Strict round trip | 24,405,499 | -4,510,144 (-15.60%) | lines `p1`, transformers `p1` |
| Numeric round trip | 24,405,499 | -4,510,144 (-15.60%) | lines `p1`, transformers `p1` |

Both policies saved **4,510,144 bytes (15.60%)** against the full rewrite. Neither branch type had any zero-sign differences in this dataset. The small signed-zero fixture distinguishes the two policies.

- **Size comparison.** The issue's method drops the `p1` data variables and retains the coordinate variables. It gives 28.9 to 24.4 MB here (decimal MB). This comparison does not restore the data. The full rewrite isolates the effect of reading and writing with xarray.
- **Round trips.** Each experimental file removes both the selected series and its private coordinate. A temporary attribute records the selected components. [The reader](mirror.py) acts only on that attribute. [The measurement](measure.py) reopens each file and checks the restored dataset with `xr.testing.assert_identical`. The strict variant also checks every decoded `p1` array byte for byte. NetCDF container bytes and variable order can change.
- **Scope.** The check requires matching finite floating-point arrays, dimensions, dtypes and unique ordered labels. It rejects unsupported metadata, shared target dimensions and ambiguous inputs. It applies to lines and transformers. It does not infer missing series in an existing file. An older reader would miss the omitted values, so an export option would need explicit opt-in and a compatibility warning.

## Reproduce

Install PyPSA from the linked revision with the versions in [results.json](results.json). The four-week run used Python 3.12.14, HiGHS 1.15.1 on one thread and Linopy 0.10.1. The small tests passed on Python 3.11.18 and 3.12.14 (42 per version, including five measurement tests). Their JSON results matched exactly.

From this directory, with the installed PyPSA available in the active environment, run

```sh
python -m pytest -q test_mirror.py test_branch_flow_examples.py test_measure.py
python examples.py > examples-local.json
curl -fL https://data.pypsa.org/networks/examples/v1.4.0/scigrid_de.nc -o day.nc
python scigrid.py day.nc full.nc --days 28
python measure.py full.nc > measured-local.json
```

[scigrid.py](scigrid.py) checks the input SHA-256 before reading it and refuses to overwrite an existing output. Use a fresh output path for each run. For a quick check, use `--days 1`. Solver choices and NetCDF libraries can affect dispatch and file sizes. Compare the decoded values and recorded filters before attributing a size change to the omission. The source network and solved files are not distributed here.

The experiment follows MaykThewessen's script in #2322 and uses [PyPSA's SciGRID example](https://data.pypsa.org/networks/examples/v1.4.0/scigrid_de.nc). OpenAI Codex prepared and tested this reproduction.
