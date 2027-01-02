# Writing linear power flow results in PyPSA

[Issue #2330](https://github.com/PyPSA/PyPSA/issues/2330) · [PR #2335](https://github.com/PyPSA/PyPSA/pull/2335) · [Offline report](report.html) · [Measurements](data/) · [Machine-readable summary](data/summary.json)

[DionEngels](https://github.com/PyPSA/PyPSA/issues/2330) identified an expensive bus injection assignment and proposed passing its values as an array. These independent measurements reproduce that effect on synthetic networks. They also test a separate change for complete multi-period output tables. The array proposal belongs to the issue author. Only the second change is in [the implementation under review](https://github.com/Hezhaoqi/PyPSA/commit/f3aedcb9df47e8d62098c6ba57e2fa7914306165).

**The choice of row selector matters.** With a plain hourly index and 10,000 buses, the proposed array reduced median solve time from 4.37 to 1.12 seconds over 744 snapshots on the development revision. With multiple investment periods, passing an array still triggered single-column writes across the full output. Keeping the injection DataFrame labelled and selecting all rows by a slice reduced median time from 4.64 to 0.78 seconds on a 2,000-bus network with 24 snapshots.

Download `report.html` and open it locally to change cases, inspect individual timing pairs and export them to CSV. All figures work offline. The public examples used for the correctness checks are separate downloads.

## Results

Each time column is the median for that implementation. The ratio is the median of **within-pair** baseline time divided by candidate time. These two calculations can give different ratios. A ratio below 1 means that the candidate took longer. The last column counts pairs in which the candidate was faster.

### Array for the injection assignment

One slack generator, one load per bus, plain hourly snapshots, pandas 3.0.6. The solver uses `skip_pre=True` unless specified.

| Source | Buses | Snapshots | Original (s) | Array (s) | Paired ratio | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.4.0 | 2,000 | 744 | 0.679 | 0.237 | 2.87× | 6/6 |
| 1.4.0 | 10,000 | 744 | 4.279 | 1.100 | 3.87× | 6/6 |
| 715ffe8 | 2,000 | 744 | 0.763 | 0.237 | 3.11× | 6/6 |
| 715ffe8 | 10,000 | 744 | 4.365 | 1.117 | 3.91× | 6/6 |
| 715ffe8 | 50,000 | 24 | 40.494 | 0.835 | 49.64× | 6/6 |

The 50,000-bus case uses a much shorter series. These tests use no private model data and do not reproduce the 228,299-bus case from the issue. At 2,000 buses and 24 hourly snapshots, moving the single slack to the middle still helped (5.37×). With a generator at every bus, the ratio was 1.09×. With no generator it was 0.91×. The effect depends on input layout.

### Full-period slice with labelled injections

On [715ffe8](https://github.com/PyPSA/PyPSA/commit/715ffe853adb176d95b4e0f955997d8e32e9c6df), the standalone change uses `slice(None)` if the requested snapshots are a `MultiIndex` equal to the destination frame index in the same order. It leaves the columns and the right-hand side alone. Pandas still aligns the labelled injection DataFrame. Subsets, reordered rows and ordinary indexes use the original selection.

Each row below uses two investment periods and the stated **total** snapshot count. All have one slack generator and use pandas 3.0.6.

| Buses | Snapshots | Selection | Original (s) | Slice (s) | Paired ratio | Faster |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 250 | 24 | All | 0.633 | 0.150 | 4.18× | 8/8 |
| 1,000 | 24 | All | 2.222 | 0.408 | 5.31× | 8/8 |
| 2,000 | 24 | All | 4.645 | 0.782 | 6.04× | 8/8 |
| 1,000 | 168 | All | 2.785 | 0.555 | 4.88× | 8/8 |
| 1,000 | 24 | All, including preparation | 2.542 | 0.602 | 4.13× | 8/8 |
| 1,000 | 24 | Reversed | 2.846 | 2.852 | 1.00× | 4/8 |

The array by itself gave a 1.06× median ratio in the 2,000-bus, 24-snapshot multi-period case (4/6 pairs faster). In a separate experiment, adding the slice **on top of the array** gave 40.04× with pandas 3.0.6 and 44.70× with pandas 3.0.5 in the same shape. These ratios use the array variant as their baseline. They do not measure the standalone PR. The two library environments also use different NumPy versions.

### What happens inside pandas

The [diagnostic script](diagnose.py) counts calls to pandas’ private `_setitem_single_column` across seven output frames. A 250-bus ring with chords gives these counts on pandas 3.0.6. Instrumented runs are excluded from timings.

| Row selection | Original | Array | Slice | Both |
| --- | ---: | ---: | ---: | ---: |
| Hourly, all | 250 | 0 | 250 | 0 |
| Two periods, all | 1,513 | 1,513 | 252 | 2 |
| Two periods, subset | 1,513 | 1,513 | 1,513 | 1,513 |
| Two periods, reversed | 1,513 | 1,513 | 1,513 | 1,513 |

The original injection DataFrame can have more than one block. A positional array avoids the frame alignment step at that assignment. The multi-period effect also involves the **row indexer** in other assignments. These observations describe the tested versions of pandas. A different implementation could choose different paths.

### Controls for unchanged selections

Two early comparisons at 1,000 buses and 24 ordinary hours gave 0.95× (3/8 faster) and 0.87× (1/6 faster) for the standalone change. Those samples remain in the archive. To examine variability, two independent processes running the original code and one running the standalone change repeated six cases 36 times each. All six process orders occur six times per case.

| Case, 24 snapshots | Original mean / slice | Original A / original B |
| --- | ---: | ---: |
| 1,000 buses, hourly, one generator | 1.041 (0.956–1.118) | 0.973 (0.899–1.117) |
| 250 buses, hourly, one generator | 0.971 (0.896–1.062) | 1.022 (0.961–1.058) |
| 1,000 buses, hourly, all generators | 1.035 (0.984–1.097) | 0.993 (0.940–1.055) |
| 1,000 buses, hourly, no generators | 1.026 (0.990–1.120) | 1.025 (0.967–1.121) |
| 250 buses, two periods, reversed | 0.986 (0.894–1.066) | 1.026 (0.933–1.079) |
| 250 buses, two periods, subset | 0.996 (0.923–1.053) | 0.997 (0.933–1.056) |

Across these six cases, the median ratio for the candidate ranged from 0.971 to 1.041. The middle 50% in every case spans 1. The earlier slowdown on hourly indexes did not persist consistently in this repeat.

For each triplet the first ratio divides the mean of the two original times by the candidate time. The second divides one original time by the other. The middle 50% intervals use inclusive quartiles. They describe the observed samples and do not establish equivalence or a guaranteed speedup.

## Correctness checks

Each of the three development variants was compared to its matching baseline on two library combinations, with both current and future index and string settings. This yields 12 paired comparisons of the **same 217 cases**. Each contained 1,706 nonempty result frames and 626,964 numeric cells. The comparison checks the exact bit patterns, order, axis metadata, column dtypes and shape of each frame. All 12 comparisons matched.

- 80 constructed cases include AC and DC radial networks, buses with no injections, multiple islands, inactive branches, multiple ports, differently ordered buses, four types of snapshot index, subnetwork calls, repeated solves and unsorted subsets. Reuse cases explicitly check untouched rows and overwrite stale values.
- Nine cases use PyPSA’s SciGRID DE and meshed AC/DC examples. The original AC/DC example has four unscheduled links. The 184 missing cells per comparison are expected in `Link.p0` and `Link.p1` over three selections. Three further AC/DC cases within the nine supply explicit schedules. All other cells must be finite.
- 128 seeded trees check flow values against an independent calculation. Other small cases use analytical expectations. The largest absolute island imbalance in the paired matrix was below 1.1 × 10⁻¹⁰ MW.

The assignment diagnostic checks 291 labelled writes and 12 scalar-zero writes per comparison. Switching to a positional array assumes the axes already match. These cases support that assumption for the tested networks. Other component conventions and custom inputs may require further tests.

[Targeted pytest results](targeted-tests.json) list 13 runs with 517 passing test invocations across 55 distinct test identifiers, including the eight new regression cases on the PR revision. These are overlapping sets. The file records the option flags and warning counts. It is separate from the 217-case comparison and from upstream CI.

## Measurement design

- The [generator](networks.py) creates a seeded ring, adds a chord from every 50th bus to the bus 25 positions ahead, and assigns one synthetic load series to each bus. A two-period index pairs 2030 and 2040 with the same sequence of hourly timestamps. In the partial case the selected rows are `[1::2]`.
- Each variant has its own Python process. A fresh network is constructed for each invocation. After an initial one-snapshot solve, the timer covers only `lpf(selection, skip_pre=True)`. The `full` case skips that warm-up and includes preprocessing. The `sub` case calls the subnetwork directly. The `fragmented` case splits a column into a separate pandas block.
- Workers run sequentially on one logical CPU of a shared Linux x86-64 host (AMD EPYC 9V74). Thread counts for numerical libraries are limited to one. Wall-clock times include scheduling noise. Each case alternates which version runs first. Network construction, explicit garbage collection and output checks are outside the timer.
- Across ten series, 446 timing pairs cover 69 configurations. Additional instrumented records have pass number −1. The parent compares output digests and balance before saving one shared result per pair. The controls add 216 triplets. The raw records contain durations in nanoseconds, checksums and metadata. They omit the full numeric arrays. The offline audit rechecks recorded invariants and recalculates the summaries. Rerunning the solver is necessary to generate new fingerprints.

## Reproduce the checks

### Audit the archive without installing dependencies

Run the following in this directory with Python 3.11 or later. Use normal assertion mode. The scripts reject `python -O`.

```sh
python -B audit.py
python -B -m unittest -q test_audit
python -B report.py
python -B review.py --benchmark data/alone-306-periods-8.jsonl
python -B review.py --compare data/master-306-current-128-base.jsonl data/master-306-current-128-alone.jsonl --candidate-rhs frame
```

The audit verifies the set of 31 JSON Lines files, hashes, software identifiers, case order, coverage, expected missing cells, balance limits, timing order and reconstructed summary. The correctness records keep each variant separately. For timed trials the parent process compares both outputs at collection time and saves a shared fingerprint. The archive cannot independently recover the two underlying arrays from that fingerprint.

### Prepare a rerun

The replay targets **Linux x86-64 and CPython 3.12.14**. The exact-version checks are deliberate. Use a clean environment for each of these pairs.

| Stack | pandas | NumPy | SciPy |
| --- | --- | --- | --- |
| 305 | 3.0.5 | 2.4.6 | 1.18.1 |
| 306 | 3.0.6 | 2.5.5 | 1.18.1 |

Use a separate working directory, a checkout at `715ffe853adb176d95b4e0f955997d8e32e9c6df` and an unpacked [PyPSA 1.4.0 wheel](https://pypi.org/project/pypsa/1.4.0/). The following is a Bash example. Run it from the study directory. It installs the pinned checkout with the development version string used for the archive. The release variants use the wheel’s own metadata.

```sh
study=$PWD
work=$(mktemp -d)
git clone --no-checkout https://github.com/PyPSA/PyPSA.git "$work/dev"
git -C "$work/dev" checkout --detach 715ffe853adb176d95b4e0f955997d8e32e9c6df

python3.12 -m venv "$work/306"
py="$work/306/bin/python"
"$py" -m pip install -r "$study/requirements.txt" pandas==3.0.6 numpy==2.5.5
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYPSA=1.4.1.dev0 \
  "$py" -m pip install --no-deps -e "$work/dev"
"$py" -m pip install --no-deps --only-binary=:all: --target "$work/release" pypsa==1.4.0
"$py" -B prepare.py --master "$work/dev" --release "$work/release" "$work/variants"
"$py" -B replay.py "$work/variants" "$work/results" --stack 306 --mode quick
```

`prepare.py` creates six isolated package copies and checks the SHA-256 hash of `pypsa/network/power_flow.py` at each step. It checks the file again after applying the combined patch directly. None of the patches change the supplied checkout. The release patch is applied only to the power flow module.

| Directory | Change | Source |
| --- | --- | --- |
| `base` | Unmodified development revision | [715ffe8](https://github.com/PyPSA/PyPSA/commit/715ffe853adb176d95b4e0f955997d8e32e9c6df) |
| `alt` | Array for injections | [assignment.patch](assignment.patch) |
| `alone` | Slice with labelled injections, same module as [f3aedcb](https://github.com/Hezhaoqi/PyPSA/commit/f3aedcb9df47e8d62098c6ba57e2fa7914306165) | [periods-only.patch](periods-only.patch) |
| `rows` | Slice on top of array | [periods.patch](periods.patch) after `assignment.patch`, or [combined patch](periods-with-assignment.patch) |
| `release` | Unmodified release | 1.4.0 wheel |
| `release-alt` | Array for injections | [assignment.patch](assignment.patch) |

### Run the complete study

The quick check uses small synthetic networks. Full runs take considerably longer and include a 50,000-bus workload. The matrix loads `scigrid_de.nc` and `ac_dc_meshed.nc` from the PyPSA v1.4.1 example cache. When missing, PyPSA may download them from its public example server. [example_files.py](example_files.py) verifies both hashes before the matrix starts. Check for upstream revisions if the inputs differ.

```sh
python3.12 -m venv "$work/305"
py305="$work/305/bin/python"
"$py305" -m pip install -r "$study/requirements.txt" pandas==3.0.5 numpy==2.4.6
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYPSA=1.4.1.dev0 \
  "$py305" -m pip install --no-deps -e "$work/dev"

# Set this to an available logical CPU on the host.
cpu=0
taskset -c "$cpu" "$py" -B replay.py "$work/variants" "$work/results" --stack 306 --mode all
taskset -c "$cpu" "$py305" -B replay.py "$work/variants" "$work/results" --stack 305 --mode all
"$py" -B assemble.py "$work/results" "$work/archive"
"$py" -B report.py --folder "$work/archive" --out "$work/report.html"
```

Use `--mode matrix` or `--mode timings` to run just one part. Measurements are written to new files. Pick a fresh directory when repeating an experiment. `assemble.py` copies only the expected full-study files, omitting any quick runs. Wall-clock durations will vary. The audit compares correctness within a stack and recalculates each run’s timing summaries.

### Focused PyPSA regressions

[upstream-tests.txt](upstream-tests.txt) lists the original 47 tests. The [PR revision](https://github.com/Hezhaoqi/PyPSA/commit/f3aedcb9df47e8d62098c6ba57e2fa7914306165) includes `test/test_lpf_investment_periods.py` with the eight new tests. To run the 55-test group from a checkout of that revision, use Bash and a PyPSA test environment with PYPOWER installed. Set `study` to this study directory.

```sh
mapfile -t related < "$study/upstream-tests.txt"
python -B -m pytest -q test/test_lpf_investment_periods.py "${related[@]}"
```

The local [bus order](test_lpf_order.py) and [investment period](test_lpf_period.py) tests are small additional reproductions for experimenting with the isolated variants.

The scripts and patches use the [MIT licence](LICENSE). Thanks to the PyPSA contributors and to DionEngels for the original analysis and array proposal. OpenAI Codex generated the experimental code, ran the checks and prepared the report.
