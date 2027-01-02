# A ramp limit can make the next rolling window infeasible

[Two-hour reproducer](minimal.py) · [Case table](data/cases.csv) · [Offline explorer](report.html) · [Verified results](data/summary.json)

A small example for [PyPSA PR #2285](https://github.com/PyPSA/PyPSA/pull/2285), checked at [e46ee0d](https://github.com/PyPSA/PyPSA/commit/e46ee0d1db4a5c6d7e9f51f64fb30641b21b92aa). That revision adds `volume_limits="plan"` to rolling optimisation. It reserves the weighted energy that a full-horizon pre-solve schedules after the current window. Even when the energy calculation is exact, a different dispatch in the first window can leave another generator unable to reach its next output.

The example has **no storage, unit commitment, investment or forecast change**. It needs only a fixed-capacity generator with a ramp limit. This is separate from the storage example in the PR discussion. The study runs the unmodified PR revision. The experimental constraint is an optional model callback in this directory.

## Reproduce the failure

With the PR checkout and HiGHS on the Python path, run `python -B minimal.py`. Use a fresh network for each mode. The first hour is numbered 0. Each of the two one-hour snapshots has a demand of 1 MW at one bus.

| Generator | Capacity | Marginal cost at 0, 1 | Additional constraint |
| --- | ---: | --- | --- |
| Q, quota | 1 MW | 1, 1 | At most 1 MWh over both snapshots |
| S, slow | 1 MW | 2, 2 | Can drop by at most 0.25 MW per step and must produce 0 MW at snapshot 1 |
| F, flexible | 1 MW | 3, 10 | None |

With `horizon=1` and `overlap=0`, the full pre-solve saves Q for the expensive final hour. The first window can still choose S instead of F. That choice is cheap now and impossible to continue.

| Method | Snapshot 0 (Q, S, F) in MW | Snapshot 1 (Q, S, F) in MW | Total cost |
| --- | --- | --- | ---: |
| Full horizon | (0, 0.25, 0.75) | (1, 0, 0) | 3.75 |
| Rolling `bound` | (1, 0, 0) | (0, 0, 1) | 11 |
| Rolling `plan` | (0, 1, 0) | Infeasible | — |
| Rolling `plan` with the ramp check | (0, 0.25, 0.75) | (1, 0, 0) | 3.75 |

From 1 MW, S must produce at least **0.75 MW** in the next hour. Its upper bound there is zero. No amount of extra output from the other units can reconcile these constraints. The [reproducer](minimal.py) checks that the error occurs in window `[1:1]`.

A possible documentation clarification for this PR is that the pre-solve demonstrates feasibility from its **own** dispatch. Reoptimising an earlier window can invalidate that continuation, including in continuous dispatch with ramp constraints.

## How often does it happen in the constructed cases?

The cases are deliberately selected to exercise a failure boundary. These counts do not estimate its prevalence in operational networks. Each environment ran the same 70 inputs.

| Inputs | Cases | Full horizon feasible | Plan infeasible | Experimental cost matches full cost |
| --- | ---: | ---: | ---: | ---: |
| Two snapshots, both ramp directions | 32 | 32 | 24 | 32 |
| Weighted inputs and varying window sizes | 38 | 38 | 38 | 38 |
| Total per environment | 70 | 70 | 62 | 70 |

The ordinary `bound` mode was also checked in all 32 two-snapshot cases. All 32 solved. The weighted group compares only full, plan and the experimental variant. Failed runs retain the committed prefix and identify the failing window. They have no total cost.

Download [report.html](report.html) and open it locally to explore each case. The charts and tables include exact recorded outputs for the first environment. Both runs are checked against the same analytical predictions. The report works without a server or a network connection.

### The boundary in two snapshots

Let `a` be the upper bound of S at snapshot 1 and `d` its maximum drop in MW per step. Consider `0 ≤ a`, `0 ≤ d` and `2a + d ≤ 1`. All capacities are 1 MW. In the downward case, the full solution in (Q, S, F) order is

```text
t = 0    (a,     a + d, 1 − 2a − d)
t = 1    (1 − a, a,     0)
cost     4 − 2a − d
```

The slow unit can generate at most `2a + d ≤ 1` MWh over both hours. Using less than the full quota would leave flexible energy that could be replaced by cheaper Q. With the quota fully used, substituting the two balance equations gives cost `11 − 7Q₁ − S₀ − 8S₁`. For fixed slow dispatch, increasing `Q₁` up to `1 − S₁` is feasible and reduces cost. The cost becomes `4 − S₀ − S₁`. Setting `S₁ = a` and `S₀ = a + d` minimises it, since the assumption `2a + d ≤ 1` leaves sufficient room for `Q₀ = a`.

The first rolling window reserves `1 − a` for Q in the next hour. It chooses `(a, 1 − a, 0)`. The next window needs `S₁ ≥ 1 − a − d` and `S₁ ≤ a`. The gap is **`1 − 2a − d` MW**. A positive gap is infeasible. Equality is the sharp boundary for these inputs.

For the upward case, replace each output `p` by `1 − p` and each marginal cost `c` by `11 − c`. The load becomes 2 MW. The quota becomes a minimum of 1 MWh. S now has an upward ramp and a second-hour minimum of `1 − a`. With fixed demand, the transformed objective differs from the original by a constant, so the optimal schedules correspond.

The [parameter grid](family.py) uses four values of `a` (0, 1/8, 1/4 and 3/8) and `d = (1 − 2a)k/4` for `k = 1, 2, 3, 4` in each direction. [vertices.py](vertices.py) independently eliminates F by balance, enumerates active constraint sets and solves their equations with rational arithmetic. It checks the full solution, the bound case, both rolling windows and the conditional ramp check. It rejects a non-unique optimal vertex in this family.

### Multiple windows and unequal weights

[longer.py](longer.py) constructs 19 sets of window parameters in each direction. For horizons 1 to 4, all overlaps shorter than the horizon are used with one extra snapshot beyond the horizon. For horizons 3, 5 and 6, the series length is twice the horizon plus one, with zero, half (rounded down) or all but one snapshot of overlap. There are 24 cases with nonzero overlap.

Let `T` be the last snapshot index, starting from zero. For the down case, demand before `T` is `0.75 + t/64` MW, then 1 MW at `T`. The same weights repeat for energy and objective (0.5, 1, 2, 1.5). Ramps are per snapshot transition. The quota is the last weight times 1 MW. The ramp limit `d` is a binary fraction small enough that `T d` is less than every load.

The full schedule reserves all of Q for the last hour and uses `Sₜ = (T − t)d` until S reaches zero. F fills the remaining demand. Without the boundary constraint, windows ending before `T` use S for the entire load. When the first window containing `T` starts at `s`, the committed `Sₛ₋₁` is greater than `(T − s + 1)d`. S can no longer get to zero in time. The upward cases use the same complement transformation, with the appropriate weighted minimum.

## An experimental boundary condition

[bridge.py](bridge.py) retains a reference to the copy already solved by the PR through `extra_functionality`. The callback runs exactly once on the planning copy and once on each subsequent window model. It makes no additional planning solve. The example uses the original network’s complete ordered snapshot index.

Let `t` be the last snapshot **modelled** in the current window, `P` the fixed nominal power and `p*` the pre-solved schedule. If there is a next snapshot outside the window, add the applicable inequalities for the slow generator.

```text
p[t] ≤ p*[t+1] + ramp_limit_down × P
p[t] ≥ p*[t+1] − ramp_limit_up   × P
```

The check goes at the end of the whole window, including overlap. There is no extra condition when the window reaches the final snapshot. In the two-hour example it imposes `S₀ ≤ 0.25`. The [recorded edges](data/overlap-1.jsonl) include the snapshot pair, the planned next value and the resulting limit.

### Why this works for the restricted model

Assume fixed capacities and data, an additive objective, ordinary constraints local to each snapshot, one-step ramps, and cumulative energy limits with the same weights used by the rolling calculation. Every coupling across the window boundary must be covered. The experiments have a single ramp-limited unit. There is no changing forecast or other state to carry between windows.

1. Start with a feasible, optimal full schedule. Before a solve, retain the already committed prefix, the previous solution on the overlap and the original plan everywhere after the preceding window.
2. This schedule provides a feasible choice in the new window. Its prefix agrees with the carried dispatch. The original plan follows the end of the new window. Subtracting the weighted energy of that prefix and planned tail from the original limits gives exactly the required window bounds.
3. Replace the window with any optimal solution of this restricted problem. The incoming ramp is enforced by the rolling model. The added inequality enforces the outgoing ramp to the planned tail. All local constraints and weighted energy limits still hold after joining the three parts.
4. The total cost cannot increase, since only the window changed and its old dispatch was feasible. It cannot decrease below the full-horizon optimum. The joined schedule is therefore another global optimum under these assumptions. Repeat for the next window, even when the last window is truncated.

This argument relies on exact solves with the same costs and complete boundary information. It gives no general guarantee for storage, commitment, capacity expansion, cycle limits, changing inputs, additional custom constraints or solver tolerances. A full pre-solve already computes an optimal schedule for the fixed problem. The analysis addresses feasibility. It makes no claim of computational savings.

### A separate check with ties

[stitch.py](stitch.py) enumerates a small finite dispatch grid for three four-snapshot inputs with integer MW, including unequal weights, ties, time-dependent ramps and paired quota bounds. For each globally optimal starting plan, it tries every horizon from one to four and every permitted overlap. At every reachable prefix it retains **all** tied window optima and checks each joined schedule against the catalogue of full optima.

Across these three auxiliary inputs, all 711 window choices yielded a full optimum. In the case with five equally good starting plans, 522 of 657 choices produced a schedule different from the starting plan. The disconnected control in the tests demonstrates that the check detects an unreachable tail. These enumerations are independent of the 70 PyPSA inputs above.

## Reproduction

### Offline, with Python 3.11 or later

Run these commands from the study directory. Leave assertions enabled.

```sh
python -B vertices.py
python -B stitch.py
python -B ramp_audit.py
python -B -m unittest -q test_analysis
python -B ramp_report.py
```

The audit verifies the source module hash and software identifiers recorded at collection time, both sets of solver results, expected costs and dispatches, failed windows, overlap positions, constraints, table values and checksums. The two environments produced equal numerical records. The CSV is generated from the first run. Costs are recomputed over the final dispatch using objective weights. The objective of the last rolling solve covers only its own window.

### Rerun PyPSA and HiGHS

Use the exact PR revision, including its implementation of `volume_limits`. The solver scripts check the SHA-256 digest of `pypsa/optimization/abstract.py` and will stop on a different implementation. To obtain the revision in a separate checkout, use the following Bash commands. If the pull request has advanced, confirm the exact commit remains available.

```sh
study=$PWD
work=$(mktemp -d)
git clone --no-checkout https://github.com/PyPSA/PyPSA.git "$work/PyPSA"
git -C "$work/PyPSA" fetch origin refs/pull/2285/head
git -C "$work/PyPSA" checkout --detach e46ee0d1db4a5c6d7e9f51f64fb30641b21b92aa
mkdir "$work/records"
```

The archived runs used Linux, CPython 3.12.14, SciPy 1.18.1, Linopy 0.10.1 and one HiGHS thread for the two parameter grids.

| Environment | HiGHS via highspy | pandas | NumPy |
| --- | --- | --- | --- |
| 1 | 1.15.1 | 3.0.5 | 2.4.6 |
| 2 | 1.16.1 | 3.0.6 | 2.5.5 |

Install the [common packages](requirements.txt) in each environment. Set the `highspy`, `pandas` and `numpy` versions using the table. These examples write only to new paths.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for tag in 1 2
do
  python3.12 -m venv "$work/env$tag"
  py="$work/env$tag/bin/python"
  if [ "$tag" = 1 ]
  then
    packages=(highspy==1.15.1 pandas==3.0.5 numpy==2.4.6)
  else
    packages=(highspy==1.16.1 pandas==3.0.6 numpy==2.5.5)
  fi
  "$py" -m pip install -r "$study/requirements.txt" "${packages[@]}"
  "$py" -m pip install --no-deps -e "$work/PyPSA"
  "$py" -B minimal.py
  "$py" -B solve.py "$work/records/family-$tag.jsonl"
  "$py" -B overlap.py "$work/records/overlap-$tag.jsonl"
done
python -B ramp_assemble.py "$work/records" "$work/results"
python -B ramp_report.py --folder "$work/results" --out "$work/report.html"
```

Use `--pilot` with either solver script and a different output filename for a quick check of two inputs. A pilot run does not replace the full files expected by `ramp_assemble.py`.

The scripts use the [MIT licence](LICENSE). Thanks to the author of PR #2285 for the planning implementation and to the contributors discussing its limitations. OpenAI Codex generated the reproducer, tests and report and ran the checks.
