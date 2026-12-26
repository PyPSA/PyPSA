# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Data prep: a `pypsa.Network` read as the sources the spec declares.

Every dimension, mapping and parameter of the spec is one key of
`SpecSources`, a mapping as `<subject>.<mapping>`. linopy reads each key
once, when the build needs it. A parameter named `<list_name>_<attr>` after
a PyPSA attribute is read off `c.da`, a mapping `<unit dim>.<column>` off a
static column, and a dimension takes the labels its mappings map into it. A parameter
`<group>_<attr>` is read off the user group of that name in the same way. Every other key is
derived by the one function registered for it with `source`, as its
description in the spec states. The modules beside this one with a
leading `_` register these functions, one module per topic, as
`_commitment` those of unit commitment and ramping, whichever spec file
declares the key.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Concatenate

import numpy as np
import pandas as pd
import xarray as xr

from pypsa._options import options
from pypsa.components.common import invariant
from pypsa.components.groups import BUILT_IN_GROUPS
from pypsa.optimization.spec.naming import owner, parameter_attribute
from pypsa.optimization.spec.render import (
    PLACEHOLDERS,
    WORD,
    renamer,
    select_formulated,
    snake,
    symbols,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable, Sequence

    from mathspec.spec import Spec

    from pypsa import Network
    from pypsa.components import Components
    from pypsa.components.table import Table

#: The scenario label of a network that has none.
BASE_SCENARIO = "base"
#: The period label of a run without investment periods.
NO_PERIOD = 0

_SOURCES: dict[str, Callable[..., Any]] = {}


def source[F: Callable[..., Any]](*keys: str) -> Callable[[F], F]:
    """Register `f` as the one derivation of each key, called as `f(s, name)`.

    A key with the placeholders of a trait, as `COMPONENT_activity_mask`, stands for that
    source of every component with a formulation; `f` takes the component as
    `c` then.

    Raises
    ------
    ValueError
        A key has a derivation already.

    """

    def register(f: F) -> F:
        for key in keys:
            if key in _SOURCES:
                msg = f"{key} is derived by {_SOURCES[key].__qualname__} already."
                raise ValueError(msg)
            _SOURCES[key] = f
        return f

    return register


def once[**P, R](
    f: Callable[Concatenate[SpecSources, P], R],
) -> Callable[Concatenate[SpecSources, P], R]:
    """Compute `f(s, ...)` once per build and per argument, its components by name."""

    @functools.wraps(f)
    def cached(s: SpecSources, /, *args: P.args, **kwargs: P.kwargs) -> R:
        names = [str(getattr(a, "name", a)) for a in [*args, *kwargs.values()]]
        return s.memo(" ".join([f.__qualname__, *names]), lambda: f(s, *args, **kwargs))

    return cached


def _providers(
    components: Collection[Components],
    declared: Collection[str],
    sources: Mapping[str, Callable[..., Any]] = _SOURCES,
) -> dict[str, Callable[..., Any]]:
    """Return the derivation in `sources` of each name in `declared`, a placeholder key stated per component that has its placeholders."""
    general = {
        k: f for k, f in sources.items() if PLACEHOLDERS.isdisjoint(WORD.findall(k))
    }
    stated = {k: f for k, f in sources.items() if k not in general}
    providers = {k: f for k, f in general.items() if k in declared}
    for c in components:
        rename = renamer(c)
        known = symbols(c).keys()
        for key, f in stated.items():
            if not PLACEHOLDERS.intersection(WORD.findall(key)) <= known:
                continue
            name = rename(key)
            if name not in declared:
                continue
            if name in providers:
                msg = f"{name} has two derivations."
                raise ValueError(msg)
            providers[name] = functools.partial(f, c=c)
    return providers


class SpecSources(Mapping[str, Any]):
    """The sources the spec reads, derived from a network on access.

    Parameters
    ----------
    n : pypsa.Network
        The network to build.
    spec : mathspec.spec.Spec
        The spec the sources are for; its declarations are the keys.
    network_index, model_index : pandas.Index
        The build's snapshots in the network's labelling and in the model's.
    multi_invest : bool
        Whether the run optimises over investment periods.
    transmission_losses : dict | None
        The normalised and checked loss configuration, or None for a lossless run.
    linearized_unit_commitment : bool
        Whether the build relaxes the commitment of every committable unit.
    committable_big_m : float | None
        PyPSA's `committable_big_m` keyword.
    cycle_basis_method : str
        The cycle basis method of the KVL rows.
    branch_outages : pandas.Index | None
        The outages of a security-constrained run.
    providers : Mapping | None
        Further derivations of this build, called as `f(sources, name)`.

    """

    def __init__(
        self,
        n: Network,
        spec: Spec,
        network_index: pd.Index,
        model_index: pd.Index,
        *,
        multi_invest: bool = False,
        transmission_losses: dict[str, Any] | None = None,
        linearized_unit_commitment: bool = False,
        committable_big_m: float | None = None,
        cycle_basis_method: str = "bfs-refined",
        branch_outages: pd.Index | None = None,
        providers: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        """Initialise the sources of one build."""
        self.n = n
        self.spec = spec
        self.network_index = network_index
        self.model_index = model_index
        self.multi_invest = multi_invest
        self.transmission_losses = transmission_losses
        self.linearized_unit_commitment = linearized_unit_commitment
        self.committable_big_m = committable_big_m
        self.cycle_basis_method = cycle_basis_method
        self.branch_outages = branch_outages
        self.units = {c.list_name: c for c in select_formulated(n)}
        groups = {g.name: g for g in n.groups._user_groups()}
        self.tables: dict[str, Table] = {**self.units, **groups}
        self.by_dim = {snake(t.name): t for t in self.tables.values()}
        self.mappings = {
            f"{subject}.{column}": (subject, column, mapping)
            for subject, mappings in spec.mappings.items()
            for column, mapping in mappings.items()
        }
        dims = [k for k, d in spec.dimensions.items() if d.alias is None]
        self._keys = dict.fromkeys([*dims, *self.mappings, *spec.parameters])
        self._providers = _providers(self.units.values(), self._keys)
        providers = dict(providers or {})
        if clash := self._providers.keys() & providers.keys():
            msg = f"{sorted(clash)} have two derivations."
            raise ValueError(msg)
        self._providers |= providers
        self._derived: dict[str, Any] = {}
        self._memo: dict[str, Any] = {}

    def __iter__(self) -> Iterator[str]:
        """Iterate the declared names."""
        return iter(self._keys)

    def __len__(self) -> int:
        """Count the declared names."""
        return len(self._keys)

    def __contains__(self, name: object) -> bool:
        """Whether the spec declares `name`."""
        return name in self._keys

    def __getitem__(self, name: str) -> Any:
        """Derive the source declared as `name`, once per build."""
        if name not in self._derived:
            self._derived[name] = self._derive(name)
        return self._derived[name]

    def memo(self, key: str, derive: Callable[[], Any]) -> Any:
        """Return `derive()`, computed once per build under `key`, apart from the declared names."""
        if key not in self._memo:
            self._memo[key] = derive()
        return self._memo[key]

    def _derive(self, name: str) -> Any:
        derive = self._derivation(name)
        if self._is_table(name):
            return derive()
        if name in self.spec.parameters and self._unpopulated(name):
            return self.filled(name, "" if self.dtype(name) is object else 0)
        value = derive()
        if not isinstance(value, xr.DataArray):
            return value
        absent = name in self.spec.parameters and self.absent(name)
        if absent and value.dtype.kind == "f":
            value = value.where(np.isfinite(value))
        return self.frame(name, value)

    def _is_table(self, name: str) -> bool:
        """Whether `name` is a parameter over a dimension with members, whose table names each member."""
        dims = self.declared(name) if name in self.spec.parameters else ()
        return any(self.spec.dimensions[dim].over for dim in dims)

    def absent(self, name: str) -> bool:
        """Whether parameter `name` is `missing: absent`: a cell without a finite value is no row."""
        return self.spec.parameters[name].missing == "absent"

    def _derivation(self, name: str) -> Callable[[], Any]:
        """Return the derivation of `name`: its provider, else the PyPSA data it names.

        A parameter `<list_name>_<attr>` reads the attribute, or takes its
        `missing:` value where the component lacks it, a mapping
        `<unit dim>.<column>` reads the static column, and a dimension takes
        the labels the mappings map into it.

        Raises
        ------
        NotImplementedError
            `name` has none of these.

        """
        if name in self._providers:
            return functools.partial(self._providers[name], self, name)
        c = self._component(name)
        if name in self.spec.parameters and c is not None:
            missing = self.spec.parameters[name].missing
            attr = parameter_attribute(c.list_name, name)
            if not has_attribute(c, attr) and missing != "refused":
                value = np.nan if missing == "absent" else missing
                return functools.partial(self.filled, name, value)
            self.attr(c, name)
            return functools.partial(self.attribute, c, name)
        if name in self.mappings and self.mappings[name][0] in self.by_dim:
            return functools.partial(self._mapping, name)
        if name in self.spec.dimensions and self._mapped_into(name):
            return functools.partial(self._mapped, name)
        msg = f"PyPSA has no data for {name!r}."
        built_in = owner(name, BUILT_IN_GROUPS.values())
        if name in self.spec.dimensions:
            msg += f" No mapping maps components into it. Declare one, such as `mappings: {{link: {{{name}: {{dim: {name}}}}}}}`."
        elif name in self.mappings:
            subject = self.mappings[name][0]
            msg += f" It reads a column of the table of {subject!r}, which is no component with a formulation and no user group."
        elif built_in and name in self.spec.parameters:
            msg += f" PyPSA reads no parameter off the built-in group {built_in!r}. Put the column on a group of your own and name the parameter `<group>_<column>`."
        else:
            msg += " Name a parameter `<list_name>_<attribute>` after an attribute of the component."
        raise NotImplementedError(msg)

    def _mapping(self, name: str) -> pd.DataFrame:
        """Map each unit to the label in the static column a mapping `<unit dim>.<column>` names; a blank cell maps it to none.

        Raises
        ------
        NotImplementedError
            The table of the subject has no such column and the mapping is not
            `missing: absent`.
        ValueError
            The column differs across scenarios.

        """
        subject, column, mapping = self.mappings[name]
        c = self.by_dim[subject]
        if column in c.static:
            labels = invariant(c.static[column]).loc[self.static(c).index]
        elif mapping.missing == "absent":
            labels = pd.Series(dtype=object)
        else:
            msg = f"PyPSA has no data for the mapping {name!r}: {c.name} has no column {column!r}. Add the column to the {c.name} components, or declare the mapping `missing: absent`."
            raise NotImplementedError(msg)
        labels = labels[~blank(labels)]
        return pd.DataFrame(
            {
                subject: labels.index.to_numpy(dtype=object),
                column: labels.to_numpy(dtype=object),
            }
        )

    def _mapped_into(self, dim: str) -> list[tuple[str, str]]:
        """Return the mappings, with their column, that map into dimension `dim`."""
        return [(k, col) for k, (_, col, m) in self.mappings.items() if m.dim == dim]

    def _mapped(self, dim: str) -> pd.Index:
        """Return the labels the mappings map into dimension `dim`, in their order of first appearance."""
        labels = pd.concat([self[k][col] for k, col in self._mapped_into(dim)])
        return pd.Index(labels.unique(), dtype=object)

    def _component(self, name: str) -> Table | None:
        """Return the component or user group a source name opens with, the longest name where several fit, None for another name."""
        found = owner(name, self.tables)
        return None if found is None else self.tables[found]

    # -- labels -----------------------------------------------------------

    @functools.cached_property
    def scenarios(self) -> pd.Index:
        """The scenario labels, one placeholder for a network without scenarios."""
        if self.n.has_scenarios:
            return pd.Index(self.n.scenarios, name="scenario")
        return pd.Index([BASE_SCENARIO], name="scenario")

    @functools.cached_property
    def snapshots(self) -> pd.Index:
        """The model's snapshot labels, as objects so any PyPSA label passes."""
        return pd.Index(
            self.model_index.to_numpy(dtype=object), dtype=object, name=None
        )

    @functools.cached_property
    def positions(self) -> np.ndarray:
        """The positions of the build's snapshots in `n.snapshots`."""
        return self.n.snapshots.get_indexer(self.network_index)

    @functools.cached_property
    def _every_snapshot(self) -> bool:
        """Whether the build spans every snapshot of `n`, in its order."""
        positions = self.positions
        return len(positions) == len(self.n.snapshots) and bool(
            (positions == np.arange(len(positions))).all()
        )

    @functools.cached_property
    def step(self) -> xr.DataArray:
        """The count of build snapshots before each build snapshot, over `snapshot`."""
        return self.array(np.arange(len(self.snapshots)), "snapshot")

    @functools.cached_property
    def periods(self) -> pd.Index:
        """The investment periods the build spans."""
        if self.multi_invest:
            return pd.Index(self.network_index.unique("period"), dtype=int)
        return pd.Index([NO_PERIOD], dtype=int)

    @functools.cached_property
    def period_of(self) -> np.ndarray:
        """The period label of each build snapshot."""
        if self.multi_invest:
            return np.asarray(self.network_index.get_level_values("period"), dtype=int)
        return np.full(len(self.network_index), NO_PERIOD, dtype=int)

    def names(self, c: Table) -> pd.Index:
        """Return the labels of a component's units."""
        return self.coords(snake(c.name))

    # -- arrays -----------------------------------------------------------

    def declared(self, name: str) -> tuple[str, ...]:
        """Return the declared dims of a parameter."""
        return tuple(self.spec.parameters[name].dims)

    @once
    def coords(self, dim: str) -> pd.Index:
        """Return the labels of a dimension, one index per build, named after it.

        Every array of the build shares it, so its labels are hashed once.
        """
        return self[dim].rename(dim)

    def frame(self, name: str, da: xr.DataArray) -> xr.DataArray:
        """`da` broadcast over and laid out in the declared dims of `name`, of the first scenario where `name` has no `scenario` dim."""
        if "scenario" in da.dims and "scenario" not in self.declared(name):
            da = da.isel(scenario=0, drop=True)
        for dim in self._missing(name, da.dims):
            da = da.expand_dims({dim: self.coords(dim)})
        return da.transpose(*self.declared(name)).rename(name)

    def _missing(self, name: str, laid: Collection[Hashable]) -> list[str]:
        """Return the declared dims of `name` that `laid` lacks.

        Raises
        ------
        ValueError
            `laid` holds a dim `name` does not declare.

        """
        dims = self.declared(name)
        extra = [d for d in laid if d not in dims]
        if extra:
            msg = f"{name}: dims {extra} are not declared ({dims})"
            raise ValueError(msg)
        return [d for d in dims if d not in laid]

    def _unpopulated(self, name: str) -> bool:
        """Whether a declared dim of parameter `name` has no label, so it has no cell to read."""
        return any(not len(self.coords(dim)) for dim in self.declared(name))

    def dtype(self, name: str) -> type:
        """Return the numpy dtype of the declared dtype of parameter `name`."""
        declared = self.spec.parameters[name].dtype
        return {"bool": bool, "int": int, "str": object}.get(declared, float)

    def filled(self, name: str, value: Any) -> xr.DataArray:
        """Return a grid over the declared dims of `name`, every cell `value`; NaN makes an int or bool grid float."""
        dims = self.declared(name)
        dtype = self.dtype(name)
        if dtype in (int, bool) and isinstance(value, float) and np.isnan(value):
            dtype = float
        shape = [len(self.coords(d)) for d in dims]
        return self.array(np.full(shape, value, dtype=dtype), dims, name)

    @once
    def static(self, c: Table) -> pd.DataFrame:
        """Return the static data of a component's units, of the first scenario."""
        static = of_scenario(c.static, self.n)
        return static[static.index.isin(self.names(c))]

    def column(self, c: Table, attr: str, dtype: Any) -> xr.DataArray:
        """Return a static column of a component's units over its unit dim."""
        return self.series(c, c.static[attr], dtype)

    def series(self, c: Table, column: pd.Series, dtype: Any) -> xr.DataArray:
        """Return a series over a component's static index as an array over its units."""
        column = of_scenario(column.to_frame(), self.n).iloc[:, 0]
        column = column[column.index.isin(self.names(c))]
        dim = snake(c.name)
        index = {dim: self._labels(c, column.index)}
        return xr.DataArray(column.to_numpy(dtype=dtype), index, dim)

    def _labels(self, c: Table, index: pd.Index) -> pd.Index | np.ndarray:
        """Return the unit labels in `index`: the build's shared index where they are its units."""
        names = self.names(c)
        return names if index.equals(names) else index.to_numpy(dtype=object)

    def unit_array(
        self,
        c: Table,
        da: xr.DataArray,
        snapshots: pd.Index | np.ndarray | None = None,
    ) -> xr.DataArray:
        """Return a `c.da` array relabelled into the spec's dims, without other coordinates.

        Its snapshots are the build's, or *snapshots* where given, which
        labels the snapshots of `da` as they are.
        """
        dim = snake(c.name)
        if "name" in da.dims:
            names = self.names(c)
            if not da.indexes["name"].equals(names):
                da = da.sel(name=da.indexes["name"].isin(names))
            labels = self._labels(c, da.indexes["name"])
            da = da.rename(name=dim).assign_coords({dim: labels})
        if "snapshot" in da.dims:
            if snapshots is None:
                snapshots = self.snapshots
                if da.sizes["snapshot"] == len(self.n.snapshots):
                    da = da.isel(snapshot=self.positions)
            tied = [
                k
                for k in da.coords
                if k == "snapshot" or (k not in da.dims and "snapshot" in da[k].dims)
            ]
            da = da.drop_vars(tied).assign_coords(snapshot=snapshots)
        da = self.over_scenarios(da)
        return da.drop_vars([k for k in da.coords if k not in da.dims])

    def over_scenarios(self, da: xr.DataArray) -> xr.DataArray:
        """Return `da` over the build's scenarios: one scenario of a network without them takes the label `BASE_SCENARIO`."""
        if "scenario" in da.dims and not self.n.has_scenarios:
            da = da.squeeze("scenario", drop=True)
        if "scenario" not in da.dims:
            da = da.expand_dims(scenario=self.scenarios)
        return da

    def da(self, c: Table, attr: str) -> xr.DataArray:
        """Return a PyPSA attribute of a component in the spec's dims."""
        values = self._numeric(c, attr)
        if values is None:
            return self.unit_array(c, c.da[attr])
        return self.array(values, self._laid(c, values), attr)

    def _laid(self, c: Table, values: np.ndarray) -> tuple[str, ...]:
        """Return the dims `values` lays a PyPSA attribute over."""
        varying = ("snapshot",) if values.ndim == 3 else ()
        return ("scenario", *varying, snake(c.name))

    @once
    def _kept(self, c: Table) -> np.ndarray | None:
        """Return the positions of the build's units in `c.static`, in their order, None where they are all of it.

        Raises
        ------
        ValueError
            A unit of the build is not in `c.static`.

        """
        names = self.names(c)
        if c.static.index.equals(names):
            return None
        positions = c.static.index.get_indexer(names)
        if (positions == -1).any():
            msg = f"{c.name} has no static data of {list(names[positions == -1])}"
            raise ValueError(msg)
        return positions

    def _numeric(self, c: Table, attr: str) -> np.ndarray | None:
        """Return a numeric PyPSA attribute over (scenario, snapshot, unit) or (scenario, unit), read off pandas.

        It holds what `unit_array` makes of `c.da[attr]`, without a step
        through xarray. None for what only that reads: a network with
        scenarios, the activity mask, labels and an attribute the
        component lacks. Under `options.debug.runtime_verification` it is
        None too, so every read passes the integrity check of `c.da`.
        """
        if self.n.has_scenarios or options.debug.runtime_verification:
            return None
        if attr == "active" or attr not in c.static:
            return None
        column = c.static[attr].to_numpy()
        if attr not in c.dynamic.keys():
            values = column
        elif c.dynamic[attr].columns.empty:
            values = np.broadcast_to(column, (len(self.n.snapshots), column.size))
        else:
            values = c._as_dynamic(attr).to_numpy()
        if values.dtype.kind not in "biuf":
            return None
        kept = self._kept(c)
        if kept is not None:
            values = values[..., kept]
        if values.ndim == 2 and not self._every_snapshot:
            values = values[self.positions]
        return values[np.newaxis]

    def attr(self, c: Table, name: str) -> str:
        """Return the PyPSA attribute a parameter `<list_name>_<attr>` or `<list_name>_<attr>_given` names.

        Raises
        ------
        NotImplementedError
            `c` has no such attribute.
        ValueError
            The attribute varies by snapshot, the spec holds it static.

        """
        attr = parameter_attribute(c.list_name, name)
        if not has_attribute(c, attr):
            msg = f"PyPSA has no data for the parameter {name!r}: {c.name} has no attribute {attr!r}. Add it as a column of the {c.name} components."
            raise NotImplementedError(msg)
        varies = attr == "active" or attr in c.dynamic.keys()
        if varies and "snapshot" not in self.declared(name):
            msg = f"{name} varies by snapshot in the network, but its spec entry has no `snapshot` dim. Add `snapshot` to its `dims`."
            raise ValueError(msg)
        return attr

    def attribute(self, c: Table, name: str) -> xr.DataArray:
        """Return a parameter `<list_name>_<attr>` named after a PyPSA attribute, read off `c.da`."""
        return self.frame(name, self._cast(name, self.da(c, self.attr(c, name))))

    def _cast(self, name: str, values: xr.DataArray) -> xr.DataArray:
        """Return `values` in the declared dtype of parameter `name`, a blank bool as false and an int with a NaN as it is."""
        declared = self.spec.parameters[name].dtype
        if declared == "bool":
            return values.fillna(False).astype(bool)
        if declared == "float":
            return values.astype(self.dtype(name))
        if declared == "int" and not pd.isna(values).any():
            return values.astype(int)
        return values

    @once
    def active(self, c: Components) -> xr.DataArray:
        """Whether each unit is active at each build snapshot, (unit, snapshot)."""
        mask = c.get_activity_mask(self.network_index)
        if isinstance(mask.columns, pd.MultiIndex):
            mask = mask.T.groupby(level="name").any().T
        mask = mask.reindex(columns=self.names(c))
        return self.array(mask.to_numpy(dtype=bool), ("snapshot", snake(c.name)))

    @once
    def active_by_period(self, c: Components) -> xr.DataArray:
        """Whether each unit is active in each period, (unit, period)."""
        active = self.active(c)
        if not len(self.period_of):
            return active.isel(snapshot=0, drop=True).expand_dims(period=self.periods)
        by_period = active.assign_coords(period=("snapshot", self.period_of))
        by_period = by_period.groupby("period").any("snapshot")
        return by_period.reindex(period=self.periods, fill_value=False)

    def array(
        self, values: Any, dims: str | Sequence[str], name: str | None = None
    ) -> xr.DataArray:
        """Return `values` laid over `dims`, each labelled as the build labels it."""
        dims = (dims,) if isinstance(dims, str) else tuple(dims)
        return xr.DataArray(values, {d: self.coords(d) for d in dims}, dims, name)


def of_scenario(static: pd.DataFrame, n: Network, scenario: Any = None) -> pd.DataFrame:
    """Return the static data of one scenario, by default the first, which every scenario shares."""
    if not n.has_scenarios:
        return static
    if static.empty:
        return static.droplevel("scenario")
    return static.xs(n.scenarios[0] if scenario is None else scenario, level="scenario")


def has_attribute(c: Table, attr: str) -> bool:
    """Whether a component has the attribute `attr`, static or varying."""
    return attr in c.static or attr in c.dynamic


def blank(labels: pd.Series) -> pd.Series:
    """Whether each label is blank: missing, or empty but for whitespace."""
    return labels.isna() | (labels.astype(str).str.strip() == "")


def network_labels(labels: pd.Index) -> pd.Index:
    """Return component labels in their network dtype, as objects where there are none."""
    return pd.Index(labels if len(labels) else labels.astype(object), name=None)
