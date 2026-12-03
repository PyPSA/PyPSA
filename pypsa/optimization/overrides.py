# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Overrides stored on a network, which every build of `n.optimize()` applies to the formulation.

Each is a `mathspec.override` patch, as the argument `overrides` of
`n.optimize()` takes. The network keeps it, so copies and saved networks keep
it, and a loaded network builds the model its author built.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pypsa._registry import Registry, jsonable, keys_with
from pypsa.optimization.spec.groups import patch as groups_patch
from pypsa.optimization.spec.groups import restated
from pypsa.optimization.spec.layers import (
    fingerprint,
    flatten_patch,
    is_path,
    read_override,
    update_keys,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pypsa import Network
    from pypsa.optimization.spec.layers import Layer, Override


class Overrides(Registry[dict[str, Any]]):
    """The overrides stored on a network.

    `n.optimize.overrides` reads as a mapping of each name to its patch, in
    the order the overrides were registered. Change it with `register`,
    `unregister` and `clear`.

    Every build applies the stored overrides in their order, after the
    composite types and before the `overrides` of `n.optimize()`, so a
    later one wins. An override may change, remove and add entries of the
    formulation. PyPSA records which entries it edits, that is changes or
    removes, and which it adds. A build refuses an override when an entry it
    edits no longer exists, when PyPSA changed an entry it changes, or when an
    entry it adds exists already.

    Examples
    --------
    >>> n = pypsa.Network()
    >>> no_ramp = {"constraints": {"Generator_p_ramp_limit_up": None}}
    >>> n.optimize.overrides.register(no_ramp, name="no_ramp")
    >>> n.optimize.overrides
    Overrides ['no_ramp']
    >>> n.optimize.overrides["no_ramp"]
    {'constraints': {'Generator_p_ramp_limit_up': None}}
    >>> n.optimize.overrides.unregister("no_ramp")
    >>> len(n.optimize.overrides)
    0

    """

    kind = "overrides"
    noun = "override"
    _math = "patch"

    def __getitem__(self, name: str) -> dict[str, Any]:
        """Return the patch of a stored override.

        Parameters
        ----------
        name : str
            The name of the override.

        Returns
        -------
        dict
            A copy of the patch.

        Raises
        ------
        KeyError
            No override of this name is registered.

        """
        return copy.deepcopy(self._entry(name)["patch"])

    def _writes(self, name: str) -> tuple[set[str], set[str]]:
        entry = self._entry(name)
        return set(flatten_patch(entry["patch"])), set(entry["creates"])

    @classmethod
    def _told(cls, entry: Any) -> Any:
        """Return the patch: the `edits` and `creates` follow from what the override was registered over."""
        return entry["patch"]

    def register(
        self, override: Override, name: str | None = None, overwrite: bool = False
    ) -> None:
        """Store an override on the network.

        PyPSA checks the override against the default formulation, the
        composite types and the stored overrides. An override of linearised
        unit commitment or of piecewise options must stay in the `overrides`
        of `n.optimize()`. If PyPSA refuses the override, the network stays
        unchanged.

        Parameters
        ----------
        override : str | Path | dict
            A `mathspec.override` patch as the argument `overrides` of
            `n.optimize()` takes it: a YAML file, YAML text or a mapping.
        name : str, optional
            The name to register it under, a Python identifier. A file takes
            its stem by default. Text and a mapping need a `name`.
        overwrite : bool, default False
            Whether to replace a stored override of this name. The new
            override takes its place in the order.

        Raises
        ------
        FileNotFoundError
            A `str` names no file and is no YAML text of a mapping.
        ValueError
            The name is missing or not an identifier, an override of this name
            is registered and `overwrite` is False, the patch holds a value
            that JSON cannot store, the same patch is registered under another
            name, or a stored override no longer fits.
        mathspec.errors.LanguageError
            The patch does not fit the formulation, as when it removes an entry
            that does not exist, or a later stored override does not fit with
            it.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> up = {"constraints": {"Generator_p_ramp_limit_up": None}}
        >>> down = {"constraints": {"Generator_p_ramp_limit_down": None}}
        >>> n.optimize.overrides.register(up, name="no_ramp")
        >>> n.optimize.overrides.register(down, name="no_ramp", overwrite=True)
        >>> n.optimize.overrides["no_ramp"]
        {'constraints': {'Generator_p_ramp_limit_down': None}}

        """
        layer = read_override(override)
        from_file = name is None
        if name is None:
            if not is_path(override):
                msg = "Pass `name` to register an override given as text or a mapping."
                raise ValueError(msg)
            name = Path(override).stem
        if not isinstance(name, str) or not name.isidentifier():
            msg = f"{name!r} is not a valid override name. Use a Python identifier, such as 'no_ramps'."
            if from_file:
                msg += " Pass `name` to register the file under another name."
            raise ValueError(msg)
        self._check_free(name, overwrite)
        patch = jsonable(layer, f"The override {name!r}")
        stored = self._stored()
        twin = [k for k, e in stored.items() if k != name and e["patch"] == patch]
        if twin:
            msg = f"The override {name!r} is registered already as {twin[0]!r}. Use that name, or unregister it first."
            raise ValueError(msg)
        keys = keys_with(self._n, self._lower(name))
        entries = flatten_patch(patch)
        generated = flatten_patch(groups_patch(self._n))
        own = entries.keys() - restated(f"the override {name!r}", entries, generated)
        content = {
            "patch": patch,
            "edits": {
                k: None if entries[k] is None else fingerprint(k)
                for k in sorted(own & keys)
            },
            "creates": sorted(own - keys),
        }
        self._store(name, content)


def layers(
    n: Network, keys: set[str], plain: bool, generated: Mapping[str, Any]
) -> tuple[list[Layer], set[str]]:
    """Return the stored patches of `n`, each with the label a refusal names it by, and the keys the spec declares under them.

    Parameters
    ----------
    n : Network
        The network that stores the overrides.
    keys : set of str
        The keys the spec declares below the stored overrides, as
        `section.key`.
    plain : bool
        Whether the build is without linearised unit commitment and
        piecewise options, as registration checks.
    generated : Mapping
        What the user groups of `n` write, as `flatten_patch` names it. An
        override may declare such an entry as the groups do.

    Raises
    ------
    ValueError
        An override edits a key the spec below it no longer declares, which
        would add the entry, or one PyPSA changed since it was registered; or
        it creates one it now declares, which would edit it; or it declares
        an entry of the user groups differently from them.

    """
    stored = []
    for name, entry in n.optimize.overrides._stored().items():
        if not {"patch", "edits", "creates"} <= entry.keys():
            msg = f"The stored override {name!r} lacks `patch`, `edits` or `creates`. Register its patch again with `overwrite=True`."
            raise ValueError(msg)
        label = f"the stored override {name!r}"
        same = restated(label, flatten_patch(entry["patch"]), generated)
        gone = [k for k in entry["edits"] if k not in keys]
        taken = [k for k in entry["creates"] if k in keys and k not in same]
        changed = [
            k
            for k, h in entry["edits"].items()
            if h is not None and k in keys and h != fingerprint(k)
        ]
        checks = (
            ("edits", gone, "which no longer exist"),
            ("adds", taken, "which exist already"),
            ("changes", changed, "which PyPSA now defines differently"),
        )
        drift = [f"{verb} {found}, {why}" for verb, found, why in checks if found]
        if drift:
            advice = (
                "The formulation or the composite types changed since you registered it. Check the override and register it again with `overwrite=True`."
                if plain or changed
                else "Stored overrides must work without linearised unit commitment and piecewise options. Pass this override to `n.optimize(overrides=[...])` instead."
            )
            msg = f"The stored override {name!r} {' and '.join(drift)}. {advice}"
            raise ValueError(msg)
        keys = update_keys(keys, entry["patch"])
        stored.append((label, entry["patch"]))
    return stored, keys
