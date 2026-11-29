# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The spec of `n.optimize()` and the layers a build lays over it.

It owns the rendered spec and its caches, the overrides as layers, the stack
of piecewise options, composite types and stored overrides of a network, the
keys a spec declares under its layers, and the fingerprints of its entries.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import re
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

from pypsa.optimization.spec._render import Names, Scalings, render, spec_files

if TYPE_CHECKING:
    from collections.abc import Sequence
    from importlib.resources.abc import Traversable

    from mathspec.spec import Spec

    from pypsa import Network
    from pypsa.optimization.piecewise import PiecewiseOptions

SPEC = files("pypsa.optimization.spec")


@functools.cache
def unit_dims() -> tuple[str, ...]:
    """Return the spec's unit dims, one per component with a formulation, which every entry lists first."""
    return tuple(sorted(c._unit_dim for c, _ in spec_files()))


@functools.cache
def _rendered(linearized_unit_commitment: bool) -> tuple[Spec, Names, Scalings]:
    """Return the spec, its PyPSA names and its scaling rules, rendered once per process."""
    return render(SPEC, patch_folder(linearized_unit_commitment))


Override = str | Path | Mapping[str, Any]
"""A change to the optimisation problem: a YAML file, YAML text or a mapping, written as a `mathspec.override` patch.

A `Path`, or a `str` that names an existing file, is read as a file. Any other
`str` is read as YAML text. Use it to annotate a function that returns
overrides:

>>> from pypsa.optimization import Override
>>> def no_ramps(component: str) -> Override:
...     keys = [f"{component}_p_ramp_limit_{d}" for d in ("up", "down")]
...     return {"constraints": dict.fromkeys(keys)}
>>> s = pypsa.Network().optimize.spec(overrides=[no_ramps("Generator")])
>>> "Generator_p_ramp_limit_up" in s.constraints
False
"""


def is_path(override: Override) -> TypeGuard[str | Path]:
    """Return whether *override* names a file: a path, or a `str` that names an existing file."""
    return isinstance(override, Path) or (
        isinstance(override, str) and os.path.isfile(override)  # noqa: PTH113
    )


def read_override(override: Override) -> dict[str, Any]:
    """Return *override* as the mapping it states.

    Raises
    ------
    FileNotFoundError
        A `str` names no file and is no YAML text of a mapping.
    TypeError
        *override* is not a path, YAML text or mapping, or states no mapping.

    """
    import yaml  # noqa: PLC0415

    if isinstance(override, Mapping):
        return dict(override)
    if is_path(override):
        stated = yaml.safe_load(Path(override).read_text())
    elif isinstance(override, str):
        error = None
        try:
            stated = yaml.safe_load(override)
        except yaml.YAMLError as e:
            stated, error = None, e
        if not isinstance(stated, Mapping):
            msg = f"No file {override!r} exists, and the string is not YAML text of an override either."
            msg += f" YAML reads: {error}" if error else ""
            raise FileNotFoundError(msg) from error
    else:
        msg = f"An override is a YAML path, YAML text or a mapping, not {type(override).__name__}."
        raise TypeError(msg)
    if not isinstance(stated, Mapping):
        msg = f"An override must hold a mapping of spec sections, not a {type(stated).__name__}."
        raise TypeError(msg)
    return dict(stated)


def _expanded(s: Spec) -> tuple[Spec, Spec]:
    return s, s.expand("piecewise")


@functools.cache
def _base(linearized_unit_commitment: bool) -> tuple[Spec, Spec]:
    return _expanded(_rendered(linearized_unit_commitment)[0])


#: The most patched formulations kept in memory; the oldest go first.
KEEP = 8
_PATCHED: dict[str, tuple[Spec, Spec]] = {}
Layer = tuple[str, dict[str, Any]]


def _formulation(
    linearized_unit_commitment: bool = False, layers: Sequence[Layer] = ()
) -> tuple[Spec, Spec]:
    """Return the spec with *layers* laid over it in turn, and its piecewise curves written out, which linopy builds from.

    Raises
    ------
    mathspec.errors.LanguageError
        A layer does not hold; the message names it by its label.

    """
    import mathspec  # noqa: PLC0415
    from mathspec.errors import LanguageError  # noqa: PLC0415

    base = _base(linearized_unit_commitment)
    if not layers:
        return base
    labels = [label for label, _ in layers]
    patches = [patch for _, patch in layers]
    key = json.dumps(
        [linearized_unit_commitment, patches], sort_keys=True, default=repr
    )
    if key not in _PATCHED:
        try:
            patched = mathspec.override(base[0], patches)
        except LanguageError as e:
            named = re.sub(
                r"(?:patch )?'#(\d+)'", lambda m: labels[int(m[1]) - 1], str(e)
            )
            raise LanguageError(named) from None
        _PATCHED[key] = _expanded(patched)
        while len(_PATCHED) > KEEP:
            del _PATCHED[next(iter(_PATCHED))]
    return _PATCHED[key]


def _link(link: Any, sign: str) -> list[str]:
    """Return a piecewise link as the spec writes it, which leaves out the default `==`."""
    return [link.expression, link.values, *([sign] if sign != "==" else [])]


def _piecewise_patch(base: Spec, options: Sequence[PiecewiseOptions]) -> dict:
    """Return the spec patch that states each curve by the method and sign its option names.

    The spec states linopy's `method='auto'` for PyPSA's default signs as
    two entries per curve, one picked by data. An option keeps the entry of
    its method, ungated from that pick, and removes the other; its sign
    goes on the curve's last link, the y-axis. `auto` with an equality
    takes the incremental entry, as linopy does.

    Raises
    ------
    NotImplementedError
        An option sets `cumulative_attr`, names units, two options name one curve, the curve has no
        entry of the method, or `auto` asks for another inequality than the
        spec's.
    ValueError
        An option names a curve the spec does not hold.

    """
    patch: dict[str, Any] = {}
    seen: set[tuple[str, str]] = set()
    for option in options:
        curve = (option.component, option.attribute)
        if option.cumulative_attr is not None:
            msg = f"The piecewise option cumulative_attr is not supported; remove it for {option.component}-{option.attribute}."
            raise NotImplementedError(msg)
        if option.name:
            msg = f"A piecewise option for named units ({option.name}) is not supported; give one for all units of {option.component}."
            raise NotImplementedError(msg)
        if curve in seen:
            msg = f"Several piecewise options for {option.component}-{option.attribute} are not supported; give one."
            raise NotImplementedError(msg)
        seen.add(curve)
        prefix = f"{option.component}_{option.attribute}"
        entries = {
            k: v
            for k, v in base.piecewise.items()
            if re.fullmatch(rf"{prefix}_(lp|incremental)", k)
        }
        if not entries:
            msg = f"No piecewise curve {option.component}-{option.attribute} to apply the option to."
            raise ValueError(msg)
        method = option.method
        if method == "auto" and option.sign == "==":
            method = "incremental"
        elif method == "auto":
            if any(
                list(e.links.values())[-1].sign != option.sign for e in entries.values()
            ):
                msg = f"method='auto' with sign '{option.sign}' is not supported for {option.component}-{option.attribute}; name the method."
                raise NotImplementedError(msg)
            continue
        kept = f"{prefix}_{method}"
        if kept not in entries:
            msg = f"method='{option.method}' is not supported for {option.component}-{option.attribute}."
            raise NotImplementedError(msg)
        entry = entries[kept]
        *head, (y, last) = entry.links.items()
        patch |= dict.fromkeys(set(entries) - {kept})
        patch[kept] = {
            "method": method,
            "links": {k: _link(v, v.sign) for k, v in head}
            | {y: _link(last, option.sign)},
        }
        if entry.where:
            patch[kept]["where"] = re.sub(
                rf"(NOT )?{prefix}_as_lp AND ", "", entry.where
            )
    return {"piecewise": patch}


def _piecewise_layers(
    linearized_unit_commitment: bool, piecewise_options: Sequence[PiecewiseOptions]
) -> list[Layer]:
    """Return the layer of the piecewise options, none without options."""
    if not piecewise_options:
        return []
    base = _base(linearized_unit_commitment)[0]
    return [("the piecewise options", _piecewise_patch(base, piecewise_options))]


def _per_call(overrides: Sequence[Override]) -> list[Layer]:
    """Return the layer of each per-call override, a path named by itself.

    Raises
    ------
    TypeError
        `overrides` is a single override, not a list of them.

    """
    if isinstance(overrides, str | Path | Mapping):
        msg = "`overrides` takes a list of overrides; put a single one in a list."
        raise TypeError(msg)
    return [
        (_per_call_label(k, o), read_override(o)) for k, o in enumerate(overrides, 1)
    ]


def _per_call_label(place: int, override: Override) -> str:
    if is_path(override):
        return f"the override {str(override)!r}"
    return f"the override #{place} of `overrides`"


def flatten_patch(patch: Mapping[str, Any]) -> dict[str, Any]:
    """Return what a patch writes by `<section>.<key>`, and the objective by `objective`."""
    entries = {
        f"{section}.{key}": entry
        for section, keyed in patch.items()
        if section != "objective" and isinstance(keyed, Mapping)
        for key, entry in keyed.items()
    }
    return entries | ({"objective": patch["objective"]} if "objective" in patch else {})


def update_keys(keys: set[str], patch: Mapping[str, Any]) -> set[str]:
    """Return the keys a spec declares once `patch` is laid over it."""
    entries = flatten_patch(patch)
    return (keys | entries.keys()) - {k for k, e in entries.items() if e is None}


@functools.cache
def _keys(linearized_unit_commitment: bool) -> frozenset[str]:
    """Return the keys of the spec, as `flatten_patch` names them."""
    return frozenset(flatten_patch(_base(linearized_unit_commitment)[0].to_dict()))


@functools.cache
def fingerprint(key: str) -> str:
    """Return a hash of the entry `key` of the default spec as `flatten_patch` names it, without its description."""
    entry = flatten_patch(_base(False)[0].to_dict()).get(key)
    if isinstance(entry, Mapping):
        entry = {k: v for k, v in entry.items() if k != "description"}
    text = json.dumps(entry, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _stack(
    n: Network,
    linearized_unit_commitment: bool,
    piecewise_options: Sequence[PiecewiseOptions] = (),
) -> tuple[list[Layer], set[str]]:
    """Return the layers a build of `n` lays over the spec before per-call overrides, and the keys the spec declares under them.

    They are the piecewise options, the composite types and the stored overrides, in turn.

    Raises
    ------
    ValueError
        A stored override no longer edits or creates what it was registered to,
        or PyPSA changed an entry it edits.

    """
    from pypsa import composites  # noqa: PLC0415
    from pypsa.optimization import overrides  # noqa: PLC0415

    plain = not linearized_unit_commitment and not piecewise_options
    layers = _piecewise_layers(linearized_unit_commitment, piecewise_options)
    layers += [
        (f"the composite type {k!r}", p) for k, p in composites.patches(n).items()
    ]
    keys = functools.reduce(
        update_keys, [p for _, p in layers], set(_keys(linearized_unit_commitment))
    )
    stored, keys = overrides.layers(n, keys, plain)
    return layers + stored, keys


def _check_stored(n: Network) -> None:
    """Check the stored overrides of `n` against the default spec, as registration does, whatever the build patches.

    Raises
    ------
    ValueError
        A stored override no longer edits or creates what it was registered to,
        or PyPSA changed an entry it edits.

    """
    _stack(n, linearized_unit_commitment=False)


def build_spec(
    n: Network,
    linearized_unit_commitment: bool = False,
    piecewise_options: Sequence[PiecewiseOptions] = (),
    overrides: Sequence[Override] = (),
) -> tuple[Spec, Spec]:
    """Return the spec a build of `n` builds from, with the stack of `n` and then *overrides* laid over it, and its piecewise curves written out.

    Raises
    ------
    mathspec.errors.LanguageError
        A layer does not hold, as where an override in *overrides* removes an
        entry a stored override removes already.

    """
    from mathspec.errors import LanguageError  # noqa: PLC0415

    if linearized_unit_commitment or piecewise_options:
        _check_stored(n)
    stack, _ = _stack(n, linearized_unit_commitment, piecewise_options)
    per_call = _per_call(overrides)
    try:
        return _formulation(linearized_unit_commitment, [*stack, *per_call])
    except LanguageError as e:
        if repeated := _repeated(n, per_call):
            text = "; ".join(repeated)
            msg = f"{text[:1].upper()}{text[1:]}. Drop the removal from `overrides`."
            raise LanguageError(msg) from e
        raise


def check_stack(n: Network) -> set[str]:
    """Check that the default spec holds under the stack of `n`, and return the keys it declares there.

    Raises
    ------
    ValueError
        The default formulation does not hold under the stack.

    """
    stack, keys = _stack(n, linearized_unit_commitment=False)
    _formulation(False, stack)
    return keys


def spec(
    linearized_unit_commitment: bool = False,
    piecewise_options: Sequence[PiecewiseOptions] = (),
    overrides: Sequence[Override] = (),
) -> Spec:
    """Return the spec of `n.optimize()` for a network without composites and stored overrides, patched for linearised unit commitment and piecewise options on request, with *overrides* laid over it in turn."""
    piecewise = _piecewise_layers(linearized_unit_commitment, piecewise_options)
    layers = [*piecewise, *_per_call(overrides)]
    return _formulation(linearized_unit_commitment, layers)[0]


def patch_folder(linearized_unit_commitment: bool) -> Traversable | None:
    """Return the patch folder of linearised unit commitment, where asked for."""
    return SPEC / "linearized_uc" if linearized_unit_commitment else None


def spec_names(linearized_unit_commitment: bool = False) -> Names:
    """Return the PyPSA names the spec states, patched for linearised unit commitment on request."""
    return copy.deepcopy(_rendered(linearized_unit_commitment)[1])


def spec_scalings(linearized_unit_commitment: bool = False) -> Scalings:
    """Return the scaling rules the spec states, patched for linearised unit commitment on request."""
    return dict(_rendered(linearized_unit_commitment)[2])


def _repeated(n: Network, per_call: Sequence[Layer]) -> list[str]:
    """Return where a per-call override removes an entry a stored override removes already."""
    stored = {k: _removals(p) for k, p in n.optimize.overrides.items()}
    return [
        f"{label} removes {both}, which the stored override {k!r} removes already"
        for label, patch in per_call
        for k, removed in stored.items()
        if (both := sorted(_removals(patch) & removed))
    ]


def _removals(patch: Mapping[str, Any]) -> set[str]:
    """Return the keys a patch removes."""
    return {k for k, entry in flatten_patch(patch).items() if entry is None}
