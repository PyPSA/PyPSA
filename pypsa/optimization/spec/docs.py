# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Render the spec as pages of the docs, one per source file.

`system.yaml` gives the index page. Each file under `traits/` gives a
page, rendered for the first component that declares it. Each component
gives a page with all that holds for it: its traits, renamed, and its own
file under `components/`. An entry shows its math and its source, renamed,
under its key as anchor. A page closes with the entries it reads from
other pages and a legend of the symbols it uses or declares.

A hand-written page embeds entries by marker, see `marker`.
"""

from __future__ import annotations

import functools
import math
import posixpath
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import mathspec
import yaml
from mathspec._typesetting import _walk
from mathspec.program import Column, DimensionTable, ExpressionReference

from pypsa.optimization.spec._passive_branch import CYCLE_SCALE
from pypsa.optimization.spec.layers import SPEC, patch_folder, spec
from pypsa.optimization.spec.naming import owner, parameter_attribute
from pypsa.optimization.spec.render import (
    PLACEHOLDERS,
    WORD,
    load,
    renamed,
    renamer,
    snake,
    spec_files,
    symbols,
)
from pypsa.optimization.spec.sources import _providers

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from importlib.resources.abc import Traversable

    from mathspec.spec import Spec

    from pypsa.components.components import Components

#: The sections whose entries print as a line, in page order, with their kind.
LINES = {
    "variables": "Variable",
    "expressions": "Definition",
    "conditions": "Condition",
    "constraints": "Constraint",
    "piecewise": "Curve",
    "assumptions": "Assumption",
}
#: The sections a page takes entries from: those that print as a line, then those only its legend explains.
SECTIONS = (*LINES, "parameters", "mappings")
#: The sections whose entries the legend explains, with their kind.
LEGEND = {
    "parameters": "parameter",
    "variables": "variable",
    "expressions": "definition",
    "conditions": "condition",
}
#: What each placeholder of a trait stands for, as the trait pages name it.
ROLES = {
    "COMPONENT": "List name",
    "UNIT": "Unit dimension",
    "NOM": "Nominal capacity",
    "POWER": "Power variable",
    "LEVEL": "Storage level",
    "CYCLIC": "Cyclic flag",
    "COEF": "Port coefficient",
}
INDEX = "index.md"
#: The fields of a node of the program that name columns of the dimension table it names.
COLUMNS = ("column", "joined", "grouped")
#: The folder of the generated pages in the docs.
ROOT = "user-guide/optimization/formulation"
#: What parts a line from its quantifier.
QUANTIFIER = r" \qquad "
#: The word that, as first argument of a marker, takes the spec of linearised unit commitment.
LINEARIZED = "linearized"

Groups = list[tuple[str, list["Entry"]]]


@dataclass(frozen=True)
class Entry:
    """One entry of a source file.

    Attributes
    ----------
    key : str
        Its key in the rendered spec, of a mapping `<subject>.<mapping>`.
    section : str
        The section it stands in, one of `SECTIONS`.
    source : dict[str, Any] | str
        Its entry as the file states it, renamed, with `scaling:`.
    page : str
        The page it is anchored on, empty for an entry of a patch, which no page shows.

    """

    key: str
    section: str
    source: dict[str, Any] | str
    page: str

    @property
    def mapping(self) -> dict[str, Any]:
        """Its source as a mapping, empty for a source written as text."""
        return self.source if isinstance(self.source, dict) else {}


class _Context(NamedTuple):
    spec: Spec
    table: mathspec.SymbolTable
    names: Mapping[str, str]
    indices: Mapping[str, str]
    sets: Mapping[str, str]
    upright: Callable[[str], str]
    owners: Mapping[str, str]
    attributes: Mapping[str, str]


def _entries(path: Traversable, rename: Callable[[str], str], page: str) -> list[Entry]:
    """Return the entries of the source file at *path* in `SECTIONS`, renamed by *rename*."""
    if not path.is_file():
        return []
    data, scalings = load(path, rename)
    entries = []
    mappings = {
        f"{subject}.{column}": body
        for subject, columns in data.get("mappings", {}).items()
        for column, body in columns.items()
    }
    for section in SECTIONS:
        for key, body in (data | {"mappings": mappings}).get(section, {}).items():
            name = rename(key)
            source = renamed(body, rename)
            if isinstance(source, dict) and (section, name) in scalings:
                source["scaling"] = scalings[section, name]
            entries.append(Entry(name, section, source, page))
    return entries


def _page_of(c: Components) -> str:
    return f"components/{snake(c.name)}.md"


def _read(node: Any) -> Iterator[str]:
    """Yield each name *node* holds, but in the body of a named expression or condition it reads.

    A column of a dimension table is named `<dimension>.<column>`, as a mapping is keyed.
    """
    if isinstance(node, str):
        yield node
    elif isinstance(node, Mapping):
        for value in node.values():
            yield from _read(value)
    elif isinstance(node, tuple | list | frozenset):
        for value in node:
            yield from _read(value)
    elif is_dataclass(node):
        if isinstance(node, Column):
            yield f"{node.table}.{node.name}"
        values = {f.name: getattr(node, f.name) for f in fields(node)}
        for key, value in values.items():
            if key in ("body", "description") or isinstance(value, DimensionTable):
                continue
            yield from _read(value)
            if key in COLUMNS and isinstance(value, str | tuple):
                columns = (value,) if isinstance(value, str) else value
                yield from (f"{values['name']}.{column}" for column in columns)


def _link(page: str, target: str, anchor: str = "") -> str:
    """Return the link from *page* to *target*, at *anchor* where given.

    A link always holds a slash, since the plugin `autolinks` resolves one
    without by the file name alone.
    """
    relative = posixpath.relpath(target, posixpath.dirname(page) or ".")
    path = "" if target == page else relative if "/" in relative else f"./{relative}"
    return f"{path}#{anchor}" if anchor else path


def _cell(text: str | None) -> str:
    return " ".join((text or "").split()).replace("|", "\\|")


def _row(cells: Iterable[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(header: list[str], rows: Iterable[Iterable[str]]) -> str:
    lines = [_row(header), _row("---" for _ in header), *map(_row, rows)]
    return "\n".join(lines)


def _fenced(first: str, text: str, last: str, indent: str = "") -> str:
    """Return *text* between the lines *first* and *last*, each line indented by *indent*."""
    lines = "\n".join([first, *text.splitlines(), last])
    return textwrap.indent(lines, indent, lambda _: True)


def _math(latex: str, indent: str = "") -> str:
    return _fenced("$$", latex, "$$", indent)


def _line(entry: Entry, ctx: _Context) -> str:
    return mathspec.typeset_line(
        ctx.spec, entry.key, "latex", symbols=ctx.table, inline_expressions=False
    )


def _body(entry: Entry, ctx: _Context, lead: str) -> str:
    """Return *lead* with the description of *entry*, then its math and source as tabs."""
    source = yaml.safe_dump(
        {entry.key: entry.source},
        sort_keys=False,
        allow_unicode=True,
        width=88,
        default_flow_style=False if isinstance(entry.source, str) else None,
    )
    code = _fenced("```yaml", source, "```", "    ")
    described = entry.mapping.get("description") or ""
    text = " ".join([lead, *described.split()])
    math = _math(_line(entry, ctx), "    ")
    return f'{text}\n\n=== "Math"\n\n{math}\n\n=== "YAML"\n\n{code}\n'


def _block(entry: Entry, ctx: _Context) -> str:
    """Return the heading, description, math and source of *entry*."""
    lead = f"*{LINES[entry.section]}.*"
    return f"### `{entry.key}` {{#{entry.key}}}\n\n{_body(entry, ctx, lead)}"


def _over(dims: Iterable[str], sets: Mapping[str, str]) -> str:
    """Return the product of the sets of *dims*."""
    return r" \times ".join(sets[d] for d in dims)


def _reads(entries: list[Entry], ctx: _Context) -> set[str]:
    """Return the keys of *entries* and the names they read."""
    program = ctx.spec.program
    stated = [e for e in entries if e.section != "mappings"]
    return {e.key for e in entries} | {
        name for e in stated for name in _read(getattr(program, e.section)[e.key])
    }


def _set_row(dim: str, description: str | None, ctx: _Context) -> list[str]:
    """Return the legend row of the set of dimension *dim*."""
    return [
        f"${ctx.sets[dim]}$",
        f"${ctx.indices[dim]}$",
        f"`{dim}`",
        _cell(description),
    ]


def _symbol_row(kind: str, name: str, entry: Any, ctx: _Context) -> list[str]:
    """Return the legend row of the named symbol *name*."""
    over = _over(entry.dims, ctx.sets)
    attribute = ctx.attributes.get(name)
    return [
        f"${ctx.names[name]}$",
        f"`{name}`",
        f"`{attribute}`" if attribute else "",
        kind,
        f"${over}$" if over else "",
        _cell(entry.description),
    ]


def _mapping_rows(read: set[str], ctx: _Context) -> list[list[str]]:
    """Return the legend row of each mapping among *read*, named `<subject>.<mapping>`."""
    return [
        [
            f"${ctx.upright(column)}$",
            f"`{subject}[{column}]`",
            "",
            "mapping",
            rf"${ctx.sets[subject]} \to {ctx.sets[mapping.dim]}$",
            _cell(mapping.description),
        ]
        for subject, mappings in ctx.spec.mappings.items()
        for column, mapping in mappings.items()
        if f"{subject}.{column}" in read
    ]


def _symbols(read: set[str], ctx: _Context) -> str:
    """Return the tables of the sets and the named symbols among *read*."""
    program = ctx.spec.program
    set_rows = [
        _set_row(d, entry.description, ctx)
        for d, entry in program.dimensions.items()
        if d in read
    ]
    symbol_rows = _mapping_rows(read, ctx) + [
        _symbol_row(kind, name, getattr(program, section)[name], ctx)
        for section, kind in LEGEND.items()
        for name in sorted(read & set(getattr(program, section)))
    ]
    sets = _table(["Set", "Index", "Dimension", "Description"], set_rows)
    names = _table(
        ["Symbol", "Name", "Attribute", "Kind", "Over", "Description"], symbol_rows
    )
    return f"{sets}\n\n{names}"


def _legend(page: str, entries: list[Entry], ctx: _Context) -> str:
    """Return the links to what *entries* read from other pages, and the legend of the symbols they use or declare."""
    read = _reads(entries, ctx)
    symbols = f"## Symbols\n\n{_symbols(read, ctx)}"
    here = {e.key for e in entries}
    uses = sorted(n for n in read - here if ctx.owners.get(n, page) != page)
    if not uses:
        return symbols
    links = "\n".join(f"- [`{n}`]({_link(page, ctx.owners[n], n)})" for n in uses)
    return f"## Uses\n\nWhat this page reads from other pages.\n\n{links}\n\n{symbols}"


def _render(page: str, title: str, intro: str, groups: Groups, ctx: _Context) -> str:
    """Return the page at *page*: title, intro, each group's lines under its heading, then the legend."""
    body = [
        f"## {heading}\n\n" + "\n".join(_block(e, ctx) for e in lines)
        for heading, group in groups
        if (lines := [e for e in group if e.section in LINES])
    ]
    entries = [e for _, group in groups for e in group]
    return "\n\n".join([f"# {title}", intro, *body, _legend(page, entries, ctx)]) + "\n"


def _by_section(entries: list[Entry]) -> Groups:
    """Group *entries* by section, under the plural of its kind; a section only the legend explains has no heading."""
    groups: Groups = []
    for section in SECTIONS:
        heading = f"{LINES[section]}s" if section in LINES else ""
        groups.append((heading, [e for e in entries if e.section == section]))
    return groups


def _index(system: list[Entry], components: list[Components], ctx: _Context) -> str:
    """Return the index page: the system file, the objective and the links to the other pages.

    Raises
    ------
    ValueError
        The spec does not optimize one named expression.

    """
    objective = ctx.spec.program.objective
    if objective is None or not isinstance(objective.expression, ExpressionReference):
        msg = "The spec does not optimize one named expression."
        raise ValueError(msg)
    sense = r"\min" if objective.sense == "minimize" else r"\max"
    traits = sorted({t for c in components for t in c._traits})
    intro = "\n\n".join(
        [
            "These pages are generated from the YAML spec in `pypsa/optimization/spec/`, "
            "from which `n.optimize()` builds its model. Each entry shows its math and "
            "its source.",
            " ".join((ctx.spec.description or "").split()),
            "## Objective\n\n"
            + _math(rf"{sense} \; {ctx.names[objective.expression.name]}"),
            "## Traits\n\n" + "\n".join(f"- [{t}](traits/{t}.md)" for t in traits),
            "## Components\n\n"
            + "\n".join(f"- [{c.name}]({_page_of(c)})" for c in components),
        ]
    )
    return _render(INDEX, "Formulation", intro, _by_section(system), ctx)


def _component(c: Components, groups: Groups, ctx: _Context) -> str:
    """Return the page of component *c*, with the entries of each of its source files in *groups*."""
    page = _page_of(c)
    intro = (
        f"Everything `n.optimize()` states for the `{c.name}` component: the traits "
        f"it declares, renamed for it, and its own file `components/{snake(c.name)}.yaml`."
    )
    linked = [
        (f"Trait [{t}]({_link(page, f'traits/{t}.md')})", group)
        for t, group in groups
        if t
    ]
    own = (f"Component file `components/{snake(c.name)}.yaml`", dict(groups)[""])
    return _render(page, c.name, intro, [*linked, own], ctx)


def _trait(trait: str, entries: list[Entry], ctx: _Context) -> str:
    """Return the page of *trait*, its *entries* rendered for the first component that declares it."""
    page = f"traits/{trait}.md"
    declaring = [c for c, files in spec_files() if trait in files]
    found = [symbols(c) for c in declaring]
    roles = [r for r in ROLES if any(r in f for f in found)]
    names = _table(
        [ROLES[r] for r in roles],
        ([f"`{f[r]}`" if r in f else "" for r in roles] for f in found),
    )
    intro = (
        f"The trait `{trait}` states one formulation, in `traits/{trait}.yaml`, for "
        f"each component that declares it. This page shows it for "
        f"[`{declaring[0].name}`]({_link(page, _page_of(declaring[0]))}). Each "
        f"component gives the trait these names:\n\n{names}"
    )
    return _render(page, trait, intro, _by_section(entries), ctx)


@functools.cache
def _files(root: Traversable) -> tuple[list[Entry], dict[str, Groups]]:
    """Return the entries of the system file under *root*, and of each component its entries grouped by source file."""
    system = _entries(root / "system.yaml", lambda name: name, INDEX)
    groups = {
        c.name: [
            (t, _entries(root / path, renamer(c), _page_of(c)))
            for t, path in files.items()
        ]
        for c, files in spec_files()
    }
    return system, groups


def _every(root: Traversable) -> list[Entry]:
    system, groups = _files(root)  # type: ignore[arg-type]
    return [*system, *(e for g in groups.values() for _, group in g for e in group)]


def _stated(
    names: Mapping[str, str], sets: Mapping[str, str], declared: set[str]
) -> dict[str, str]:
    """Return the symbol of each entry of the spec that *names* names.

    A key over placeholders names the entry of each component that
    declares it, with `UNIT` in its symbol that component's set. A key
    without placeholders names one entry and wins over a key with them.

    Raises
    ------
    ValueError
        A key names no entry of the spec.

    """
    words = {k: PLACEHOLDERS.intersection(WORD.findall(k)) for k in names}
    stated: dict[str, str] = {}
    for key in sorted(names, key=lambda k: not words[k]):
        found = {
            renamer(c)(key): names[key].replace("UNIT", sets[snake(c.name)])
            for c, _ in spec_files()
            if words[key] <= symbols(c).keys()
        }
        if not (found := {n: s for n, s in found.items() if n in declared}):
            msg = f"`symbols.yaml` names `{key}`, which no entry of the spec matches."
            raise ValueError(msg)
        stated |= found
    return stated


def _attribute(c: Components, e: Entry, dims: tuple[str, ...]) -> str | None:
    """Return the PyPSA attribute of *c* that the parameter *e* reads, or the variable *e* is written back to."""
    attr = parameter_attribute(c.list_name, e.key)
    candidates = [attr]
    if e.section == "variables":
        candidates = [f"{attr}_opt", attr]
    held, frame = (c.static, c.list_name)
    if "snapshot" in dims:
        held, frame = (c.dynamic, f"{c.list_name}_t")
    found = next((a for a in candidates if a in held), None)
    return found and f"n.{frame}.{found}"


def _attributes(spec: Spec) -> dict[str, str]:
    """Return the PyPSA attribute of each parameter a component holds as is, and of each variable written back to one."""
    program = spec.program
    components = {c.list_name: c for c, _ in spec_files()}
    derived = _providers(components.values(), set(program.parameters))
    found: dict[str, str] = {}
    held = (e for e in _every(SPEC) if e.section in ("parameters", "variables"))
    for e in held:
        key = owner(e.key, components)
        if key is None or e.key in derived:
            continue
        c = components[key]
        dims = getattr(program, e.section)[e.key].dims
        if attribute := _attribute(c, e, dims):
            found[e.key] = attribute
    return found


@functools.cache
def _context(linearized_unit_commitment: bool = False) -> _Context:
    """Return how the spec, patched for linearised unit commitment on request, prints.

    Raises
    ------
    ValueError
        `symbols.yaml` names an entry the spec lacks.
    mathspec.errors.SchemaError
        `symbols.yaml` names a dimension the spec lacks.

    """
    s = spec(linearized_unit_commitment)
    program = s.program
    data = yaml.safe_load((SPEC / "symbols.yaml").read_text())
    data["names"]["cycles_scale"] = f"10^{{{math.log10(CYCLE_SCALE):g}}}"
    sets = {d: entry["set"] for d, entry in data["dimensions"].items()}
    declared = {*program.parameters, *program.variables, *program.expressions}
    data["names"] = _stated(data["names"], sets, declared)
    table = mathspec.SymbolTable.load(data)
    symbols_ = _walk(s, "latex", table, inline_expressions=False)
    return _Context(
        s,
        table,
        symbols_.symbols.name,
        symbols_.symbols.index,
        symbols_.symbols.set,
        symbols_.format.upright,
        {e.key: e.page for e in _every(SPEC) if e.section in LINES},
        _attributes(s),
    )


def _first(entries: list[Entry]) -> dict[str, Entry]:
    """Return *entries* by key, the first of each key, so a line wins over a parameter of its name."""
    keyed: dict[str, Entry] = {}
    for e in entries:
        keyed.setdefault(e.key, e)
    return keyed


@functools.cache
def _keyed(linearized_unit_commitment: bool) -> dict[str, Entry]:
    """Return each entry by its key, those of the patch of linearised unit commitment on request."""
    keyed = _first(_every(SPEC))
    patch = patch_folder(linearized_unit_commitment)
    if patch is not None:
        patched = _first(_every(patch))
        keyed |= {k: replace(e, page="") for k, e in patched.items()}
    return keyed


def _lookup(keys: list[str], linearized_unit_commitment: bool) -> list[Entry]:
    """Return the entries of *keys*.

    Raises
    ------
    ValueError
        *keys* is empty or names an entry the spec lacks.

    """
    keyed = _keyed(linearized_unit_commitment)
    missing = [k for k in keys if k not in keyed]
    if not keys or missing:
        msg = f"The spec has no entries {missing or keys}."
        raise ValueError(msg)
    return [keyed[k] for k in keys]


def _anchored(entry: Entry, root: str, text: str) -> str:
    """Return *text*, linked to *entry* on its generated page under *root* where one shows it."""
    return f"[{text}]({root}/{entry.page}#{entry.key})" if entry.page else text


def _snippet(entries: list[Entry], root: str, ctx: _Context) -> str:
    """Return each of *entries* with its kind, key, description, math and source.

    Raises
    ------
    ValueError
        An entry prints no line.

    """
    lineless = [e.key for e in entries if e.section not in LINES]
    if lineless:
        msg = f"The entries {lineless} print no line."
        raise ValueError(msg)
    return "\n".join(
        _body(e, ctx, f"*{LINES[e.section]}* {_anchored(e, root, f'`{e.key}`')}:")
        for e in entries
    )


def _constraints(entries: list[Entry], root: str, ctx: _Context) -> str:
    """Return a table of *entries*: the relation each states, without its quantifier, and its name."""
    rows = (
        [
            f"${_cell(_line(e, ctx).split(QUANTIFIER, 1)[0])}$",
            _anchored(e, root, f"`{e.key}`"),
        ]
        for e in entries
    )
    return _table(["Constraint", "Name"], rows)


#: What each marker prints, by its kind.
MARKERS: dict[str, Callable[[list[Entry], str, _Context], str]] = {
    "spec": _snippet,
    "spec-legend": lambda entries, _, ctx: _symbols(_reads(entries, ctx), ctx),
    "spec-table": _constraints,
}


def marker(kind: str, args: str, page: str) -> str:
    """Return the markdown that a marker `<!-- md:KIND ARGS -->` on the docs page *page* stands for.

    *args* names entries by key, after the word `LINEARIZED` to take them
    from the spec of linearised unit commitment. The kind `spec` prints
    each entry as the generated pages do, `spec-legend` the legend of the
    symbols they use or declare, `spec-table` a table of their relations
    and names.

    Raises
    ------
    ValueError
        *kind* is no marker, or *args* names no entry or one the spec lacks.

    """
    if kind not in MARKERS:
        msg = f"No marker {kind!r}, only {sorted(MARKERS)}."
        raise ValueError(msg)
    words = args.split()
    linearized = words[:1] == [LINEARIZED]
    entries = _lookup(words[linearized:], linearized)
    root = posixpath.relpath(ROOT, posixpath.dirname(page))
    return MARKERS[kind](entries, root, _context(linearized))


@functools.cache
def pages() -> dict[str, str]:
    """Return the formulation pages of the docs, keyed by their path relative to the formulation folder.

    Raises
    ------
    mathspec.errors.SchemaError
        `symbols.yaml` names a dimension or entry the spec lacks.

    """
    ctx = _context()
    system, groups = _files(SPEC)  # type: ignore[arg-type]
    components = [c for c, _ in spec_files()]
    examples: dict[str, list[Entry]] = {}
    for c in components:
        for t, group in groups[c.name]:
            if t:
                examples.setdefault(t, group)
    return {
        INDEX: _index(system, components, ctx),
        **{_page_of(c): _component(c, groups[c.name], ctx) for c in components},
        **{f"traits/{t}.md": _trait(t, examples[t], ctx) for t in sorted(examples)},
    }
