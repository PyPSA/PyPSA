# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Readers: where the rows of an OGS document come from.

The translators see a `Reader` only: the rows of one type, the supplemental
attributes, the association tables, `ext` and the values of one time series.
`SystemFile` reads a `SystemDocument`, `PortfolioFile` a `PortfolioDocument`
together with its base system, and `SQLiteReader` is a stub that serves the
same interface from a table of component blobs, as a database would.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from pypsa.composite_lib.ogs.versioning import check_schema_version

#: The association tables a reader serves, by their document key.
ASSOCIATIONS = (
    "supplemental_attribute_associations",
    "requirements_associations",
    "time_series_associations",
    "plant_associations",
    "service_associations",
    "combined_cycle_associations",
)


class Reader(Protocol):
    """The interface a translator reads an OGS document through."""

    #: The `schema_version` of each document read, and what the check returned.
    versions: dict[str, tuple[str, str]]
    #: Seconds spent parsing.
    timings: dict[str, float]

    def types(self) -> list[str]:
        """Return the component types present."""
        ...

    def rows(self, t: str) -> list[dict]:
        """Return the components of one type, as parsed JSON objects."""
        ...

    def attributes(self) -> list[dict]:
        """Return the supplemental attributes."""
        ...

    def associations(self, kind: str) -> list[dict]:
        """Return the rows of one association table."""
        ...

    def ext(self) -> dict[str, dict]:
        """Return the `ext` entries, keyed by stringified component id."""
        ...

    def series(self, association: dict) -> np.ndarray:
        """Return the values of one time series association."""
        ...


class SystemFile:
    """A `SystemDocument` read from a JSON file, its series from the HDF5 sidecar."""

    kind = "SystemDocument"

    def __init__(
        self, path: str | Path, reader_version: str, doc: dict | None = None
    ) -> None:
        """Parse the document, unless given parsed, and check its schema version."""
        self.path = Path(path)
        t = time.perf_counter()
        self.doc: dict[str, Any] = doc if doc is not None else _parse(self.path)
        self.timings = {"parse": time.perf_counter() - t}
        outcome = check_schema_version(self.doc, reader_version)
        self.versions = {str(self.path): (self.doc["schema_version"], outcome)}
        self._h5: Any = None
        for a in self.doc.get("time_series_associations", []):
            a.setdefault("_reader", self)

    def types(self) -> list[str]:
        """Return the component types present."""
        return list(self.doc.get("components", {}))

    def rows(self, t: str) -> list[dict]:
        """Return the components of one type."""
        return self.doc.get("components", {}).get(t, [])

    def attributes(self) -> list[dict]:
        """Return the supplemental attributes."""
        return self.doc.get("supplemental_attributes", [])

    def associations(self, kind: str) -> list[dict]:
        """Return the rows of one association table."""
        return self.doc.get(kind, [])

    def ext(self) -> dict[str, dict]:
        """Return the `ext` entries."""
        return self.doc.get("ext") or {}

    def series(self, association: dict) -> np.ndarray:
        """Return the values at the dataset `uri` of the sidecar `time_series_storage_file`.

        The schema leaves `uri` to the store; this prototype reads it as a
        dataset path inside the sidecar.
        """
        if self._h5 is None:
            import h5py  # noqa: PLC0415

            name = self.doc.get("time_series_storage_file")
            if not name:
                msg = f"{self.path} has time series associations but no `time_series_storage_file`."
                raise ValueError(msg)
            self._h5 = h5py.File(self.path.parent / name, "r")
        return np.asarray(self._h5[association["uri"]][...], dtype=float)


class PortfolioFile:
    """A `PortfolioDocument` with its base system, read as one document.

    Ids are resolved across both: the rows of a type are those of the base
    system followed by those of the portfolio, and an id used in both is an
    error.
    """

    kind = "PortfolioDocument"

    def __init__(
        self, path: str | Path, reader_version: str, doc: dict | None = None
    ) -> None:
        """Parse the portfolio and its `base_system_file`, checking both versions."""
        self.portfolio = SystemFile(path, reader_version, doc)
        self.portfolio.kind = "PortfolioDocument"
        base = self.portfolio.doc.get("base_system_file")
        self.base = (
            SystemFile(self.portfolio.path.parent / base, reader_version)
            if base
            else None
        )
        self.parts = [p for p in (self.base, self.portfolio) if p is not None]
        self.versions = {k: v for p in self.parts for k, v in p.versions.items()}
        self.timings = {"parse": sum(p.timings["parse"] for p in self.parts)}
        self.doc = self.portfolio.doc

    def types(self) -> list[str]:
        """Return the component types of both documents."""
        return list(dict.fromkeys(t for p in self.parts for t in p.types()))

    def rows(self, t: str) -> list[dict]:
        """Return the components of one type from both documents."""
        return [r for p in self.parts for r in p.rows(t)]

    def attributes(self) -> list[dict]:
        """Return the supplemental attributes of both documents."""
        return [a for p in self.parts for a in p.attributes()]

    def associations(self, kind: str) -> list[dict]:
        """Return the rows of one association table from both documents."""
        return [a for p in self.parts for a in p.associations(kind)]

    def ext(self) -> dict[str, dict]:
        """Return the `ext` entries of both documents; a key in both is an error."""
        out: dict[str, dict] = {}
        for p in self.parts:
            if clash := out.keys() & p.ext().keys():
                msg = f"The `ext` keys {sorted(clash)} appear in the portfolio and in its base system."
                raise ValueError(msg)
            out |= p.ext()
        return out

    def series(self, association: dict) -> np.ndarray:
        """Return the values of a series from the document that holds it."""
        return association["_reader"].series(association)


class SQLiteReader:
    """A stub of a database reader: component blobs in one table.

    The table `components(type TEXT, blob TEXT)` holds one JSON object per
    row; `meta(key TEXT, value TEXT)` holds the document-level JSON values
    (`schema_version`, the association tables, `ext`). Time series are not
    served by this stub.
    """

    kind = "SystemDocument"

    def __init__(self, path: str | Path, reader_version: str) -> None:
        """Open the database and check the stored schema version."""
        self.con = sqlite3.connect(str(path))
        t = time.perf_counter()
        self.meta = {
            k: json.loads(v) for k, v in self.con.execute("SELECT key, value FROM meta")
        }
        self.timings = {"parse": time.perf_counter() - t}
        outcome = check_schema_version(self.meta, reader_version)
        self.versions = {str(path): (self.meta["schema_version"], outcome)}

    @staticmethod
    def write(path: str | Path, doc: dict) -> None:
        """Store a parsed `SystemDocument` in the stub's tables."""
        con = sqlite3.connect(str(path))
        con.execute("CREATE TABLE components(type TEXT, blob TEXT)")
        con.execute("CREATE TABLE meta(key TEXT, value TEXT)")
        con.executemany(
            "INSERT INTO components VALUES (?, ?)",
            [(t, json.dumps(r)) for t, rows in doc["components"].items() for r in rows],
        )
        con.executemany(
            "INSERT INTO meta VALUES (?, ?)",
            [(k, json.dumps(v)) for k, v in doc.items() if k != "components"],
        )
        con.commit()
        con.close()

    def types(self) -> list[str]:
        """Return the component types present."""
        return [t for (t,) in self.con.execute("SELECT DISTINCT type FROM components")]

    def rows(self, t: str) -> list[dict]:
        """Return the components of one type."""
        query = "SELECT blob FROM components WHERE type = ?"
        return [json.loads(b) for (b,) in self.con.execute(query, (t,))]

    def attributes(self) -> list[dict]:
        """Return the supplemental attributes."""
        return self.meta.get("supplemental_attributes", [])

    def associations(self, kind: str) -> list[dict]:
        """Return the rows of one association table."""
        return self.meta.get(kind, [])

    def ext(self) -> dict[str, dict]:
        """Return the `ext` entries."""
        return self.meta.get("ext") or {}

    def series(self, association: dict) -> np.ndarray:
        """Refuse: the stub serves no time series."""
        msg = "The SQLite stub serves no time series."
        raise NotImplementedError(msg)


def open_file(path: str | Path, reader_version: str) -> SystemFile | PortfolioFile:
    """Return the reader of a JSON file, a portfolio if it names a base system."""
    path = Path(path)
    if path.suffix in (".db", ".sqlite"):
        return SQLiteReader(path, reader_version)  # type: ignore[return-value]
    t = time.perf_counter()
    doc = _parse(path)
    parsed = time.perf_counter() - t
    is_portfolio = isinstance(doc, dict) and (
        "base_system_file" in doc or "aggregation" in doc
    )
    reader = (PortfolioFile if is_portfolio else SystemFile)(path, reader_version, doc)
    reader.timings["parse"] += parsed
    return reader


def _parse(path: Path) -> Any:
    return json.loads(path.read_bytes())
