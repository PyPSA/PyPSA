# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""MultiPort components module."""

from __future__ import annotations

import logging
from abc import abstractmethod

import numpy as np
import pandas as pd

from pypsa.components.components import Components
from pypsa.constants import RE_PORTS_GE_2

logger = logging.getLogger(__name__)


class _Multiport(Components):
    """_Multiport components class.

    This class is used for shared functionality for components with multiple ports.

    See Also
    --------
    [pypsa.Components][]

    """

    @property
    def additional_ports(self) -> list[str]:
        """Identify additional component ports (bus connections) beyond predefined ones.

        Returns
        -------
        list of strings
            List of additional ports. E.g. ["2", "3"] for bus2, bus3.

        Also see
        ---------
        pypsa.Components.ports

        Examples
        --------
        >>> n = pypsa.Network()
        >>> _ = n.add("Link", "link1", bus0="bus1", bus1="bus2", bus2="bus3")
        >>> n.components.links.additional_ports
        ['2']

        """
        return [
            match.group(1)
            for col in self.static.columns
            if (match := RE_PORTS_GE_2.search(col))
        ]

    @property
    @abstractmethod
    def _output_ports(self) -> list[str]:
        """Return the list of output port identifiers.

        Returns
        -------
        list of str
            Port identifiers for output ports.

        """
        ...

    def _port_suffix(self, port: str | int) -> str:
        """Return the attribute suffix for a given port, from the type's port table.

        Parameters
        ----------
        port : str | int
            Port identifier.

        Returns
        -------
        str
            Suffix used for port-specific attributes, e.g. `""` for a Link's
            port 1 and `"1"` for a Process's.

        """
        attr = self._coefficient_attr
        return self.port_table.column(attr, int(port))[len(attr) :]

    @property
    @abstractmethod
    def _coefficient_attr(self) -> str: ...

    def _port_coefficient_attr(self, port: str | int) -> str:
        """Coefficient attribute name for a port, e.g. 'efficiency2' / 'rate0'."""
        return f"{self._coefficient_attr}{self._port_suffix(port)}"

    @staticmethod
    def _delay_positions(
        weights: np.ndarray, delay: int, is_cyclic: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute source positions from a numpy weight array.

        Times are sums of floats, so two times closer than 0.1% of the delay,
        and at most half the shortest snapshot, count as equal.
        """
        n = len(weights)

        tau = np.concatenate(([0.0], np.cumsum(weights[:-1])))
        tol = min(1e-3 * delay, weights[weights > 0].min(initial=np.inf) / 2)
        src_time = tau - delay + tol

        if is_cyclic:
            total = float(weights.sum())
            if total <= 0:
                msg = (
                    "Cyclic weighted delay requires a positive total "
                    "snapshot weighting over the optimized snapshots."
                )
                raise ValueError(msg)
            src_time = np.mod(src_time, total)
            valid = np.ones(n, dtype=bool)
        else:
            valid = src_time >= 0

        src = np.searchsorted(tau, src_time, side="right") - 1
        src = np.clip(src, 0, n - 1).astype(int)

        if np.any((src_time - tau[src])[valid] > 2 * tol):
            logger.warning(
                "Delay %g does not align exactly with snapshot weighting "
                "boundaries and will be rounded to the nearest snapshot "
                "boundary.",
                delay,
            )

        return src, valid

    @staticmethod
    def get_delay_source_indexer(
        snapshots: pd.Index,
        weightings: pd.Series | np.ndarray,
        delay: int,
        is_cyclic: bool,
        periods: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get per-snapshot source positions for component delays.

        Delay is interpreted in elapsed time units. For each target snapshot
        `t`, the source is the latest snapshot `s` such that
        `tau[s] <= tau[t] - delay`, where `tau` are cumulative weighting
        starts and times closer than 0.1% of the delay count as equal. In
        cyclic mode, source times wrap around the horizon. In
        non-cyclic mode, targets without a valid source are marked invalid.

        Delays are applied independently per investment period, since investment
        periods are not temporally adjacent. The periods are taken from
        `periods` if given, and otherwise from a `snapshots` MultiIndex.

        Parameters
        ----------
        snapshots : pd.Index
            Snapshot index of the optimization horizon.
        weightings : pd.Series or np.ndarray
            Generator snapshot weightings (`n.snapshot_weightings.generators`),
            defining the duration of each snapshot in time units. A `Series` is
            aligned to `snapshots`; an array is taken in order.
        delay : int
            Delivery delay in the same time units as `weightings`.
        is_cyclic : bool
            If True, delayed times wrap around the horizon. If False,
            snapshots without a valid source are marked invalid.
        periods : np.ndarray, optional
            Investment period of each snapshot, for horizons whose `snapshots`
            do not carry them. Snapshots of a period must be contiguous.

        Returns
        -------
        src_positions : np.ndarray of int
            Index position of the source snapshot for each target snapshot.
        valid : np.ndarray of bool
            False for target snapshots that have no valid source
            (non-cyclic mode only).

        Examples
        --------
        >>> snapshots = pd.RangeIndex(6)
        >>> weightings = pd.Series(1.0, index=snapshots)
        >>> from pypsa.components import Links
        >>> src, valid = Links.get_delay_source_indexer(snapshots, weightings, delay=2, is_cyclic=True)
        >>> src
        array([4, 5, 0, 1, 2, 3])
        >>> valid
        array([ True,  True,  True,  True,  True,  True])
        >>> src, valid = Links.get_delay_source_indexer(snapshots, weightings, delay=2, is_cyclic=False)
        >>> src
        array([0, 0, 0, 1, 2, 3])
        >>> valid
        array([False, False,  True,  True,  True,  True])

        """
        n_snapshots = len(snapshots)
        if n_snapshots == 0:
            return np.array([], dtype=int), np.array([], dtype=bool)
        if delay <= 0:
            return np.arange(n_snapshots, dtype=int), np.ones(n_snapshots, dtype=bool)

        if isinstance(weightings, pd.Series):
            weightings = weightings.reindex(snapshots)
        w = np.asarray(weightings, dtype=float)

        if periods is None and isinstance(snapshots, pd.MultiIndex):
            periods = snapshots.get_level_values("period").to_numpy()
        if periods is None:
            return _Multiport._delay_positions(w, delay, is_cyclic)

        breaks = np.flatnonzero(periods[1:] != periods[:-1]) + 1
        src = np.empty(n_snapshots, dtype=int)
        valid = np.empty(n_snapshots, dtype=bool)
        for block in np.split(np.arange(n_snapshots), breaks):
            p_src, p_valid = _Multiport._delay_positions(w[block], delay, is_cyclic)
            src[block] = p_src + block[0]
            valid[block] = p_valid
        return src, valid
