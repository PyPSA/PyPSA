# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""MultiPort components module."""

from __future__ import annotations

from abc import abstractmethod

import numpy as np
import pandas as pd

from pypsa.components.components import Components
from pypsa.constants import RE_PORTS_GE_2
from pypsa.elapsed import Elapsed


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

    def get_delay_shares(
        self, snapshots: pd.Index, delay: float, is_cyclic: bool = True
    ) -> pd.DataFrame:
        """Get the snapshots whose energy arrives at each snapshot after a delay.

        The energy that arrives in a snapshot was sent in the same hours,
        `delay` hours earlier. These hours can lie in more than one snapshot.
        The power that arrives is the mean of the powers sent, weighted by the
        share. The `stores` column of `n.snapshot_weightings` gives the hours
        of a snapshot. Each investment period is separate.

        Parameters
        ----------
        snapshots : pd.Index
            Snapshots of the optimization horizon.
        delay : float
            Delay in hours.
        is_cyclic : bool, default True
            Whether the energy sent at the end of the horizon arrives at its
            start. If False, it is lost.

        Returns
        -------
        pd.DataFrame
            One row per pair of snapshots, by position in `snapshots`:
            `target`, `source` and the `share` of the hours of the target.

        Examples
        --------
        >>> n = pypsa.Network(snapshots=range(3))
        >>> n.snapshot_weightings["stores"] = [1, 2, 1]
        >>> n.c.links.get_delay_shares(n.snapshots, delay=1)
           target  source  share
        0       0       2    1.0
        1       1       0    0.5
        2       1       1    0.5
        3       2       1    1.0

        """
        weightings = self.n.snapshot_weightings["stores"].loc[snapshots]
        segment = np.zeros(len(snapshots), dtype=int)
        if isinstance(snapshots, pd.MultiIndex):
            segment = pd.factorize(snapshots.get_level_values(0))[0]
        clock = Elapsed.over(weightings.to_numpy(dtype=float), segment)
        pairs = clock.overlap(delay, cyclic=is_cyclic)
        return pd.DataFrame(
            dict(zip(("target", "source", "share"), pairs, strict=True))
        )
