# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Clustering functionality for PyPSA networks."""

from typing import TYPE_CHECKING

from pypsa.clustering import spatial, temporal
from pypsa.clustering.spatial import SpatialClusteringMixin
from pypsa.clustering.temporal import TemporalClusteringMixin

if TYPE_CHECKING:
    from pypsa import Network


class TemporalClusteringAccessor(TemporalClusteringMixin):
    """Temporal clustering accessor for clustering a network temporally.

    Provides methods to reduce temporal resolution of networks while preserving
    total modeled hours through snapshot weighting adjustments.

    Examples
    --------
    >>> n.cluster.temporal.resample("3h")  # doctest: +SKIP
    >>> n.cluster.temporal.downsample(4)  # doctest: +SKIP
    >>> n.cluster.temporal.segment(100)  # doctest: +SKIP

    """

    def __init__(self, n: "Network") -> None:
        """Initialize the TemporalClusteringAccessor."""
        self._n = n


class SpatialClusteringAccessor(SpatialClusteringMixin):
    """Spatial clustering accessor for clustering a network spatially.

    <!-- md:guide clustering.ipynb -->
    """

    def __init__(self, n: "Network") -> None:
        """Initialize the SpatialClusteringAccessor."""
        self._n = n


class ClusteringAccessor:
    """Clustering accessor for clustering a network spatially and temporally.

    <!-- md:guide clustering.ipynb -->
    """

    def __init__(self, n: "Network") -> None:
        """Initialize the ClusteringAccessor."""
        self._n = n
        self._temporal: TemporalClusteringAccessor | None = None
        self._spatial: SpatialClusteringAccessor | None = None

    @property
    def temporal(self) -> TemporalClusteringAccessor:
        """Access temporal clustering methods.

        Returns
        -------
        TemporalClusteringAccessor
            Accessor for temporal clustering operations.

        Examples
        --------
        >>> n.cluster.temporal.resample("3h")  # doctest: +SKIP
        >>> n.cluster.temporal.downsample(4)  # doctest: +SKIP
        >>> n.cluster.temporal.segment(100)  # doctest: +SKIP

        """
        if self._temporal is None:
            self._temporal = TemporalClusteringAccessor(self._n)
        return self._temporal

    @property
    def spatial(self) -> SpatialClusteringAccessor:
        """Access spatial clustering methods.

        Returns
        -------
        SpatialClusteringAccessor
            Accessor for spatial clustering operations.

        Examples
        --------
        >>> n.cluster.spatial.busmap_by_kmeans(weighting, 50)  # doctest: +SKIP
        >>> n.cluster.spatial.cluster_by_busmap(busmap)  # doctest: +SKIP
        >>> n.cluster.spatial.cluster_by_kmeans(weighting, 50)  # doctest: +SKIP

        """
        if self._spatial is None:
            self._spatial = SpatialClusteringAccessor(self._n)
        return self._spatial

    # --- Deprecated spatial methods (use n.cluster.spatial.* instead) ---


__all__ = ["ClusteringAccessor", "SpatialClusteringAccessor", "spatial", "temporal"]
