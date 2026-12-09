# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Retrieve PyPSA example networks."""

from __future__ import annotations

import logging
import os
import shutil
import warnings
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen, urlretrieve

from platformdirs import user_cache_dir

from pypsa._options import options
from pypsa.networks import Network
from pypsa.version import __version_base__

logger = logging.getLogger(__name__)

_EXAMPLES_BASE_URL = "https://data.pypsa.org/networks/examples"


def _check_url_availability(url: str) -> bool:
    """Check if a URL is available by making a HEAD request."""
    if not url.startswith(("http://", "https://")):
        return False
    try:
        with urlopen(url) as response:  # noqa: S310
            return response.status == 200
    except (HTTPError, URLError, OSError):
        return False


def _cache_root() -> Path:
    """Return the cache root for example networks."""
    return Path(user_cache_dir("pypsa")) / "examples"


def _load_example(name: str) -> Network:
    url = f"{_EXAMPLES_BASE_URL}/v{__version_base__}/{name}.nc"
    fallback_url = f"{_EXAMPLES_BASE_URL}/latest/{name}.nc"
    cache = _cache_root() / f"v{__version_base__}" / f"{name}.nc"

    if not cache.exists():
        if not options.get_option("general.allow_network_requests"):
            msg = (
                f"Network requests are disabled. Enable "
                f"`pypsa.options.general.allow_network_requests` or manually "
                f"place the example file at {cache}."
            )
            raise ValueError(msg)
        cache.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s to %s", url, cache)
        partial = cache.with_suffix(f".{os.getpid()}.part")
        try:
            urlretrieve(url, partial)  # noqa: S310
        except HTTPError as err:
            if err.code != 404:
                raise
            logger.warning("404 at %s; using %s", url, fallback_url)
            urlretrieve(fallback_url, partial)  # noqa: S310
        partial.replace(cache)

    # Suppress warning which occurs due to numpy version mismatch
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="numpy.ndarray size changed, may indicate binary incompatibility",
            category=RuntimeWarning,
        )
        return Network(str(cache))


def clear_cache() -> None:
    """Delete the local cache of example networks."""
    cache = _cache_root()
    if cache.exists():
        shutil.rmtree(cache)


def ac_dc_meshed() -> Network:
    """Load the meshed AC-DC example network.

    <!-- md:badge-version v0.18.0 -->

    Returns
    -------
    pypsa.Network
        AC-DC meshed network.

    Examples
    --------
    >>> n = pypsa.examples.ac_dc_meshed()
    >>> n
    PyPSA Network 'AC-DC-Meshed'
    ----------------------------
    Components:
     - Bus: 9
     - Carrier: 6
     - Generator: 6
     - GlobalConstraint: 1
     - Line: 7
     - Link: 4
     - Load: 6
    Snapshots: 10

    """
    return _load_example("ac_dc_meshed")


def storage_hvdc() -> Network:
    """Load the storage network example of PyPSA.

    <!-- md:badge-version v0.18.0 -->

    Returns
    -------
    pypsa.Network
        Storage network example network.

    Examples
    --------
    >>> n = pypsa.examples.storage_hvdc()
    >>> n
    PyPSA Network 'Storage-HVDC'
    ----------------------------
    Components:
     - Bus: 6
     - Carrier: 3
     - Generator: 12
     - GlobalConstraint: 1
     - Line: 6
     - Link: 2
     - Load: 6
     - StorageUnit: 6
    Snapshots: 12

    """
    return _load_example("storage_hvdc")


def scigrid_de() -> Network:
    """Load the SciGrid network example of PyPSA.

    <!-- md:badge-version v0.18.0 --> | <!-- md:badge-example scigrid-lopf-then-pf.ipynb -->

    Returns
    -------
    pypsa.Network
        SciGrid network example network.

    Examples
    --------
    >>> n = pypsa.examples.scigrid_de()
    >>> n
    PyPSA Network 'SciGrid-DE'
    --------------------------
    Components:
     - Bus: 585
     - Carrier: 16
     - Generator: 1423
     - Line: 852
     - Load: 489
     - StorageUnit: 38
     - Transformer: 96
    Snapshots: 24

    """
    return _load_example("scigrid_de")


def model_energy() -> Network:
    """Load the single-node capacity expansion model in style of model.energy.

    <!-- md:badge-version v0.34.1 -->

    Check out the [model.energy website](https://model.energy/) for more information.


    Returns
    -------
    pypsa.Network
        Single-node capacity expansion model in style of model.energy.

    Examples
    --------
    >>> n = pypsa.examples.model_energy()
    >>> n
    PyPSA Network 'Model-Energy'
    ----------------------------
    Components:
     - Bus: 2
     - Carrier: 9
     - Generator: 3
     - Link: 2
     - Load: 1
     - StorageUnit: 1
     - Store: 1
    Snapshots: 2920

    References
    ----------
    [^1]: See https://model.energy/

    """
    return _load_example("model_energy")


def stochastic_network() -> Network:
    """Load the stochastic network example.

    <!-- md:badge-version v1.0.0 --> | <!-- md:guide-badge optimization/stochastic.md -->

    Returns
    -------
    pypsa.Network
        Stochastic network example network.

    Examples
    --------
    >>> n = pypsa.examples.stochastic_network()
    >>> n
    Stochastic PyPSA Network 'Stochastic-Network'
    ---------------------------------------------
    Components:
     - Bus: 3
     - Carrier: 18
     - Generator: 12
     - Load: 3
    Snapshots: 2920
    Scenarios: 3

    """
    return _load_example("stochastic_network")


def carbon_management() -> Network:
    """Load the carbon management network example of PyPSA.

    <!-- md:badge-version v1.0.0 -->

    The Carbon Management Network has 20 days of data on the hybrid case from a
    recently published paper on carbon management based on PyPSA-Eur. It is
    sector-coupled and currently the most complex example network within PyPSA,
    making it ideal for exploring the plotting and statistical functionality.

    References
    ----------
    [^1]: Hofmann, F., Tries, C., Neumann, F. et al. H2 and CO2 network strategies for
    the European energy system. Nat Energy 10, 715–724 (2025).
    https://doi.org/10.1038/s41560-025-01752-6

    Examples
    --------
    >>> n = pypsa.examples.carbon_management()
    >>> n
    PyPSA Network 'Hybrid Scenario from https://www.nature.com/articles/s41560-025-01752-6'
    ---------------------------------------------------------------------------------------
    Components:
     - Bus: 2164
     - Carrier: 89
     - Generator: 1489
     - GlobalConstraint: 4
     - Line: 157
     - Link: 6830
     - Load: 1357
     - StorageUnit: 106
     - Store: 1263
    Snapshots: 168
    <BLANKLINE>

    """
    return _load_example("carbon_management")


def british_isles_grid() -> Network:
    """Load the high-voltage grid of Great Britain and Ireland from PyPSA-Eur.

    <!-- md:badge-version v1.5.0 -->

    The network covers the transmission grid of Great Britain and Ireland from
    OpenStreetMap with its original voltage levels (220, 275 and 400 kV) and
    transformers, and the power plant fleet of 2024 with storage and hydro. It
    spans four windy days of storms Isha and Jocelyn from 21 January 2024 in
    hourly resolution. It is electricity-only, without capacity expansion, and has
    load shedding at 3000 €/MWh at every bus. Its optimisation results in nodal
    prices that differ strongly between the north and south of Great Britain, as
    grid bottlenecks limit the transport of wind power from Scotland.

    ![British Isles grid](../../assets/images/british_isles_grid.png)

    Returns
    -------
    pypsa.Network
        High-voltage grid of Great Britain and Ireland.

    Examples
    --------
    >>> n = pypsa.examples.british_isles_grid()
    >>> n
    PyPSA Network 'British-Isles-Grid'
    ----------------------------------
    Components:
     - Bus: 467
     - Carrier: 20
     - Generator: 1711
     - Line: 578
     - Link: 5
     - Load: 463
     - Shape: 4
     - StorageUnit: 165
     - Transformer: 74
    Snapshots: 96
    <BLANKLINE>

    References
    ----------
    [^1]: Hörsch, J., Hofmann, F., Schlachtberger, D., Brown, T. PyPSA-Eur: An open
    optimisation model of the European transmission system. Energy Strategy Reviews
    22, 207–215 (2018). https://doi.org/10.1016/j.esr.2018.08.012

    """
    return _load_example("british_isles_grid")


def europe_bidding_zones() -> Network:
    """Load the European power system at bidding-zone resolution from PyPSA-Eur.

    <!-- md:badge-version v1.5.0 -->

    The network covers the European bidding zones connected by the net transfer
    capacities of the TYNDP 2024 reference grid, and the power plant fleet of 2024
    with storage and hydro. It spans two weeks of the Dunkelflaute from 6 to 19
    November 2024 in hourly resolution, with marginal costs from the fuel and
    CO₂ prices of that period. It is electricity-only, without capacity
    expansion, and has load shedding at 3000 €/MWh at every bus.

    ![Europe bidding zones](../../assets/images/europe_bidding_zones.png)

    Returns
    -------
    pypsa.Network
        European electricity system at bidding-zone resolution.

    Examples
    --------
    >>> n = pypsa.examples.europe_bidding_zones()
    >>> n
    PyPSA Network 'Europe-Bidding-Zones'
    ------------------------------------
    Components:
     - Bus: 52
     - Carrier: 21
     - Generator: 430
     - Link: 213
     - Load: 47
     - Shape: 59
     - StorageUnit: 110
    Snapshots: 336
    <BLANKLINE>

    References
    ----------
    [^1]: Hörsch, J., Hofmann, F., Schlachtberger, D., Brown, T. PyPSA-Eur: An open
    optimisation model of the European transmission system. Energy Strategy Reviews
    22, 207–215 (2018). https://doi.org/10.1016/j.esr.2018.08.012

    """
    return _load_example("europe_bidding_zones")
