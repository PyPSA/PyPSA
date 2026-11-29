# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Statistics Accessor."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

from pypsa.common import deprecated_kwargs
from pypsa.plot.statistics.base import UNSET
from pypsa.plot.statistics.charts import (
    CHART_TYPES,
    ChartGenerator,
    _get_periods,
    _stats_function_params,
    adjust_collection_bar_defaults,
    prepare_bar_data,
)
from pypsa.plot.statistics.maps import MapPlotGenerator
from pypsa.plot.statistics.schema import (
    apply_parameter_schema,
    get_relevant_plot_values,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import seaborn as sns
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure, SubFigure

    from pypsa.networks import Network


class _StatisticPlotterBase:
    """Base class with shared logic for statistic plotters."""

    _bound_method: Callable
    _n: Network

    def _prepare_chart_data(
        self,
        chart_type: str,
        plot_kwargs: dict[str, Any],
        stats_kwargs: dict[str, Any],
        extra_kwargs: dict[str, Any],
    ) -> tuple[ChartGenerator, dict[str, Any], pd.DataFrame | pd.Series]:
        """Prepare data and parameters for chart plotting.

        This method contains the shared logic between StatisticPlotter and
        StatisticInteractivePlotter to avoid code duplication.

        Parameters
        ----------
        chart_type : str
            Type of chart being created (e.g., "bar", "line", "area").
        plot_kwargs : dict[str, Any]
            Plotting keyword arguments.
        stats_kwargs : dict[str, Any]
            Statistics function keyword arguments.
        extra_kwargs : dict[str, Any]
            Additional keyword arguments from the caller.

        Returns
        -------
        tuple[ChartGenerator, dict[str, Any], pd.DataFrame | pd.Series]
            Plotter instance, processed plot_kwargs, and prepared data.

        Raises
        ------
        ValueError
            If reserved kwargs are passed or if data is empty.

        """
        # Validate reserved kwargs
        reserved = ("groupby", "groupby_time", "aggregate_across_components")
        if any(key in extra_kwargs for key in reserved):
            names = ", ".join(repr(k) for k in reserved)
            msg = f"{names} can not be set; they are derived from the plot kwargs."
            raise ValueError(msg)

        plotter = ChartGenerator(self._n)
        stats_name = self._bound_method.__name__

        # Route statistics-function kwargs out of the plotting backend kwargs
        stats_params = _stats_function_params(self._n, stats_name)
        for key in list(extra_kwargs):
            if key in stats_params:
                stats_kwargs[key] = extra_kwargs.pop(key)

        # Create context for schema application
        periods = _get_periods(self._n)
        has_scenarios = self._n.has_scenarios

        context = {
            "index_names": self._n._index_names,
            "period_name": (periods.name or "period") if periods is not None else None,
            "has_scenarios": has_scenarios,
        }

        # Apply schema to plotting kwargs
        plot_kwargs = apply_parameter_schema(
            stats_name, chart_type, plot_kwargs, context
        )

        # Forward requested filter values as facet order so empty facets stay
        # visible instead of being silently dropped. Carrier dimensions are
        # relabeled to their nice names to match the plotted data.
        carrier_labels: dict | None = None
        for axis, order_key in (("facet_col", "col_order"), ("facet_row", "row_order")):
            facet_val = plot_kwargs.get(axis)
            requested = stats_kwargs.get(facet_val) if facet_val else None
            if plot_kwargs.get(order_key) is not None or not isinstance(
                requested, (list, tuple)
            ):
                continue
            if facet_val in ("carrier", "bus_carrier"):
                if carrier_labels is None:
                    carrier_labels = plotter.get_carrier_labels(
                        nice_names=plot_kwargs.get("nice_names", True)
                    )
                plot_kwargs[order_key] = [carrier_labels.get(v, v) for v in requested]
            else:
                plot_kwargs[order_key] = list(requested)

        # Use helper for filtering
        relevant_plot_kwargs = get_relevant_plot_values(plot_kwargs, context)
        # Derive base statistics kwargs
        base_stats_kwargs = plotter.derive_statistic_parameters(
            *relevant_plot_kwargs,
            method_name=stats_name,
            chart_type=chart_type,
        )

        # Add provided kwargs
        stats_kwargs.update(base_stats_kwargs)

        # Apply schema to statistics kwargs
        stats_kwargs = apply_parameter_schema(stats_name, chart_type, stats_kwargs)

        # Get statistics data
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*Passing `aggregate_across_components` was deprecated.*",
                category=DeprecationWarning,
            )
            data = self._bound_method(**stats_kwargs)

        data = prepare_bar_data(self._n, chart_type, data)

        if data.empty:
            msg = (
                f"The statistics function '{stats_name}' returned an empty DataFrame. "
            )
            raise ValueError(msg)

        return plotter, plot_kwargs, data


class StatisticPlotter(_StatisticPlotterBase):
    """Create plots based on output of statistics functions.

    Passed arguments and the specified statistics function are stored and called
    later when the plot is created, depending on the plot type. Also some checks
    are performed to validated the arguments.
    """

    def __init__(self, bound_method: Callable, n: Network) -> None:
        """Initialize the statistic handler.

        Parameters
        ----------
        bound_method : Callable
            The bound method/ underlying statistic function to call.
        n : Network
            The network object to use for the statistic calculation.

        """
        self._bound_method = bound_method
        self._n = n

    def __call__(
        self, kind: str | None = UNSET
    ) -> (
        tuple[Figure, Axes | np.ndarray, sns.FacetGrid]
        | tuple[Figure | SubFigure | Any, Axes | Any]
    ):
        """Create simple visualization of the statistic.

        This function builds up on any statistics function and allows for a simple
        exploration without any further arguments. If a fine grained control is
        needed, the plot functions should be used directly (e.g. `.plot.bar()` instead
        of `.plot(kind="bar")`).

        Parameters
        ----------
        kind : str, optional
            Type of chart ("bar", "line", "area", "map"). If not provided, the
            default per statistics function, defined in the schema, is used.

        Returns
        -------
        tuple[Figure | SubFigure | Any, Axes | Any]
            The figure and axes of the plot.

        Examples
        --------
        >>> fig, ax, g = n.statistics.installed_capacity.plot(kind="bar") # doctest: +ELLIPSIS

        """
        # Get the correct plot function
        if kind is not UNSET and kind not in CHART_TYPES + ["map"]:
            msg = f"Unknown plot type '{kind}'."
            raise ValueError(msg)
        # Apply schema to kind kwarg
        stats_name = self._bound_method.__name__
        kind_ = apply_parameter_schema(stats_name, "plot", {"kind": kind})["kind"]
        plot_func = getattr(self, kind_)
        return plot_func()

    def area(self, **kwargs: Any) -> tuple[Figure, Axes | np.ndarray, sns.FacetGrid]:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticPlotter.chart] for parameters."""
        return self.chart(chart_type="area", **kwargs)

    def bar(self, **kwargs: Any) -> tuple[Figure, Axes | np.ndarray, sns.FacetGrid]:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticPlotter.chart] for parameters."""
        return self.chart(chart_type="bar", **kwargs)

    def scatter(self, **kwargs: Any) -> tuple[Figure, Axes | np.ndarray, sns.FacetGrid]:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticPlotter.chart] for parameters."""
        return self.chart(chart_type="scatter", **kwargs)

    def line(self, **kwargs: Any) -> tuple[Figure, Axes | np.ndarray, sns.FacetGrid]:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticPlotter.chart] for parameters."""
        return self.chart(chart_type="line", **kwargs)

    def box(self, **kwargs: Any) -> tuple[Figure, Axes | np.ndarray, sns.FacetGrid]:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticPlotter.chart] for parameters."""
        return self.chart(chart_type="box", **kwargs)

    def violin(self, **kwargs: Any) -> tuple[Figure, Axes | np.ndarray, sns.FacetGrid]:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticPlotter.chart] for parameters."""
        return self.chart(chart_type="violin", **kwargs)

    def histogram(
        self, **kwargs: Any
    ) -> tuple[Figure, Axes | np.ndarray, sns.FacetGrid]:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticPlotter.chart] for parameters."""
        return self.chart(chart_type="histogram", **kwargs)

    def chart(  # noqa: D417
        self,
        chart_type: str,
        x: str | None = UNSET,
        y: str | None = UNSET,
        color: str | None = UNSET,
        facet_col: str | None = None,
        facet_row: str | None = None,
        stacked: bool = True,
        query: str | None = None,
        nice_names: bool = True,
        carrier: Sequence[str] | str | None = None,
        bus_carrier: Sequence[str] | str | None = None,
        storage: bool | None = UNSET,
        sharex: bool | None = None,
        sharey: bool | None = None,
        height: float | None = UNSET,
        aspect: float | None = UNSET,
        row_order: Sequence[str] | None = None,
        col_order: Sequence[str] | None = None,
        col_wrap: int | None = None,
        hue_order: Sequence[str] | None = None,
        hue_kws: dict[str, Any] | None = None,
        despine: bool = True,
        margin_titles: bool = False,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        subplot_kws: dict[str, Any] | None = None,
        gridspec_kws: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[Figure, Axes | np.ndarray, sns.FacetGrid]:
        """Plot statistics as chart plot.

        This function builds up on any statistics function and creates a chart plot
        based on it's output. Seaborn is used to create the plot.

        Parameters
        ----------
        x : str, default: None
            Data to show on x-axis. E.g. "carrier". Default depends on underlying
            statistics function.
        y : str, default: "value"
            Data to show on y-axis. E.g. "value".
        color : str | None, default: "carrier"
            Data to show as color. Pass None to disable color mapping.
        facet_col : str | None, default: None
            Whether to create subplots with conditional subsets of the data. See
            `seaborn.objects.Plot.facet` for more information.
        facet_row : str | None, default: None
            Whether to create subplots with conditional subsets of the data. See
            `seaborn.objects.Plot.facet` for more information.
        stacked : bool, default: False
            Whether to stack the bars. See `seaborn.objects.Stack` for more
        query : str | None, default: None
            Pandas query string to filter the data before plotting. E.g. "value > 0".
        nice_names : bool, default: True
            Whether to use nice names for components, as defined in
            `c.static.nice_names.`
        carrier: Sequence[str] | str | None, default: None
            Filter by carrier of components. If specified, only considers assets with
            the given carrier(s). More information can be found in the
            documentation of the statistics functions.
        bus_carrier: Sequence[str] | str | None, default: None
            Filter by carrier of connected buses. If specified, only considers assets
            connected to buses with the given carrier(s). More information can be found
            in the documentation of the statistics functions.
        storage: bool | None, default: None
            Whether to include storage components in the statistics. Can only be used
            when chosen statistics function supports it (e.g. `optimal_capacity`,
            `installed_capacity`). Default is False for those functions.
        sharex : bool | None, default: None
            Whether to share x axes across all facets. If None, will be True when x is "value".
        sharey : bool | None, default: None
            Whether to share y axes across all facets. If None, will be True when y is "value".
        height : float, default: 3
            Height (in inches) of each facet.
        aspect : float, default: 2
            Aspect ratio of each facet, so that aspect * height gives the width.
        row_order : Sequence[str] | None, default: None
            Order to organize the rows of the grid. If None, the order is determined by
            the data.
        col_order : Sequence[str] | None, default: None
            Order to organize the columns of the grid. If None, the order is determined by
            the data.
        col_wrap : int | None, default: None
            Wrap the column facets at this width so they span multiple rows.
            Incompatible with `facet_row`.
        hue_order : Sequence[str] | None, default: None
            Order for the levels of the hue variable. If None, the order is determined by
            the data.
        hue_kws : dict[str, Any] | None, default: None
            Other keyword arguments to be passed to the function that maps the hue semantic.
        despine : bool, default: True
            Remove the top and right spines from the plots.
        margin_titles : bool, default: False
            Whether to place the row/column titles in the margins, rather than centered
            over the grid.
        xlim : tuple[float, float] | None, default: None
            Limits for the x axis. If None, uses the default xlim.
        ylim : tuple[float, float] | None, default: None
            Limits for the y axis. If None, uses the default ylim.
        subplot_kws : dict[str, Any] | None, default: None
            Dictionary of keyword arguments for the subplots. Passed to the underlying
            function.
        gridspec_kws : dict[str, Any] | None, default: None
            Dictionary of keyword arguments passed to the gridspec module for creating
            the grid for the figure.
        **kwargs: Any
            Additional keyword arguments for the plot function. These are passed to
            the seaborn plot object (`seaborn.objects.Plot`).

        Returns
        -------
        tuple[Figure, Axes | np.ndarray, sns.FacetGrid]
            The figure, axes and FacetGrid of the plot.

        Examples
        --------
        >>> fig, ax, g = n.statistics.installed_capacity.plot.bar(x="carrier", y="value", color=None) # doctest: +ELLIPSIS

        """
        color, stacked, hue_order = adjust_collection_bar_defaults(
            self._n, chart_type, color, stacked, hue_order
        )

        plot_kwargs = {
            "x": x,
            "y": y,
            "color": color,
            "facet_col": facet_col,
            "facet_row": facet_row,
            "stacked": stacked,
            "query": query,
            "nice_names": nice_names,
            "sharex": sharex,
            "sharey": sharey,
            "height": height,
            "aspect": aspect,
            "row_order": row_order,
            "col_order": col_order,
            "col_wrap": col_wrap,
            "hue_order": hue_order,
            "hue_kws": hue_kws,
            "despine": despine,
            "margin_titles": margin_titles,
            "xlim": xlim,
            "ylim": ylim,
            "subplot_kws": subplot_kws,
            "gridspec_kws": gridspec_kws,
        }
        stats_kwargs = {
            "carrier": carrier,
            "bus_carrier": bus_carrier,
            "storage": storage,
            "nice_names": nice_names,
        }

        plotter, plot_kwargs, data = self._prepare_chart_data(
            chart_type, plot_kwargs, stats_kwargs, kwargs
        )

        return plotter.plot(data, chart_type, **plot_kwargs, **kwargs)  # type: ignore

    @deprecated_kwargs(
        deprecated_in="1.0",
        removed_in="2.0",
        bus_sizes="bus_size",
        bus_colors="bus_color",
        bus_split_circles="bus_split_circle",
        branch_colors="branch_color",
        branch_widths="branch_width",
        arrow_colors="arrow_color",
        geomap_colors="geomap_color",
        line_colors="line_color",
        line_widths="line_width",
        link_colors="link_color",
        link_widths="link_width",
        transformer_colors="transformer_color",
        transformer_widths="transformer_width",
    )
    def map(
        self,
        ax: Axes | None = None,
        projection: Any = None,
        geomap: bool = True,
        geomap_resolution: Literal["10m", "50m", "110m"] = "50m",
        geomap_color: dict | bool | None = None,
        boundaries: tuple[float, float, float, float] | None = None,
        title: str = "",
        bus_carrier: str | None = None,
        carrier: str | None = None,
        transmission_flow: bool | None = UNSET,
        bus_area_fraction: float = 0.02,
        branch_area_fraction: float = 0.02,
        flow_area_fraction: float = 0.02,
        draw_legend_circles: bool = True,
        draw_legend_lines: bool | None = UNSET,
        draw_legend_arrows: bool | None = UNSET,
        draw_legend_patches: bool = True,
        legend_circles_kw: dict | None = None,
        legend_lines_kw: dict | None = None,
        legend_arrows_kw: dict | None = None,
        legend_patches_kw: dict | None = None,
        bus_split_circle: bool | None = UNSET,
        storage: bool | None = UNSET,
        **kwargs: Any,
    ) -> tuple[Figure | SubFigure | Any, Axes | Any]:
        """Plot statistics on a geographic map.

        This function builds upon any statistics function and creates a geographical
        visualization based on its output. It uses the MapPlotGenerator to render the
        network components with sizes and colors based on the statistics results.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axis to plot on. If None, creates a new figure and axis.
        projection : cartopy.crs.Projection, optional
            Map projection to use. If None and geomap is True, uses the network's CRS.
        geomap : bool, default True
            Whether to add geographic features with cartopy.
        geomap_resolution : {'10m', '50m', '110m'}, default '50m'
            Resolution of geographic features.
        geomap_color : dict or bool, optional
            Colors for geographic features. If True, uses defaults. If a dict, keys
            can include 'ocean', 'land', 'border', 'coastline'.
        boundaries : tuple(float, float, float, float), optional
            Plot boundaries as (xmin, xmax, ymin, ymax).
        title : str, default ""
            Plot title.
        bus_carrier : str, optional
            Filter by carrier of connected buses.
        carrier : str, optional
            Filter by carrier of components.
        transmission_flow : bool, optional
            Whether to plot transmission flows. If True, draws flow arrows instead of lines.
        bus_area_fraction : float, default 0.02
            Fraction of plot area to be covered by bus circles.
        branch_area_fraction : float, default 0.02
            Fraction of plot area to be covered by branch lines.
        flow_area_fraction : float, default 0.02
            Fraction of plot area to be covered by flow arrows.
        draw_legend_circles : bool, default True
            Whether to draw a legend for bus sizes.
        draw_legend_lines : bool, optional
            Whether to draw a legend for line widths. Only valid when transmission_flow is False.
        draw_legend_arrows : bool, optional
            Whether to draw a legend for flow arrows. Only valid when transmission_flow is True.
        draw_legend_patches : bool, default True
            Whether to draw a legend for carrier colors.
        legend_circles_kw : dict, optional
            Additional keyword arguments for the circles legend.
        legend_lines_kw : dict, optional
            Additional keyword arguments for the lines legend.
        legend_arrows_kw : dict, optional
            Additional keyword arguments for the arrows legend.
        legend_patches_kw : dict, optional
            Additional keyword arguments for the patches legend.
        bus_split_circle : bool, optional
            Whether to draw half circles for positive/negative values.
        storage : bool, optional
            Whether to show storage capacity in capacity plots. Only valid when
            chosen statistics function supports it (e.g. `optimal_capacity`,
            `installed_capacity`).
        **kwargs :
            Additional keyword arguments passed to the MapPlotGenerator.draw_map method.
            With `groupby` set to a user group with shapes, the shapes of the group
            are filled with the statistic of their group row, and the keyword
            arguments go to `geopandas.GeoDataFrame.plot` instead. The bus,
            branch and legend arguments do not apply then.

        Returns
        -------
        tuple(matplotlib.figure.Figure, matplotlib.axes.Axes)
            The figure and axes of the plot.

        Examples
        --------
        >>> fig, ax = n.statistics.installed_capacity.plot.map(geomap=True, title="Installed Capacity")

        """
        plot_kwargs = {
            "ax": ax,
            "projection": projection,
            "geomap": geomap,
            "geomap_resolution": geomap_resolution,
            "geomap_color": geomap_color,
            "boundaries": boundaries,
            "title": title,
            "bus_carrier": bus_carrier,
            "carrier": carrier,
            "transmission_flow": transmission_flow,
            "bus_area_fraction": bus_area_fraction,
            "branch_area_fraction": branch_area_fraction,
            "flow_area_fraction": flow_area_fraction,
            "draw_legend_circles": draw_legend_circles,
            "draw_legend_lines": draw_legend_lines,
            "draw_legend_arrows": draw_legend_arrows,
            "draw_legend_patches": draw_legend_patches,
            "legend_circles_kw": legend_circles_kw,
            "legend_lines_kw": legend_lines_kw,
            "legend_arrows_kw": legend_arrows_kw,
            "legend_patches_kw": legend_patches_kw,
            "bus_split_circle": bus_split_circle,
        }

        plotter = MapPlotGenerator(self._n)

        # Apply schema to plotting kwargs
        stats_name = self._bound_method.__name__
        plot_kwargs = apply_parameter_schema(stats_name, "map", plot_kwargs)

        # Apply schema to statistics kwargs
        stats_kwargs = apply_parameter_schema(stats_name, "map", {"storage": storage})

        # Note that instead of passing the data to the plotter, we pass the
        # statistics function. This gives the map plotter the ability to
        # determine the data for buses and branches itself.
        return plotter.plot(
            func=self._bound_method, **plot_kwargs, stats_kwargs=stats_kwargs, **kwargs
        )


class StatisticInteractivePlotter(_StatisticPlotterBase):
    """Create interactive plots based on output of statistics functions.

    Passed arguments and the specified statistics function are stored and called
    later when the plot is created, depending on the plot type. Also some checks
    are performed to validate the arguments.
    """

    def __init__(self, bound_method: Callable, n: Network) -> None:
        """Initialize the interactive statistic handler.

        Parameters
        ----------
        bound_method : Callable
            The bound method/ underlying statistic function to call.
        n : Network
            The network object to use for the statistic calculation.

        """
        self._bound_method = bound_method
        self._n = n

    def __call__(
        self, kind: str | None = UNSET
    ) -> tuple[go.Figure, go.Figure | np.ndarray]:
        """Create simple visualization of the statistic.

        This function builds up on any statistics function and allows for a simple
        exploration without any further arguments. If a fine grained control is
        needed, the plot functions should be used directly (e.g. `.plot.bar()` instead
        of `.plot(kind="bar")`).

        Parameters
        ----------
        kind : str, optional
            Type of chart ("bar", "line", "area"). If not provided, the default
            per statistics function, defined in the schema, is used.

        Returns
        -------
        tuple[Figure | SubFigure | Any, Axes | Any]
            The figure and axes of the plot.

        Examples
        --------
        >>> fig = n.statistics.installed_capacity.plot(kind="bar") # doctest: +ELLIPSIS

        """
        # Get the correct plot function
        if kind is not UNSET and kind not in ["bar", "line", "area"]:
            msg = f"Unknown plot type '{kind}'."
            raise ValueError(msg)
        # Apply schema to kind kwarg
        stats_name = self._bound_method.__name__
        kind_ = apply_parameter_schema(stats_name, "plot", {"kind": kind})["kind"]
        plot_func = getattr(self, kind_)
        return plot_func()

    def area(self, **kwargs: Any) -> go.Figure:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticInteractivePlotter.chart] for parameters."""
        return self.chart(chart_type="area", **kwargs)

    def bar(self, **kwargs: Any) -> go.Figure:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticInteractivePlotter.chart] for parameters."""
        return self.chart(chart_type="bar", **kwargs)

    def scatter(self, **kwargs: Any) -> go.Figure:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticInteractivePlotter.chart] for parameters."""
        return self.chart(chart_type="scatter", **kwargs)

    def line(self, **kwargs: Any) -> go.Figure:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticInteractivePlotter.chart] for parameters."""
        return self.chart(chart_type="line", **kwargs)

    def box(self, **kwargs: Any) -> go.Figure:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticInteractivePlotter.chart] for parameters."""
        return self.chart(chart_type="box", **kwargs)

    def violin(self, **kwargs: Any) -> go.Figure:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticInteractivePlotter.chart] for parameters."""
        return self.chart(chart_type="violin", **kwargs)

    def histogram(self, **kwargs: Any) -> go.Figure:
        """See [`chart`][pypsa.plot.statistics.plotter.StatisticInteractivePlotter.chart] for parameters."""
        return self.chart(chart_type="histogram", **kwargs)

    def chart(  # noqa: D417
        self,
        chart_type: str,
        x: str | None = UNSET,
        y: str | None = UNSET,
        color: str | None = UNSET,
        facet_col: str | None = None,
        facet_row: str | None = None,
        stacked: bool = True,
        query: str | None = None,
        nice_names: bool = True,
        carrier: Sequence[str] | str | None = None,
        bus_carrier: Sequence[str] | str | None = None,
        storage: bool | None = UNSET,
        sharex: bool | None = None,
        sharey: bool | None = None,
        height: int = 500,
        width: int = 800,
        row_order: Sequence[str] | None = None,
        col_order: Sequence[str] | None = None,
        color_order: Sequence[str] | None = None,
        color_discrete_map: dict[str, str] | None = None,
        range_x: list[float] | None = None,
        range_y: list[float] | None = None,
        labels: dict[str, str] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> go.Figure:
        """Plot statistics as interactive chart.

        This function builds up on any statistics function and creates an interactive chart
        plot based on its output. Plotly is used to create the plot.

        Parameters
        ----------
        x : str, default: None
            Data to show on x-axis. E.g. "carrier". Default depends on underlying
            statistics function.
        y : str, default: "value"
            Data to show on y-axis. E.g. "value".
        color : str | None, default: "carrier"
            Data to show as color. Pass None to disable color mapping.
        facet_col : str | None, default: None
            Whether to create subplots with conditional subsets of the data.
        facet_row : str | None, default: None
            Whether to create subplots with conditional subsets of the data.
        stacked : bool, default: False
            Whether to stack the bars or areas.
        query : str | None, default: None
            Pandas query string to filter the data before plotting. E.g. "value > 0".
        nice_names : bool, default: True
            Whether to use nice names for components, as defined in
            `c.static.nice_names.`
        carrier: Sequence[str] | str | None, default: None
            Filter by carrier of components. If specified, only considers assets with
            the given carrier(s). More information can be found in the
            documentation of the statistics functions.
        bus_carrier: Sequence[str] | str | None, default: None
            Filter by carrier of connected buses. If specified, only considers assets
            connected to buses with the given carrier(s). More information can be found
            in the documentation of the statistics functions.
        storage: bool | None, default: None
            Whether to include storage components in the statistics. Can only be used
            when chosen statistics function supports it (e.g. `optimal_capacity`,
            `installed_capacity`). Default is False for those functions.
        sharex : bool | None, default: None
            Whether to share x axes across all facets. If None, will be True when x is "value".
        sharey : bool | None, default: None
            Whether to share y axes across all facets. If None, will be True when y is "value".
        height : int, default: 500
            Height of the plot in pixels. Automatically increased when a
            categorical y-axis holds many entries so every bar keeps its label.
        width : int, default: 800
            Width of the plot in pixels.
        row_order : Sequence[str] | None, default: None
            Order to organize the rows of the grid. If None, the order is determined by
            the data.
        col_order : Sequence[str] | None, default: None
            Order to organize the columns of the grid. If None, the order is determined by
            the data.
        color_order : Sequence[str] | None, default: None
            Order for the levels of the color variable. If None, the order is determined by
            the data.
        color_discrete_map : dict[str, str] | None, default: None
            Mapping from discrete values to colors. If None, uses the default carrier colors.
        range_x : list[float] | None, default: None
            Limits for the x axis. If None, uses the default x range.
        range_y : list[float] | None, default: None
            Limits for the y axis. If None, uses the default y range.
        labels : dict[str, str] | None, default: None
            Dictionary of axis labels to override the default labels.
        title : str | None, default: None
            Title of the plot. If None, uses the statistics function name.
        **kwargs: Any
            Additional keyword arguments for the plot function. These are passed to
            the Plotly Express function.

        Returns
        -------
        plotly.graph_objects.Figure
            The interactive Plotly figure.

        Examples
        --------
        >>> fig = n.statistics.installed_capacity.iplot.bar(x="carrier", y="value", color="carrier") # doctest: +ELLIPSIS

        """
        color, stacked, color_order = adjust_collection_bar_defaults(
            self._n, chart_type, color, stacked, color_order
        )

        plot_kwargs = {
            "x": x,
            "y": y,
            "color": color,
            "facet_col": facet_col,
            "facet_row": facet_row,
            "stacked": stacked,
            "query": query,
            "nice_names": nice_names,
            "sharex": sharex,
            "sharey": sharey,
            "height": height,
            "width": width,
            "row_order": row_order,
            "col_order": col_order,
            "color_order": color_order,
            "color_discrete_map": color_discrete_map,
            "range_x": range_x,
            "range_y": range_y,
            "labels": labels,
            "title": title,
        }
        stats_kwargs = {
            "carrier": carrier,
            "bus_carrier": bus_carrier,
            "storage": storage,
            "nice_names": nice_names,
        }

        plotter, plot_kwargs, data = self._prepare_chart_data(
            chart_type, plot_kwargs, stats_kwargs, kwargs
        )

        return plotter.iplot(data, chart_type, **plot_kwargs, **kwargs)  # type: ignore
