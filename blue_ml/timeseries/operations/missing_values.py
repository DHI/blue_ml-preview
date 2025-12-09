"""Missing value handling for Timeseries.

This module handles all missing value operations including filling, dropping, and gap detection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Tuple, Union

import pandas as pd
from darts.utils.missing_values import fill_missing_values  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from blue_ml.timeseries.timeseries import Timeseries


class MissingValueHandler:
    """Handles missing value operations for Timeseries.

    Responsibility: Fill, drop, and detect missing values in timeseries data.
    """

    @staticmethod
    def fill_missing_values(
        ts: Timeseries,
        fill: Union[str, float] = "auto",
        **interpolate_kwargs,
    ) -> Timeseries:
        """Fill missing values in the timeseries.

        Wraps the `darts.utils.missing_values.fill_missing_values` method.

        Parameters
        ----------
        ts : Timeseries
            Timeseries to fill
        fill : str or float, default="auto"
            The value used to replace the missing values.
            If set to 'auto', will auto-fill missing values using pandas interpolation.
        **interpolate_kwargs
            Keyword arguments for pandas.DataFrame.interpolate()

        Returns
        -------
        Timeseries
            A new Timeseries with missing values filled
        """
        from blue_ml.timeseries.timeseries import Timeseries

        features_as_darts_ts = ts.features.to_darts()
        targets_as_darts_ts = ts.targets.to_darts()
        darts_ts = features_as_darts_ts.concatenate(
            targets_as_darts_ts, axis="component"
        )

        filled_darts = fill_missing_values(darts_ts, fill=fill, **interpolate_kwargs)

        return Timeseries.from_darts(
            filled_darts,
            feature_names=ts.features.names,
            target_names=ts.targets.names,
            attrs=ts.attrs,
        )

    @staticmethod
    def dropna(
        ts: Timeseries,
        how: Literal["any", "all"] = "any",
        thresh: Union[int, None] = None,
    ) -> Timeseries:
        """Drop missing values from timeseries.

        Parameters
        ----------
        ts : Timeseries
            Timeseries to process
        how : {'any', 'all'}, default='any'
            If 'any', drop the row if any of the values is missing.
            If 'all', drop the row if all of the values are missing.
        thresh : int, optional
            Require that many non-NA values

        Returns
        -------
        Timeseries
            A new Timeseries with missing values dropped
        """
        from blue_ml.timeseries.timeseries import Timeseries

        ts_copy = ts.copy()
        ds_without_na = ts_copy.as_xarray().dropna(dim="time", how=how, thresh=thresh)
        return Timeseries(
            data=ds_without_na,
            features=ts.features.names,
            targets=ts.targets.names,
            item_attrs=ts.attrs,
        )

    @staticmethod
    def detect_gaps(
        ts: Timeseries, mode: str = "all"
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Detect gaps in features and targets.

        Parameters
        ----------
        ts : Timeseries
            Timeseries to analyze
        mode : str, default="all"
            Mode for gap detection

        Returns
        -------
        tuple of pd.DataFrame
            (features_gaps, targets_gaps)
        """
        features_gaps = ts.features.gaps(mode)
        targets_gaps = ts.targets.gaps(mode)
        return features_gaps, targets_gaps
