"""Factory for creating Timeseries objects.

This module provides factory methods for creating Timeseries from various data sources.
"""
from __future__ import annotations

from typing import Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd
import xarray as xr
from darts.timeseries import TimeSeries as DartsTimeSeries  # type: ignore[import-untyped]


class TimeseriesFactory:
    """Factory for creating Timeseries objects from various sources.
    
    Responsibility: Construct Timeseries objects from different data formats and sources.
    """

    @staticmethod
    def from_dataframe(
        df: pd.DataFrame,
        target_names: Union[str, List[str]],
        attrs: Optional[Dict] = None,
    ):
        """Create Timeseries from pandas DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with time index and feature/target columns
        target_names : str or list of str
            Names of target columns
        attrs : dict, optional
            Attributes for the items

        Returns
        -------
        Timeseries
            New Timeseries object
        """
        from blue_ml.timeseries.timeseries import Timeseries

        return Timeseries.from_index_and_values(
            values=df.values,
            index=df.index,
            target_names=target_names,
            column_names=df.columns.to_list(),
            attrs=attrs,
        )

    @staticmethod
    def from_index_and_values(
        values: np.ndarray,
        index: Union[pd.Index, pd.DatetimeIndex],
        target_names: Union[str, List[str]],
        column_names: List[str],
        attrs: Optional[Dict] = None,
    ):
        """Create Timeseries from array values and index.

        Parameters
        ----------
        values : np.ndarray
            2D array of values with shape (time, columns)
        index : pd.Index or pd.DatetimeIndex
            Time index for the data
        target_names : str or list of str
            Names of target variables (must be in column_names)
        column_names : list of str
            Names for all columns in values array
        attrs : dict, optional
            Attributes for the items

        Returns
        -------
        Timeseries
            New Timeseries object

        Raises
        ------
        ValueError
            If target_names is not a string or list of strings
        """
        from blue_ml.timeseries.timeseries import Timeseries

        if isinstance(target_names, str):
            target_names = [target_names]
        if not all([isinstance(s, str) for s in target_names]):
            raise ValueError(
                "'target_names' should be passed as a string or list of strings."
            )

        data = xr.DataArray(
            values, coords=[index, column_names], dims=["time", "columns"]
        ).to_dataset("columns")

        feature_names = [name for name in column_names if name not in target_names]

        return Timeseries(
            features=data[feature_names], targets=data[target_names], item_attrs=attrs
        )

    @staticmethod
    def from_dataset(
        ds: xr.Dataset,
        force_unspecified: Literal["target", "feature"] = "feature",
        drop_tags: bool = True,
    ):
        """Convert xarray.Dataset to Timeseries.

        Will infer target/feature from tags as a _vartype attribute.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset to convert
        force_unspecified : {'target', 'feature'}, default='feature'
            How to classify variables without _vartype attribute
        drop_tags : bool, default=True
            Whether to drop _vartype tags after reading

        Returns
        -------
        Timeseries
            Timeseries object
        """
        from blue_ml.timeseries.timeseries import Timeseries, _parse_item_class
        from blue_ml.timeseries.timeseries_item import ItemClass

        def classify_item_names(which: ItemClass):
            all_names = ds.data_vars
            item_class = which.name.lower()
            names_of_matching_class = [
                name
                for name in all_names
                if ds[name].attrs.get("_vartype") == item_class
            ]
            matching_names = []
            for name in names_of_matching_class:
                if drop_tags:
                    ds[name].attrs.pop("_vartype")
                matching_names.append(name)

            other_names = list(set(all_names).difference(matching_names))

            return matching_names, other_names

        target_names, non_target_names = classify_item_names(ItemClass.TARGET)
        feature_names, non_feature_names = classify_item_names(ItemClass.FEATURE)

        parsed_force_unspecified = _parse_item_class(force_unspecified)
        unspecified_names = list(
            set(non_target_names).symmetric_difference(non_feature_names)
        )
        if parsed_force_unspecified == ItemClass.FEATURE:
            feature_names += unspecified_names
        elif parsed_force_unspecified == ItemClass.TARGET:
            target_names += unspecified_names

        return Timeseries(features=ds[feature_names], targets=ds[target_names])

    @staticmethod
    def from_darts(
        ts: DartsTimeSeries,
        feature_names: List[str],
        target_names: List[str],
        attrs: Optional[Dict] = None,
    ):
        """Create Timeseries from Darts TimeSeries.

        Parameters
        ----------
        ts : DartsTimeSeries
            Darts TimeSeries object
        feature_names : list of str
            Names of feature variables
        target_names : list of str
            Names of target variables
        attrs : dict, optional
            Attributes for the items

        Returns
        -------
        Timeseries
            New Timeseries object
        """
        from blue_ml.timeseries.timeseries import Timeseries

        ds = ts._xa.to_dataset("component").isel({"sample": 0})
        return Timeseries(
            features=ds[feature_names], targets=ds[target_names], item_attrs=attrs
        )

    @staticmethod
    def for_training(
        features: pd.DataFrame,
        targets: pd.DataFrame,
        attrs: Optional[Dict] = None,
    ):
        """Create Timeseries for model training (with both features and targets).

        Parameters
        ----------
        features : pd.DataFrame
            Feature data
        targets : pd.DataFrame
            Target data
        attrs : dict, optional
            Attributes for the items

        Returns
        -------
        Timeseries
            Timeseries configured for training
        """
        from blue_ml.timeseries.timeseries import Timeseries

        return Timeseries(features=features, targets=targets, item_attrs=attrs)

    @staticmethod
    def for_prediction(
        features: pd.DataFrame,
        attrs: Optional[Dict] = None,
    ):
        """Create Timeseries for prediction (features only, empty targets).

        Parameters
        ----------
        features : pd.DataFrame
            Feature data
        attrs : dict, optional
            Attributes for the items

        Returns
        -------
        Timeseries
            Timeseries configured for prediction
        """
        from blue_ml.timeseries.timeseries import Timeseries

        # Create empty targets DataFrame with same index
        empty_targets = pd.DataFrame(index=features.index)

        return Timeseries(features=features, targets=empty_targets, item_attrs=attrs)
