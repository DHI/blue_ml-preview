from __future__ import annotations

import os

os.environ["DARTS_CONFIGURE_MATPLOTLIB"] = "0"

import mikeio
import numpy as np
import pandas as pd
import xarray as xr

from collections.abc import Iterable
from typing import Dict, List, Union

from blue_ml.timeseries._mixins import (
    _BaseFunctionsMixin,
    _TSDataFormatMapperMixin,
)
from blue_ml.timeseries.timeseries_item import TimeseriesItem, ItemClass


class TimeseriesData(_BaseFunctionsMixin, _TSDataFormatMapperMixin):
    """Class for subset of timeseries data (targets or features)"""

    def __init__(
        self,
        data: Union[pd.DataFrame, pd.Series, xr.DataArray, mikeio.DataArray],
        item_class: ItemClass,
    ):
        self._item_class = item_class

        self._ds = self._type_to_ds(data)
        if self._item_class == ItemClass.TARGET:
            self._feature_names = []
            self._target_names = list(self._ds.data_vars)
        elif self._item_class == ItemClass.FEATURE:
            self._feature_names = list(self._ds.data_vars)
            self._target_names = []

    def contains_item(self, name: str) -> bool:
        return name in self.names

    def add_items(
        self,
        data: Union[
            np.ndarray,
            pd.DataFrame,
            pd.Series,
            xr.DataArray,
            xr.Dataset,
        ],
        join: str = "inner",
    ):
        data = self._type_to_ds(data)
        self._ds = xr.merge([self._ds, data], join=join)

    def __repr__(self):
        return self._ds.__repr__().replace(
            "xarray.Dataset", f"Timeseries.{self.item_class}View"
        )

    def _repr_html_(self):
        return self._ds._repr_html_().replace(
            "xarray.Dataset", f"Timeseries.{self.item_class}View"
        )

    def __getitem__(
        self, key: Union[str, Iterable]
    ) -> Union[TimeseriesData, TimeseriesItem]:
        if isinstance(key, str):
            return TimeseriesItem(self._ds, key)
        elif isinstance(key, Iterable):
            tsd = self.copy()
            tsd._ds = self._ds[key]
            return tsd

    def to_dataframe(self) -> pd.DataFrame:
        return self._ds.to_dataframe()

    @property
    def attrs(self) -> Dict:
        return {v: self._ds[v].attrs for v in self.names}

    @property
    def time(self) -> pd.DatetimeIndex:
        return self._ds.time

    @property
    def shape(self) -> pd.DatetimeIndex:
        return self._ds.to_dataframe().shape

    @property
    def names(self) -> List[str]:
        return self.feature_names + self.target_names

    @property
    def values(self) -> List[str]:
        return self._ds.to_dataframe().values

    @property
    def item_class(self) -> ItemClass:
        return self._item_class

    @property
    def feature_names(self) -> List[str]:
        return self._feature_names

    @property
    def target_names(self) -> List[str]:
        return self._target_names
