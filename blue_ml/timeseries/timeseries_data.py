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
    ):
        data = self._type_to_ds(data)
        self._ds = xr.merge([self._ds, data], join="outer")

    def __repr__(self):
        return self._ds.__repr__().replace(
            "xarray.Dataset", f"TimeseriesData.{self.item_class.name}View"
        )

    def _repr_html_(self):
        return self._ds._repr_html_().replace(
            "xarray.Dataset", f"TimeseriesData.{self.item_class.name}View"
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

    def to_dataset(self) -> xr.Dataset:
        return self._ds

    def drop(self, names: Union[List[str], str]):
        ts_data = self.copy()
        ts_data._ds = ts_data._ds.drop_vars(names)
        return ts_data

    def rename(self, renamer_dict: Dict[str, str]) -> TimeseriesData:
        ts_data = self.copy()
        ts_data._ds = ts_data._ds.rename_vars(
            {name: renamer_dict.get(name, name) for name in ts_data._ds.data_vars}
        )
        return ts_data

    @property
    def attrs(self) -> Dict:
        return {v: self._ds[v].attrs for v in self.names}

    @attrs.setter
    def attrs(self, attrs: dict):
        if isinstance(attrs, dict):
            for item_name_i, attrs_i in attrs.items():
                self._ds[item_name_i].attrs.update(attrs_i)
        else:
            raise ValueError("attrs must be a dictionary")

    @property
    def time(self) -> pd.DatetimeIndex:
        return self._ds.time

    @property
    def shape(self) -> pd.DatetimeIndex:
        return self._ds.to_dataframe().shape

    @property
    def names(self) -> List[str]:
        return list(self._ds.data_vars)

    @property
    def values(self) -> List[str]:
        return self._ds.to_dataframe().values

    @property
    def item_class(self) -> ItemClass:
        return self._item_class

    def __eq__(self, other: TimeseriesData) -> bool:
        have_same_variables = (
            len(set(self.names).symmetric_difference(set(other.names))) == 0
        )
        values_are_equal = all(
            [np.allclose(self[name].values, other[name].values) for name in self.names]
        )
        time_is_equal = all(self.time == other.time)
        attrs_are_equal = self.attrs == other.attrs

        return (
            have_same_variables
            and values_are_equal
            and time_is_equal
            and attrs_are_equal
        )
