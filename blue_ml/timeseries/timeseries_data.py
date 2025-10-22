from __future__ import annotations

import os

os.environ["DARTS_CONFIGURE_MATPLOTLIB"] = "0"

from collections.abc import Iterable
from typing import Dict, List, Union

import mikeio
import numpy as np
import pandas as pd
import xarray as xr

from blue_ml.timeseries._mixins import (
    _BaseFunctionsMixin,
    _DataPropertiesMixin,
    _TSDataFormatMapperMixin,
)
from blue_ml.timeseries.timeseries_item import ItemClass, TimeseriesItem


class TimeseriesData(
    _BaseFunctionsMixin, _TSDataFormatMapperMixin, _DataPropertiesMixin
):
    """Class for subset of timeseries data (targets or features)"""

    _empty_ds = xr.Dataset(coords={"time": ("time", pd.to_datetime([]))})

    # TODO: Implement __init__ for empty dataset
    def __init__(
        self,
        data: Union[pd.DataFrame, pd.Series, xr.DataArray, mikeio.DataArray],
        item_class: ItemClass,
    ):
        self._item_class = item_class

        self._ds = self._type_to_ds(data)

    # TODO: Implement __init__ for empty dataset
    @staticmethod
    def _init_empty(item_class: ItemClass) -> TimeseriesData:
        """Initialize an empty dataset"""
        cls = TimeseriesData.__new__(TimeseriesData)
        cls._item_class = item_class
        cls._ds = TimeseriesData._empty_ds
        return cls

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

    def __iter__(self):
        self._pointer = 0
        return self

    def __next__(self):
        self._pointer += 1
        if self._pointer < (len(self.names) + 1):
            return self.to_dataframe().iloc[:, self._pointer - 1]
        raise StopIteration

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
    def item_class(self) -> ItemClass:
        return self._item_class

    def update_item_attrs(self, new_attrs: dict):
        self._ds.attrs.update(new_attrs)
        for name, item_attrs in new_attrs.items():
            self._ds[name].attrs.update(item_attrs)

    @property
    def attrs(self) -> dict[str, dict]:
        return {
            name: self[name].attrs for name in self.names if len(self[name].attrs) > 0
        }

    @attrs.setter
    def attrs(self, attrs: dict):
        if isinstance(attrs, dict):
            for item_name_i, attrs_i in attrs.items():
                self._ds[item_name_i].attrs.update(attrs_i)
        else:
            raise ValueError("attrs must be a dictionary")

    @property
    def time(self) -> pd.DatetimeIndex:
        return self.to_dataframe().index

    @property
    def shape(self) -> pd.DatetimeIndex:
        return self._ds.to_dataframe().shape

    @property
    def names(self) -> List[str]:
        return list(self._ds.data_vars)

    @property
    def features(self) -> TimeseriesData:
        if self.item_class == ItemClass.TARGET:
            return self._init_empty(ItemClass.FEATURE)
        else:
            return self

    @property
    def targets(self) -> TimeseriesData:
        if self.item_class == ItemClass.FEATURE:
            return self._init_empty(ItemClass.TARGET)
        else:
            return self

    @property
    def n_features(self) -> int:
        if self.item_class == ItemClass.TARGET:
            return 0
        else:
            return len(self.names)

    @property
    def n_targets(self) -> int:
        if self.item_class == ItemClass.FEATURE:
            return 0
        else:
            return len(self.names)

    @property
    def values(self) -> List[str]:
        return self._ds.to_dataframe().values

    @values.setter
    def values(self, values: np.ndarray) -> None:
        for i, data_var in enumerate(self.names):
            self._ds[data_var].values = values[:, i]

    def __eq__(self, other: TimeseriesData) -> bool:
        if not isinstance(other, TimeseriesData):
            return False
        have_same_variables = (
            len(set(self.names).symmetric_difference(set(other.names))) == 0
        )
        if not have_same_variables:
            return False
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
