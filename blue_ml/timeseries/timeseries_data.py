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
    _DataPropertiesMixin,
)
from blue_ml.timeseries.timeseries_item import TimeseriesItem, ItemClass


class TimeseriesData(
    _BaseFunctionsMixin, _TSDataFormatMapperMixin, _DataPropertiesMixin
):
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

    def clear_attrs(self):
        self._ds.attrs.clear()

    @property
    def attrs(self) -> dict[str, dict]:
        return {
            name: self[name].attrs for name in self.names if len(self[name].attrs) > 0
        }
        # if all([attr_i == {} for attr_i in attrs_.values()]):
        #     return {}
        # else:
        #     return attrs_
