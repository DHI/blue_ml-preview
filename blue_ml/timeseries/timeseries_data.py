from __future__ import annotations

import os

os.environ["DARTS_CONFIGURE_MATPLOTLIB"] = "0"

import mikeio
import numpy as np
import pandas as pd
import xarray as xr

from collections.abc import Iterable
from typing import Dict, List, Union, Optional, Self

from blue_ml.timeseries._mixins import (
    _BaseFunctionsMixin,
    _TSDataFormatMapperMixin,
    _DataPropertiesMixin,
)
from blue_ml.timeseries.timeseries_item import TimeseriesItem, ItemAlias, ItemClass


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
        self._ds = xr.merge([self.as_xarray(), data], join="outer")

    def __repr__(self):
        return (
            self.as_xarray()
            .__repr__()
            .replace("xarray.Dataset", f"TimeseriesData.{self.item_class.name}View")
        )

    def _repr_html_(self):
        return (
            self.as_xarray()
            ._repr_html_()
            .replace("xarray.Dataset", f"TimeseriesData.{self.item_class.name}View")
        )

    def __getitem__(self, key: Union[str, Iterable]) -> Union[TimeseriesItem, Self]:
        if isinstance(key, str):
            return TimeseriesItem(self.as_xarray(), key)
        elif isinstance(key, Iterable):
            return type(self)(self.as_xarray()[key], self.item_class)

    def drop(self, names: Union[List[str], str]):
        ds_after_drop = self.as_xarray().drop_vars(names)
        return type(self)(ds_after_drop, self.item_class)

    def rename(self, renamer_dict: Dict[str, str]) -> Self:
        # TODO: update attribute names

        renamed_ds = self.as_xarray().rename_vars(
            {name: renamer_dict.get(name, name) for name in self.names}
        )
        return type(self)(renamed_ds, self.item_class)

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

    def as_xarray(self) -> xr.Dataset:
        return self._ds

    def copy_item_attributes(
        self,
        from_item: ItemAlias,
        to_item: ItemAlias,
        unchanged: Optional[Union[str, List[str]]] = ["name"],
    ):
        """Copy the attributes from an item in the timeseries to a different item.

        Parameters
        ----------
        from_item : ItemAlias
            Item to copy the attributes from
        to_item : ItemAlias
            Target item to copy the attributes to
        unchanged : Optional[Union[str, List[str]]], optional
            attributes that should not be changed in the target item, by default ["name"]
        """

        if "__len__" not in dir(unchanged):
            unchanged = [unchanged]

        original_attributes = self[to_item.name].attrs
        new_attributes = self[from_item.name].attrs
        for attr in unchanged:
            new_attributes[attr] = original_attributes[attr]

        self.update_item_attrs({to_item.name: new_attributes})

    def intersect_names(self, names: str | List[str]) -> List[str]:
        """Returns the subset of names that is present in TimeseriesData object

        Parameters
        ----------
        names : str | List[str]
            Names that might be in object

        Returns
        -------
        List[str]
            Subset of names
        """
        if isinstance(names, str):
            names = [names]
        return list(set(self.names).intersection(set(names)))

    def get_item_alias(self, item_name: str) -> ItemAlias:
        return ItemAlias.from_variable_name(name=item_name)
