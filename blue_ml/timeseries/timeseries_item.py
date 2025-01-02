from __future__ import annotations

import os

os.environ["DARTS_CONFIGURE_MATPLOTLIB"] = "0"

import mikeio
import numpy as np
import pandas as pd
import xarray as xr

from enum import Enum

from typing import Union, Iterable
from blue_ml.timeseries._repr_hook import array_repr_html

from blue_ml.timeseries._mixins import (
    _BaseFunctionsMixin,
    _TSDataFormatMapperMixin,
)


class ItemClass(Enum):
    TARGET = "target"
    FEATURE = "feature"


class TimeseriesItem(_BaseFunctionsMixin, _TSDataFormatMapperMixin):
    """Non-public xr.DataArray view class for item based operations"""

    def __init__(
        self,
        data: Union[pd.DataFrame, pd.Series, xr.DataArray, mikeio.DataArray],
        key: str,
    ):
        ds = self._type_to_ds(data)
        self._as_array = ds[key]

    def _repr_html_(self):
        repr_str = array_repr_html(self, self.key)

        return repr_str

    def __repr__(self) -> str:
        return self._as_array.__repr__()

    @property
    def values(self):
        return self._as_array.values

    @property
    def time(self):
        return self._as_array.time

    @property
    def attrs(self):
        return self._as_array.attrs

    @values.setter
    def values(self, other: Union[float, Iterable, TimeseriesItem]):
        if isinstance(other, TimeseriesItem):
            self._as_array.values = other.values
        elif isinstance(other, float):
            self._as_array.values = np.repeat(other, len(self._as_array.values))
        elif isinstance(other, Iterable):
            if len(other) == len(self._as_array.values):
                self._as_array.values = other
            else:
                raise ValueError(
                    f"Lengths ({len(self._as_array.values)}, {len(other)})do not match"
                )
        else:
            raise ValueError(
                "Values can only be set passing another 'TimeseriesItem' or an array"
            )

    def to_xarray(self) -> xr.DataArray:
        return self._as_array

    def to_dataframe(self) -> pd.DataFrame:
        return self._as_array.to_dataframe()

    def to_series(self) -> pd.Series:
        return self._as_array.to_series()
