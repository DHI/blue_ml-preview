from __future__ import annotations

import os
import sys
import mikeio
import numpy as np
import pandas as pd
import xarray as xr

from enum import Enum
from typing import Dict, Tuple, Union, Iterable, Optional

if sys.version_info < (3, 11):  # Self is not available in typing module before 3.11
    from typing_extensions import Self
else:
    from typing import Self


os.environ["DARTS_CONFIGURE_MATPLOTLIB"] = "0"

from blue_ml.config import CONFIG
from blue_ml.timeseries._repr_hook import array_repr_html
from blue_ml.timeseries._mixins import (
    _BaseFunctionsMixin,
    _TSDataFormatMapperMixin,
)


class ItemAlias:
    def __init__(self, variable: str, source: str, attrs: Optional[Dict] = None):
        self.variable = variable
        self.source = source
        self.name = self._generate_name(variable, source)
        self.attrs = attrs

    @classmethod
    def from_variable_name(cls, name: str, attrs: Optional[Dict] = None) -> Self:
        if CONFIG.strict_source_seperator:
            variable, source = tuple(name.split(CONFIG.variable_source_separator))
        else:
            variable = name
            source = None
        return cls(variable, source, attrs)

    def _generate_name(self, variable: str, source: str) -> str:
        """Generates a variable name for the Timeseries object"""
        if CONFIG.strict_source_seperator:
            return f"{variable}{CONFIG.variable_source_separator}{source}"
        else:
            return variable

    def update_name(
        self,
        suffix: Optional[str] = None,
        preffix: Optional[str] = None,
        appendix_sep: str = "_",
    ) -> str:
        variable, source = self.get_variable_and_source()

        if preffix:
            variable = f"{preffix}{appendix_sep}{variable}"
        if suffix:
            variable = f"{variable}{appendix_sep}{suffix}"

        return self._generate_name(variable, source)

    def get_variable_and_source(self) -> Tuple[str, str]:
        if CONFIG.strict_source_seperator:
            return self.name.split(CONFIG.variable_source_separator)
        else:
            return self.name, ""

    def __str__(self):
        return self._generate_name(self.variable, self.source)

    def __repr__(self):
        return "'" + self.__str__() + "'"

    def __eq__(self, other):
        return self.__str__() == other

    def __hash__(self):
        return hash(self.__str__())


class ItemClass(Enum):
    TARGET = "target"
    FEATURE = "feature"


class TimeseriesItem(_BaseFunctionsMixin, _TSDataFormatMapperMixin):
    """Non-public xr.DataArray view class for item based operations"""

    def __init__(
        self,
        data: Union[pd.DataFrame, pd.Series, xr.DataArray, mikeio.DataArray],
        name: str,
    ):
        ds = self._type_to_ds(data)
        self._as_array = ds[name]
        self._alias = ItemAlias.from_variable_name(name, self.attrs)

    def _repr_html_(self):
        repr_str = array_repr_html(self, self.key)

        return repr_str

    def __repr__(self) -> str:
        return self._as_array.__repr__()

    @property
    def values(self) -> np.ndarray:
        return self._as_array.values

    @property
    def time(self) -> pd.DatetimeIndex:
        return self._as_array.time

    @property
    def attrs(self) -> Dict:
        return self._as_array.attrs

    @property
    def name(self) -> str:
        return self._alias.name

    @property
    def variable(self) -> str:
        return self._alias.variable

    @property
    def source(self) -> str:
        return self._alias.source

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
