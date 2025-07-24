from __future__ import annotations

import os
import sys
from enum import Enum
from typing import Dict, Iterable, Optional, Tuple, Union

import mikeio
import numpy as np
import pandas as pd
import xarray as xr

if sys.version_info < (3, 11):  # Self is not available in typing module before 3.11
    from typing_extensions import Self
else:
    from typing import Self

from xarray.core.formatting_html import (
    OrderedDict,
    _get_indexes_dict,
    _obj_repr,
    array_section,
    attr_section,
    coord_section,
    format_dims,
    index_section,
)

os.environ["DARTS_CONFIGURE_MATPLOTLIB"] = "0"

from blue_ml.config import CONFIG
from blue_ml.timeseries._mixins import (
    _BaseFunctionsMixin,
    _TSDataFormatMapperMixin,
)


class ItemAlias:
    def __init__(self, variable: str, source: str):
        self.variable = variable
        self.source = source
        self.name = self._generate_name(variable, source)

    @classmethod
    def from_variable_name(cls, name: str) -> Self:
        if CONFIG.strict_source_seperator:
            variable, source = tuple(name.split(CONFIG.variable_source_separator))
        else:
            variable = name
            source = None
        return cls(variable, source)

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
        self._alias = ItemAlias.from_variable_name(name)

    def _repr_html_(self) -> str:
        arr = self._as_array
        dims = OrderedDict((k, v) for k, v in zip(arr.dims, arr.shape))
        if hasattr(arr, "xindexes"):
            indexed_dims = arr.xindexes.dims
        else:
            indexed_dims = {}

        obj_type = "<blue_ml.TimeseriesItem>"
        arr_name = f"'{arr.name}'" if getattr(arr, "name", None) else ""

        header_components = [
            f"<div class='xr-obj-type'>{obj_type}</div>",
            f"<div class='xr-array-name'>{arr_name}</div>",
            format_dims(dims, indexed_dims),
        ]

        sections = [array_section(arr)]

        if hasattr(arr, "coords"):
            sections.append(coord_section(arr.coords))

        if hasattr(arr, "xindexes"):
            indexes = _get_indexes_dict(arr.xindexes)
            sections.append(index_section(indexes))

        sections.append(attr_section(arr.attrs))

        return _obj_repr(arr, header_components, sections)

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

    def __eq__(self, other) -> bool:
        if not isinstance(other, TimeseriesItem):
            return False
        names_are_equal = self.name == other.name
        values_are_equal = np.allclose(self.values, other.values)
        time_is_equal = all(self.time == other.time)
        attrs_are_equal = self.attrs == other.attrs

        return (
            names_are_equal and values_are_equal and time_is_equal and attrs_are_equal
        )

    def __hash__(self):
        return hash(self.name)
