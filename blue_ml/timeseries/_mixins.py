from __future__ import annotations

import os

os.environ["DARTS_CONFIGURE_MATPLOTLIB"] = "0"

from copy import deepcopy
from typing import TYPE_CHECKING, Any, List, Optional, Union, cast

import mikeio
import numpy as np
import pandas as pd
import xarray as xr

from blue_ml._utils import warn

if TYPE_CHECKING:
    # These attributes are expected to exist on classes that use these mixins
    from typing import Protocol

    class TimeSeriesProtocol(Protocol):
        _ds: xr.Dataset
        names: List[str]
        values: np.ndarray
        time: pd.DatetimeIndex
        attrs: dict[str, Any]

        def as_xarray(self) -> Union[xr.Dataset, xr.DataArray]: ...
        def __getitem__(self, key: str) -> Any: ...


class _BaseFunctionsMixin:
    _empty_ds = xr.Dataset(coords={"time": ("time", pd.to_datetime([]))})

    def copy(self):
        return deepcopy(self)

    def __math_op__(self, other, op):
        # Parse other data
        other = self.__other_value__(other)
        # Arithmetic
        ts = self.copy()
        values = op(cast("TimeSeriesProtocol", self).values, other)
        cast("TimeSeriesProtocol", ts)._ds.values = values
        return ts

    def __other_value__(self, other):
        if isinstance(other, (int, float)):
            return np.full(cast("TimeSeriesProtocol", self).values.shape, other)
        elif isinstance(other, np.ndarray):
            return other
        elif isinstance(other, type(self)):
            # TODO: Improve. This workaround is used to be able to avoid
            # the circular import error
            return cast("TimeSeriesProtocol", other).values

        raise ValueError(f"Unsupported type {type(other)}")

    def __add__(self, other):
        return self.__math_op__(other, np.add)

    def __sub__(self, other):
        return self.__math_op__(other, np.subtract)

    def __mul__(self, other):
        return self.__math_op__(other, np.multiply)

    def __truediv__(self, other):
        return self.__math_op__(other, np.divide)

    def __eq__(self, other) -> bool:
        self_protocol = cast("TimeSeriesProtocol", self)
        other_protocol = cast("TimeSeriesProtocol", other)

        vars_are_equal = (
            len(
                set(self_protocol.names).symmetric_difference(set(other_protocol.names))
            )
            == 0
        )
        try:
            values_are_equal = all(
                [
                    np.allclose(self_protocol[name].values, other_protocol[name].values)
                    for name in self_protocol.names
                ]
            )
        except TypeError:
            # 'TimeseriesItem' is not subscriptable so we include this
            # to compare only values
            values_are_equal = np.allclose(self_protocol.values, other_protocol.values)

        time_is_equal = all(self_protocol.time == other_protocol.time)
        attrs_are_equal = self_protocol.attrs == other_protocol.attrs

        return vars_are_equal and values_are_equal and time_is_equal and attrs_are_equal

    @property
    def is_empty(self) -> bool:
        self_protocol = cast("TimeSeriesProtocol", self)
        equals_default_empty_ds = self_protocol._ds.equals(self._empty_ds)
        has_no_variables = len(self_protocol._ds.data_vars) == 0
        return equals_default_empty_ds or has_no_variables


class _TSDataFormatMapperMixin:
    _UNNAMED_TYPES = (np.ndarray, xr.DataArray, pd.Series)
    _UNINDEXED_TYPES = np.ndarray

    @staticmethod
    def _xa_to_ds(xa: xr.DataArray, name: Optional[str] = None):
        """xr.DataArray to xr.Dataset"""
        if len(xa.dims) > 1:
            raise ValueError("Only 1D data is supported")

        if "time" not in xa.dims:
            raise ValueError("Time dimension is missing")

        if name is not None:
            xa.name = name
        return xa.to_dataset()

    @staticmethod
    def _ds_to_ds(ds: xr.Dataset):
        """xr.Dataset to xr.Dataset"""
        if len(ds.dims) > 1:
            raise ValueError("Only 1D data is supported")

        if "time" not in ds.dims:
            raise ValueError(f"'time' dimension is missing in {ds.dims}")
        return ds

    def _mikeiods_to_ds(self, mio_ds: mikeio.Dataset):
        """mikeio.Dataset to xr.Dataset"""
        ds = mio_ds.to_xarray()
        return self._ds_to_ds(ds)

    def _mikeioda_to_ds(self, mio_da: mikeio.DataArray):
        """mikeio.DataArray to xr.DataArray to xr.Dataset"""
        xa = mio_da.to_xarray()
        return self._xa_to_ds(xa)

    @staticmethod
    def _df_to_ds(df: pd.DataFrame):
        """pd.DataFrame to xr.Dataset"""
        df.index.name = "time"
        return df.to_xarray()

    def _nd_to_ds(
        self,
        data: np.ndarray,
        index: Optional[pd.Index],
        names: Optional[List[str]] = None,
    ):
        """np.ndarray to pd.DataFrame to xr.Dataset"""
        df = pd.DataFrame(data, columns=names, index=index)
        return self._df_to_ds(df)

    def _pdseries_to_ds(self, pd_series: pd.Series):
        """pd.Series to pd.DataFrame xr.Dataset"""
        df = pd_series.to_frame()
        return self._df_to_ds(df)

    def _type_to_ds(
        self,
        data: Union[
            np.ndarray,
            pd.DataFrame,
            pd.Series,
            xr.DataArray,
            xr.Dataset,
            mikeio.DataArray,
            mikeio.Dataset,
        ],
        names: Optional[List[str]] = None,
        time: Optional[pd.DatetimeIndex] = None,
    ):
        """Accept multiple data types and convert to xr.Dataset"""

        if ((not isinstance(data, self._UNNAMED_TYPES)) and (names is not None)) or (
            isinstance(data, pd.Series) and data.name is not None and names is not None
        ):
            warn(
                f"The data passed is of type {type(data)}."
                "This type is already named, so the passed 'names' argument will be ignored.",
                UserWarning,
            )

        if (not isinstance(data, self._UNINDEXED_TYPES)) and (time is not None):
            warn(
                f"The data passed is of type {type(data)}."
                "This type already contains time index, so the passed 'time' argument will be ignored.",
                UserWarning,
            )

        if isinstance(data, np.ndarray):
            return self._nd_to_ds(data, names=names, index=time)
        elif isinstance(data, pd.DataFrame):
            return self._df_to_ds(data)
        elif isinstance(data, pd.Series):
            if names is None:
                if data.name is None:
                    raise ValueError(
                        "Series has no name, so 'names' arguments should not be empty"
                    )
            else:
                if len(names) == 1:
                    data.name = names[0]
                else:
                    raise ValueError("'names' argument should contain only one element")
            return self._pdseries_to_ds(data)
        elif isinstance(data, xr.DataArray):
            name = None
            if names is not None:
                if len(names) == 1:
                    name = names[0]
                else:
                    raise ValueError("'names' argument should contain only one element")
            return self._xa_to_ds(data, name)
        elif isinstance(data, xr.Dataset):
            return self._ds_to_ds(data)
        elif isinstance(data, mikeio.Dataset):
            return self._mikeiods_to_ds(data)
        elif isinstance(data, mikeio.DataArray):
            return self._mikeioda_to_ds(data)
        elif hasattr(data, "_ds"):
            return self._ds_to_ds(data._ds)
        else:
            raise ValueError(f"Cannot set item from data type {type(data)}")

    @staticmethod
    def _get_data_names(
        data: Union[
            np.ndarray,
            pd.DataFrame,
            pd.Series,
            xr.DataArray,
            xr.Dataset,
            mikeio.DataArray,
            mikeio.Dataset,
        ],
    ) -> List[str]:
        if isinstance(data, mikeio.Dataset):
            return data.names
        elif isinstance(data, mikeio.DataArray):
            return [data.name or "unnamed"]
        elif isinstance(data, pd.DataFrame):
            return [str(col) for col in data.columns]
        elif isinstance(data, pd.Series):
            return [str(data.name) if data.name is not None else "unnamed"]
        elif isinstance(data, xr.Dataset):
            return [str(var) for var in data.data_vars]
        elif isinstance(data, xr.DataArray):
            return [str(data.name) if data.name is not None else "unnamed"]
        else:
            return ["unnamed"]


class _DataPropertiesMixin:
    @property
    def n_items(self) -> int:
        return len(cast("TimeSeriesProtocol", self).names)  # type: ignore[attr-defined]

    @property
    def n_time(self) -> int:
        return len(cast("TimeSeriesProtocol", self).time)  # type: ignore[attr-defined]

    @property
    def values(self) -> np.ndarray:
        ds = cast("TimeSeriesProtocol", self).as_xarray()  # type: ignore[attr-defined]
        if isinstance(ds, xr.DataArray):
            return ds.T.values
        elif isinstance(ds, xr.Dataset):
            return ds.to_array().T.values
        else:
            # Fallback - should not happen if protocol is properly implemented
            raise ValueError("as_xarray() must return DataArray or Dataset")

    @property
    def time(self) -> pd.DatetimeIndex:
        ds = cast("TimeSeriesProtocol", self).as_xarray()  # type: ignore[attr-defined]
        return pd.DatetimeIndex(ds.time)

    @property
    def freq(self) -> Optional[str]:
        time_index = cast("TimeSeriesProtocol", self).time  # type: ignore[attr-defined]
        return pd.infer_freq(time_index)

    @property
    def shape(self) -> tuple[int, int]:
        values = cast("TimeSeriesProtocol", self).values  # type: ignore[attr-defined]
        shape = values.shape
        if len(shape) != 2:
            raise ValueError(f"Expected 2D array, got {len(shape)}D")
        return (shape[0], shape[1])

    def __len__(self):
        return len(cast("TimeSeriesProtocol", self).values)  # type: ignore[attr-defined]

    def to_dataframe(self) -> pd.DataFrame:
        ds = cast("TimeSeriesProtocol", self).as_xarray()  # type: ignore[attr-defined]
        return ds.to_dataframe()
