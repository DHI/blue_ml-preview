from __future__ import annotations

import os

os.environ["DARTS_CONFIGURE_MATPLOTLIB"] = "0"

import warnings
import mikeio
import numpy as np
import pandas as pd
import xarray as xr

from copy import deepcopy
from typing import List, Optional, Union


class _BaseFunctionsMixin:
    def copy(self):
        return deepcopy(self)

    def __math_op__(self, other, op):
        # Parse other data
        other = self.__other_value__(other)
        # Arthimetic
        ts = self.copy()
        values = op(self.values, other)
        ts.values = values
        return ts

    def __other_value__(self, other):
        if isinstance(other, (int, float)):
            return np.full(self.values.shape, other)
        elif isinstance(other, np.ndarray):
            return other
        elif isinstance(other, type(self)):
            # TODO: Improve. This workaround is used to be able to avoid
            # the circular import error
            return other.values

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
        vars_are_equal = (
            len(set(self.names).symmetric_difference(set(other.names))) == 0
        )
        values_are_equal = all(
            [np.allclose(self[name].values, other[name].values) for name in self.names]
        )
        time_is_equal = all(self.time == other.time)
        attrs_are_equal = self.attrs == other.attrs

        return vars_are_equal and values_are_equal and time_is_equal and attrs_are_equal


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
        self, data: np.ndarray, index: pd.Index, names: Optional[List[str]] = None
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
            warnings.warn(
                f"The data passed is of type {type(data)}."
                "This type is already named, so the passed 'names' argument will be ignored.",
                UserWarning,
            )

        if (not isinstance(data, self._UNINDEXED_TYPES)) and (time is not None):
            warnings.warn(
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
            if names is not None:
                if len(names) == 1:
                    names = names[0]
                else:
                    raise ValueError("'names' argument should contain only one element")
            return self._xa_to_ds(data, names)
        elif isinstance(data, xr.Dataset):
            return self._ds_to_ds(data)
        elif isinstance(data, mikeio.Dataset):
            return self._mikeiods_to_ds(data)
        elif isinstance(data, mikeio.DataArray):
            return self._mikeioda_to_ds(data)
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
        if isinstance(data, mikeio.DataArray):
            return [data.name]
        elif isinstance(data, pd.DataFrame):
            return list(data.columns)
        elif isinstance(data, pd.Series):
            return [data.name]
        elif isinstance(data, xr.Dataset):
            return list(data.data_vars)


class _DataPropertiesMixin:
    @property
    def n_items(self) -> int:
        return len(self.names)

    @property
    def n_time(self) -> int:
        return len(self.time)

    @property
    def names(self) -> List[str]:
        ds = self.as_xarray()
        return ds.to_dataframe().columns.tolist()

    @property
    def values(self) -> np.ndarray:
        ds = self.as_xarray()
        if isinstance(ds, xr.DataArray):
            return ds.T.values
        elif isinstance(ds, xr.Dataset):
            return ds.to_array().T.values

    @property
    def time(self) -> pd.DatetimeIndex:
        ds = self.as_xarray()
        return pd.DatetimeIndex(ds.time)

    @property
    def freq(self) -> str:
        return pd.infer_freq(self.time)

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape

    @property
    def attrs(self) -> dict[str, dict]:
        """Dictionary of global attributes on this dataset"""
        ds = self.as_xarray()
        if isinstance(ds, xr.Dataset):
            attrs_ = {name: ds[name].attrs for name in self.names}
            empty_attrs = all([attrs_i == {} for attrs_i in attrs_.values()])
        elif isinstance(ds, xr.DataArray):
            attrs_ = ds.attrs
            empty_attrs = (attrs_ is None) or (attrs_ == {})

        if empty_attrs:
            return {}
        else:
            return attrs_

    @attrs.setter
    def attrs(self, attrs: dict):
        ds = self.as_xarray()
        if isinstance(attrs, dict):
            for item_name_i, attrs_i in attrs.items():
                ds[item_name_i].attrs.update(attrs_i)
        else:
            raise ValueError("attrs must be a dictionary")

    def __len__(self):
        return len(self.values)

    def as_xarray(self) -> xr.Dataset | xr.DataArray:
        return self._ds

    def to_dataframe(self) -> pd.DataFrame:
        ds = self.as_xarray()
        return ds.to_dataframe()
