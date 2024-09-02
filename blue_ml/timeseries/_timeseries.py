import xarray as xr
import enum
import pandas as pd
import numpy as np
import mikeio
import matplotlib.pyplot as plt
from copy import deepcopy
import os
import platform
import datetime
import warnings
from ._itemtype import ItemType
from .preprocessing._transforms import Transformer, TransformMaps, ToComponents
from .html._repr import _repr_html_
from .plotting._plot import _Plotter
from typing import Iterable
from darts.timeseries import TimeSeries as DartsTimeseries

# TODO
# Add. sel/ .isel for attrs without dict


# Class based apporach
class Timeseries:

    def __init__(self, data=None, *, features=None, labels=None, join="inner", **kwargs):
        """
        data = data array
            array of features and labels
        features = data array
            array of features
        labels = data array
            array of labels
        """

        # Sueprseded items
        self._data_vars_features = {}
        self._data_vars_labels = {}

        # Storage of data
        self._ds = self._init_empty_ds()
        self._feature_names = []
        self._label_names = []

        # Not used
        self._ds_features = []
        self._ds_lables = []
        self._history = []

        if data is not None:
            if isinstance(data, xr.Dataset):
                self._ds = self._init_from_ds(data)

        if features is not None:
            self.add_feature(features, join=join)

        if labels is not None:
            self.add_label(labels, join=join)

        # Special inits from kwargs
        if "_feature_names" in kwargs:
            self._feature_names = kwargs["_feature_names"]
        if "_label_names" in kwargs:
            self._label_names = kwargs["_label_names"]

        # Init sub classes
        self.plot = _Plotter(self)

        self.features = FeaturesView(self)
        self.labels = LabelsView(self)

    def __iter__(self):
        self._pointer = 0
        return self

    def __next__(self):
        self._pointer += 1
        if self._pointer < (len(self.names) + 1):
            return self.to_dataframe().iloc[:, self._pointer - 1]
        raise StopIteration

    def __array__(self, dtype=None):
        values = self.values
        arr = np.asarray(values, dtype=dtype)

        return arr

    # repr =================================================
    def __repr__(self):
        repr_str = self._ds.__repr__().replace("xarray.Dataset", "Timeseries")

        for s in self.features.names:
            repr_str = repr_str.replace(f"{s}", f"X: {s}")

        for s in self.labels.names:
            repr_str = repr_str.replace(f"{s}", f"Y: {s}")

        return repr_str

    def _repr_html_(self):
        repr_str = self._ds._repr_html_()
        repr_str = repr_str.replace("xarray.Dataset", "Timeseries")

        for s in self.features.names:
            repr_str = repr_str.replace(f"<span>{s}</span>", f"<span><strong>X:</strong> {s}</span>")

        for s in self.labels.names:
            repr_str = repr_str.replace(f"<span>{s}</span>", f"<span><strong>Y:</strong> {s}</span>")

        return repr_str

    @staticmethod
    def _init_empty_ds():
        # Empty ds
        idx_time = pd.date_range(start="2000-01-01", periods=0, freq="h")
        ds = xr.Dataset(coords={"time": idx_time})
        return ds

    @staticmethod
    def _init_from_ds(ds):
        # Empty ds
        ds = Timeseries._ds_to_ds(ds)
        return ds

    @staticmethod
    def _from_xarray(ds):
        """Hidden construction method"""
        ts = Timeseries()
        ts._data_arrays_xy_ = ds
        return ts

    # Convert to darts

    @staticmethod
    def _ds_to_darts(ds):
        # To xa
        xa_ = ds.to_dataarray("component")
        # Correct order
        xa_ = xa_.expand_dims({"sample": 1}).transpose("time", "component", "sample")
        return DartsTimeseries(xa_)

    # Darts methods ==========================================
    def to_darts(self):
        return self._ds_to_darts(self._ds)

    def gaps(self, mode="all"):
        return self.to_darts().gaps(mode=mode)

    # Class methods =================================================

    @staticmethod
    def _xa_to_ds(xa, columns="features", name="X"):
        # QC
        if len(xa.dims) > 1:
            raise ValueError("Only 1D data is supported")

        if "time" not in xa.dims:
            raise ValueError("Time dimension is missing")

        return xa.to_dataset()

    @staticmethod
    def _ds_to_ds(ds, columns="features", name="X"):
        # QC
        if len(ds.dims) > 1:
            raise ValueError("Only 1D data is supported")

        if "time" not in ds.dims:
            raise ValueError("Time dimension is missing")
        return ds

    @staticmethod
    def _mikeiods_to_ds(ds, columns="features", name="X"):
        ds = ds.to_xarray()
        return Timeseries._ds_to_ds(ds, columns=columns, name=name)

    @staticmethod
    def _mikeioda_to_ds(ds, columns="features", name="X"):
        ds = ds.to_xarray()
        return Timeseries._xa_to_ds(ds, columns=columns, name=name)

    @staticmethod
    def _df_to_ds(df, columns="features", name="X"):
        df.index.name = "time"
        return df.to_xarray()

    @staticmethod
    def _dseries_to_ds(dseries, columns="features", name="X"):
        df = pd.DataFrame(dseries)
        df.columns = [dseries.name]
        return Timeseries._df_to_xa(df, columns=columns, name=name)

    @staticmethod
    def _type_to_xa(data, columns="features", name="X"):
        if isinstance(data, pd.DataFrame):
            return Timeseries._df_to_ds(data, columns=columns, name=name)
        if isinstance(data, pd.Series):
            return Timeseries._dseries_to_ds(data, columns=columns, name=name)
        if isinstance(data, xr.DataArray):
            return Timeseries._xa_to_ds(data, columns=columns, name=name)
        if isinstance(data, xr.Dataset):
            return Timeseries._ds_to_ds(data, columns=columns, name=name)
        if isinstance(data, mikeio.Dataset):
            return Timeseries._mikeiods_to_ds(data, columns=columns, name=name)
        if isinstance(data, mikeio.DataArray):
            return Timeseries._mikeioda_to_ds(data, columns=columns, name=name)

    def _add_items(
        self,
        data,
        item_type=ItemType.Undefined,
        preprocessing="auto",
        feature_or_label="features",
        dim="X",
        attrs=None,
        rename=None,
        join="inner",
    ):
        """Handle multiple data types"""

        # parse data type
        data = self._type_to_xa(data, columns=feature_or_label, name=dim)

        # Get names
        item_names = list(data.data_vars)
        ## Rename
        if rename is not None:
            if not hasattr(rename, "__len__"):
                rename = [rename]
            ## QC: Must be same length as length of data
            if len(rename) != len(item_names):
                raise ValueError(f"Length of names ({len(item_names)}) and rename ({len(rename)}) must be equal")
            item_names = rename
            ## Rename dataset Update names in data
            data = data.rename({k: v for k, v in zip(list(data.data_vars), item_names)})
        ## QC Names
        for itm in item_names:
            if itm in self._ds.data_vars:
                raise ValueError(f"Item name '{itm}' already exists in dataset, consider using rename parameter")

        # Save names
        if feature_or_label == "features":
            [self._feature_names.append(i) for i in item_names]
        if feature_or_label == "labels":
            [self._label_names.append(i) for i in item_names]

        # Merge with backend data array
        ##override_join
        if self.n_time == 0:
            join = "outer"
        self._ds = xr.merge([self._ds, data], join=join)

        # Re-sort
        self._ds = self._ds[self._feature_names + self._label_names]

    def add_feature(
        self,
        data,
        item_type=ItemType.Undefined,
        preprocessing="auto",
        attrs=None,
        rename=None,
        join="inner",
    ):
        # Covnert to XArray
        self._add_items(
            data,
            item_type=item_type,
            preprocessing=preprocessing,
            feature_or_label="features",
            dim="X",
            attrs=attrs,
            rename=rename,
            join=join,
        )

    def add_label(
        self,
        data,
        item_type=ItemType.Undefined,
        preprocessing="auto",
        attrs=None,
        rename=None,
        join="inner",
    ):
        # Covnert to XArray
        self._add_items(
            data,
            item_type=item_type,
            preprocessing=preprocessing,
            feature_or_label="labels",
            dim="Y",
            attrs=attrs,
            rename=rename,
            join=join,
        )

    def add_time_feature(self, cycle="24h", label="time", offset=None):
        # Add offset
        if offset is not None:
            offset = pd.to_timedelta(offset)
        else:
            offset = pd.Timedelta("0s")

        # Get data
        timeax = self._data_arrays_xy_.time

        # Convert to datetime
        date_time = pd.to_datetime(timeax) - offset
        # Convert cycle to seconds
        cycle = pd.to_timedelta(cycle).total_seconds()

        # Calculte time cycle
        time_cycle = (date_time.map(pd.Timestamp.timestamp) * 2 * np.pi) / (cycle)
        time_cos, time_sin = np.cos(time_cycle), np.sin(time_cycle)

        ds = xr.Dataset(
            {
                f"{label}_cos": (["time"], time_cos),
                f"{label}_sin": (["time"], time_sin),
            },
            coords={"time": timeax},
        )

        ds_sel_x = ds.to_dataarray(dim="features", name="X")

        # Save
        self._data_arrays_xy_ = self._data_arrays_xy_.merge(ds_sel_x)

    def joint(self):
        return self[self.time]

    # Indexers =================================================
    def sel(
        self,
        indexers: "Mapping[Any, Any] | None" = None,
        method: "str | None" = None,
        tolerance: "int | float | Iterable[int | float] | None" = None,
        drop: "bool" = False,
        **indexers_kwargs: "Any",
    ):

        ds = self._ds.sel(indexers=indexers, method=method, tolerance=tolerance, drop=drop, **indexers_kwargs)
        return Timeseries(ds, _feature_names=self._feature_names, _label_names=self._label_names)

    def isel(
        self,
        indexers: "Mapping[Any, Any] | None" = None,
        drop: "bool" = False,
        missing_dims: "ErrorOptionsWithWarn" = "raise",
        **indexers_kwargs: "Any",
    ):

        ds = self._ds.isel(indexers=indexers, drop=drop, missing_dims=missing_dims, **indexers_kwargs)
        return Timeseries(ds, _feature_names=self._feature_names, _label_names=self._label_names)

    def split(self, locations=[0.7, 0.9], incl_start=True, incl_end=True):
        """
        Split data into subsets, e.g. train, val and test
        """
        if not hasattr(locations, "__len__"):
            locations = np.array([locations])

        # Input data handling
        def _split_idx(i):
            if isinstance(i, int):
                return i
            elif isinstance(i, float):
                return int(i * len(self.time))
            else:
                return self.get_time_idx(i)

        # Covnert to time integer index
        locations_i = [_split_idx(i) for i in locations]

        splits = []
        if incl_start:
            idx = locations_i[0]
            splits.append(self.isel(time=slice(None, idx)))
        for i in range(len(locations) - 1):
            idx1 = locations_i[i]
            idx2 = locations_i[i + 1]
            splits.append(self.isel(time=slice(idx1, idx2)))
        if incl_end:
            idx = locations_i[-1]
            splits.append(self.isel(time=slice(idx, None)))  # the isel is to skip 1 timestep

        return splits

    def train_test_split(self, split_threshold=[0.7, 0.9]):
        # Legacy
        return self.split(locations=split_threshold)

    def to_dataframe(self, join="inner"):
        midx = [("X", l) for l in self._feature_names] + [("Y", l) for l in self._label_names]
        df_out = self._ds.to_dataframe()
        df_out.columns = pd.MultiIndex.from_tuples(midx)

        return df_out

    @property
    def n_features(self):
        return len(self._feature_names)

    @property
    def n_labels(self):
        return len(self._label_names)

    @property
    def n_time(self):
        return len(self._ds.time)

    @property
    def time(self):
        df_ = self.to_dataframe(join="inner")
        return df_.index

    @property
    def is_time_valid(self):
        t0, t1 = self._time_all, self.time  # outer, inner
        if (len(t0) == len(t1)) and (np.all(t0 == t1)):
            return True
        else:
            return False

    @property
    def _time_all(self):
        df_ = self.to_dataframe(join="outer")
        return df_.index

    @property
    def values(self):
        return self.to_dataframe().values

    @property
    def names(self):

        return self._feature_names + self._label_names

    # Attributes based functions
    @property
    def attrs(self):
        dct_attrs = {
            "features": {i: j.attrs for i, j in self._data_vars_features.items()},
            "labels": {i: j.attrs for i, j in self._data_vars_labels.items()},
        }
        return dct_attrs

    def sel_attr(self, keyval_pair):
        dct_attrs = self.attrs

        def find_keys_in_dct(
            keyval_pair,
            dct_attrs,
            dct_vars,
        ):
            keys_found = []
            # Loop through attributes of each item
            for k, attr_k in dct_attrs.items():
                # Conv _AttributeDict to dict
                dct_attr_k = attr_k.to_dict()
                if np.all([(key in dct_attr_k and val == dct_attr_k[key]) for key, val, in keyval_pair.items()]):
                    keys_found.append(k)
            return {k: dct_vars[k] for k in keys_found}

        _data_vars_features = find_keys_in_dct(keyval_pair, dct_attrs["features"], self._data_vars_features)
        _data_vars_labels = find_keys_in_dct(keyval_pair, dct_attrs["labels"], self._data_vars_labels)
        dct_cons = {
            "_data_vars_features": _data_vars_features,
            "_data_vars_labels": _data_vars_labels,
        }

        return self.__class__(dct_cons)

    def attrs_unique(self, key=None):
        dct_unique = {}
        dct_attrs = self.attrs

        def find_keys_in_dct(dct_attrs, dct_all):
            for k, attr_k in dct_attrs.items():
                # Conv _AttributeDict to dict
                dct_attr_k = attr_k.to_dict()
                for i, j in dct_attr_k.items():
                    if i not in dct_all:
                        dct_all[i] = set()
                    dct_all[i].add(j)
            return dct_all

        dct_unique.update(find_keys_in_dct(dct_attrs["features"], dct_unique))
        dct_unique.update(find_keys_in_dct(dct_attrs["labels"], dct_unique))
        if key is not None:
            if key in dct_unique:
                return list(dct_unique[key])
            else:
                raise KeyError(f"No key named: {key}. Valid keys: {dct_unique.keys()}")

        return dct_unique

    def copy(self):
        return deepcopy(self)


class _TimeseriesView:
    """Hidden class for subset of timeseries data (olabels or features)"""

    def __init__(self, ts):
        self.ts = ts
        self._x_class_ = "_features_or_labels_"
        self._item_class_ = "_X_or_Y_"

    def __iter__(self):
        self._pointer = 0
        return self

    def __next__(self):
        self._pointer += 1
        if self._pointer < (self.n_items + 1):
            return self.to_dataframe().iloc[:, self._pointer - 1]
        raise StopIteration

    def __repr__(self):
        return self._get_ds_subset().__repr__().replace("xarray.Dataset", f"Timeseries.{self._x_class_}View")

    def _repr_html_(self):
        return self._get_ds_subset()._repr_html_().replace("xarray.Dataset", f"Timeseries.{self._x_class_}View")

    def __getitem__(self, key):
        return self.ts._ds[self._item_class_].sel({self._x_class_: key})

    def _get_ds_subset(self):
        if self._x_class_ == "features":
            return self.ts._ds[self.ts._feature_names]
        if self._x_class_ == "labels":
            return self.ts._ds[self.ts._label_names]

    def to_dataframe(self):
        return self._get_ds_subset().to_dataframe()

    @property
    def values(self):
        return self.to_dataframe().values

    @property
    def names(self):
        return list(self._get_ds_subset().data_vars)

    @property
    def n_items(self):
        return len(self.names)


class FeaturesView(_TimeseriesView):
    def __init__(self, ts):
        super().__init__(ts=ts)
        self._x_class_ = "features"
        self._item_class_ = "X"


class LabelsView(_TimeseriesView):
    def __init__(self, ts):
        super().__init__(ts=ts)
        self._x_class_ = "labels"
        self._item_class_ = "Y"
