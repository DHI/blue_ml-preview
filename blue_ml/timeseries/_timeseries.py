from copy import deepcopy
from typing import Iterable

import mikeio
import numpy as np
import pandas as pd
import xarray as xr
from darts.timeseries import TimeSeries as DartsTimeseries


from ._repr_hook import dataset_repr, dataset_repr_html, array_repr_html
from ._itemtype import ItemType
from .plotting._plot import _Plotter

from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)

# TODO
# Add. sel/ .isel for attrs without dict

class MathFunctions:
    def copy(self):
        return deepcopy(self)

    # Numpy wrapper
    def __array__(self, dtype=None):
        values = self.values
        arr = np.asarray(values, dtype=dtype)

        return arr

    def __array_wrap__(self, result):
        ts = self.copy()
        ts.values = result
        return ts
    
    # Math methods ==========================================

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
        if isinstance(other, np.ndarray):
            return other
        if isinstance(other, Timeseries):
            return other.values
        if isinstance(other, TimeseriesItem):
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


class DataAccessor:
    

    # Iterable
    def __iter__(self):
        self._pointer = 0
        return self

    def __next__(self):
        self._pointer += 1
        if self._pointer < (len(self.names) + 1):
            return self.to_dataframe().iloc[:, self._pointer - 1]
        raise StopIteration

    # Acess items
    def __getitem__(self, key):
        return TimeseriesItem(self, key)

    @property
    def shape(self):
        return self.values.shape


    # Pandas methods ==========================================
    # It would have been ideal to use xarray resmaple, but it's too slow in the current implementation
    def resample(self, rule, method="mean"):
        df = self.to_dataframe()
        if method.lower() == "mean":
            df = df.resample(rule).mean()
        elif method.lower() == "sum":
            df = df.resample(rule).sum()
        elif method.lower() == "max":
            df = df.resample(rule).max()
        elif method.lower() == "min":
            df = df.resample(rule).min()
        elif method.lower() == "median":
            df = df.resample(rule).median()
        elif method.lower() == "std":
            df = df.resample(rule).std()
        elif method.lower() == "first":
            df = df.resample(rule).first()
        elif method.lower() == "last":
            df = df.resample(rule).last()

        else:
            raise ValueError(f"Method '{method}' not supported")

        ts = Timeseries._init_from_values(
            values=df.values,
            index=df.index,
            columns=self.names,
            feature_names=self._feature_names,
            target_names=self._target_names,
            attrs=self._attrs,
        )
        return ts

    # Class methods =================================================
    def is_feature(self, name):
        return name in self._feature_names

    def is_target(self, name):
        return name in self._target_names

    # Properties
    @property
    def time(self):
        df_ = self.to_dataframe()
        return df_.index


# Class based apporach
class Timeseries(DataAccessor, MathFunctions):
    """Xarray based timeseries data structure with features and targets

    Parameters
    ----------
    data : Timeseries | FeaturesView | TargetsView, optional
        Direct initialization from Timeseries-like class , by default None
    features : mikeio.DataArray | pd.DataFrame | xr.Dataset, optional
        Data for features, by default None
    targets : mikeio.DataArray | pd.DataFrame | xr.Dataset, optional
        Data for Targets, by default None
    attrs : dict, optional
        Attributes for the dataset, by default None
    join : {"outer", "inner", "left", "right"}, optional
        How to combine objects with different indexes.
        see `xarray.Dataset.merge`

    Examples
    --------

    >>> np.random.seed(0)
    >>> features = np.random.randn(10, 3)
    >>> targets = np.random.rand(10, 1)
    >>> reference_time = pd.date_range(start='1/1/2018', periods=10, freq='D')
    >>> df_features=pd.DataFrame(features, index=reference_time, columns = ['a', 'b', 'c'])
    >>> df_targets=pd.DataFrame(targets, index=reference_time, columns = ['z'])
    >>> ts = Timeseries(features=df_features, targets=df_targets)
    >>> ts
    <blue_ml.Timeseries> Size: 400B
    Dimensions:  (time: 10)
    Coordinates:
    * time     (time) datetime64[ns] 80B 2018-01-01 2018-01-02 ... 2018-01-10
    Features:
        a        (time) float64 80B 1.764 2.241 0.9501 ... 0.6536 2.27 -0.1872
        b        (time) float64 80B 0.4002 1.868 -0.1514 ... 0.8644 -1.454 1.533
        c        (time) float64 80B 0.9787 -0.9773 -0.1032 ... -0.7422 0.04576 1.469
    Targets:
        z        (time) float64 80B 0.9437 0.6818 0.3595 ... 0.6706 0.2104 0.1289

    """

    def __init__(
        self,
        data: "Timeseries" = None,
        *,
        features: mikeio.DataArray | pd.DataFrame | xr.Dataset = None,
        targets: mikeio.DataArray | pd.DataFrame | xr.Dataset = None,
        attrs=None,
        join="inner",
        **kwargs,
    ):
        # Sueprseded items
        self._data_vars_features = {}
        self._data_vars_targets = {}

        # Storage of data
        self._ds = self._init_empty_ds()
        self._feature_names = []
        self._target_names = []

        # Not used
        self._ds_features = []
        self._ds_lables = []
        self._history = []

        # Init from self-like classes
        if data is not None:
            if isinstance(data, xr.Dataset):
                self._ds = data
            if isinstance(data, Timeseries):
                self._ds = data._ds.copy()
                self._feature_names = data._feature_names.copy()
                self._target_names = data._target_names.copy()
            if isinstance(data, _TimeseriesView):
                self._ds = data._get_ds_subset().copy()
                if data._x_class_ == "features":
                    self._feature_names = data.ts._feature_names.copy()
                if data._x_class_ == "targets":
                    self._target_names = data.ts._target_names.copy()

        # Preferred initialization methods
        ## Add features and targets
        if features is not None:
            self.add_feature(features, join=join)

        if targets is not None:
            self.add_target(targets, join=join)

        ## Add attrs
        if attrs is not None:
            self._init_attrs(attrs)

        # Special inits from kwargs
        if "_feature_names" in kwargs:
            self._feature_names = kwargs["_feature_names"]
        if "_target_names" in kwargs:
            self._target_names = kwargs["_target_names"]

        # Init sub classes
        self.plot = _Plotter(self)
        self.features = FeaturesView(self)
        self.targets = TargetsView(self)


    # Validate methods ==========================================
    def compare(self, other):
        # Compare data
        if not np.all(self.values == other.values):
            return False
        # Compare names
        if not np.all(self.names == other.names):
            return False
        # Compare time
        if not np.all(self.time == other.time):
            return False
        return True

    def is_compatible(self, other):
        # Compare data
        if not self.values.shape == other.values.shape:
            return False
        # Compare names
        if not np.all(self.names == other.names):
            return False
        # Compare time
        if not np.all(self.time == other.time):
            return False
        return True

    # Subscriptable =================================================
    
    
    def __setitem__(self, key, value):
        if key in self.names:
            self._ds[key].values = value
        else:
            raise NotImplementedError(f"Cannot set item from Timeseries['{key}']. Use Timeseries.features['{key}'] or Timeseries.targets['{key}']")

    # repr =================================================
    def __repr__(self):
        repr_str = dataset_repr(self)

        return repr_str

    def _repr_html_(self):
        repr_str = dataset_repr_html(self)

        return repr_str

    @staticmethod
    def _init_empty_ds():
        # Empty ds
        idx_time = pd.date_range(start="2000-01-01", periods=0, freq="h")
        ds = xr.Dataset(coords={"time": idx_time})
        return ds

    @staticmethod
    def _init_from_values(
        values, index, columns=None, attrs=None, feature_names=None, target_names=None
    ):
        # Empty ds
        ds = Timeseries()

        # Names
        if columns is None and (feature_names is not None and target_names is not None):
            columns = list(feature_names) + list(target_names)

        # Create data array
        ds_ = xr.DataArray(
            values, coords=[index, columns], dims=["time", "columns"]
        ).to_dataset("columns")

        # Add to dataset
        ds._ds = ds_

        # Nmaes
        if feature_names is not None:
            ds._feature_names = feature_names
        else:
            ds._feature_names = columns[:-1]

        if target_names is not None:
            ds._target_names = target_names
        else:
            ds._target_names = [columns[-1]]

        # Attrs
        if attrs is not None:
            ds._attrs = attrs

        return ds

    @staticmethod
    def _init_from_ds(ds):
        # Empty ds
        ds = Timeseries._ds_to_ds(ds)
        return ds

    def _init_attrs(self, attrs):
        if attrs is not None:
            if not isinstance(attrs, dict):
                raise ValueError("attrs must be a dictionary")

            # Set xarray attrs
            for k, v in attrs.items():
                self._ds[k].attrs = v

    def set_attrs(self, attrs=None, **kw_attrs):
        """Set arbitrary metadata for variables

        Parameters
        ----------
        attrs : dictionary, optional
            Mapping of variable:(key:value), by default None
        kw_attrs : key-value pairs, optional
            Key-value pairs of variable:(key:value), by default None
        """        
        self._init_attrs(attrs)
        self._init_attrs(kw_attrs)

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

    # Pandas methods ==========================================

    # Quality Assurance ==========================================
    def _validate_names(self):
        return list(self._ds.data_vars) == self.names

    # Class methods =================================================


    def _xa_to_ds(self, xa, names=None):
        """xr.DataArray to xr.Dataset"""
        # QC
        if len(xa.dims) > 1:
            raise ValueError("Only 1D data is supported")

        if "time" not in xa.dims:
            raise ValueError("Time dimension is missing")

        if names is not None:
            xa.name=names[0]
        return xa.to_dataset()


    def _ds_to_ds(self, ds):
        """xr.Dataset to xr.Dataset"""
        # QC
        if len(ds.dims) > 1:
            raise ValueError("Only 1D data is supported")

        if "time" not in ds.dims:
            raise ValueError("Time dimension is missing")
        return ds


    def _mikeiods_to_ds(self, ds):
        """mikeio.Dataset to xr.Dataset"""
        ds = ds.to_xarray()
        return self._ds_to_ds(ds)


    def _mikeioda_to_ds(self, ds):
        """mikeio.DataArray to xr.DataArray to xr.Dataset"""
        ds = ds.to_xarray()
        return self._xa_to_ds(ds)


    def _df_to_ds(self, df):
        """pd.DataFrame to xr.Dataset"""
        df.index.name = "time"
        return df.to_xarray()


    def _nd_to_ds(self, data, names=None, index=None):
        """np.ndarray to pd.DataFrame to xr.Dataset"""

        # Time not spec'ed, try using index in _ds
        if index is None:
            if "time" in self._ds.coords:
                index = self._ds.time
            else:
                raise ValueError("Index must be provided")
        df = pd.DataFrame(data, columns=names, index=index)
        return self._df_to_ds(df)

    def _dseries_to_ds(self, dseries):
        """pd.Series to pd.DataFrame xr.Dataset"""
        df = pd.DataFrame(dseries)
        df.columns = [dseries.name]
        return self._df_to_ds(df)


    def _type_to_ds(self, data, names=None, index=None):
        """Accept multiple data types and convert to xr.Dataset"""
        if isinstance(data, np.ndarray):
            return self._nd_to_ds(data, names=names, index=index)
        if isinstance(data, pd.DataFrame):
            return self._df_to_ds(data)
        if isinstance(data, pd.Series):
            return self._dseries_to_ds(data)
        if isinstance(data, xr.DataArray):
            return self._xa_to_ds(data)
        if isinstance(data, xr.Dataset):
            return self._ds_to_ds(data)
        if isinstance(data, mikeio.Dataset):
            return self._mikeiods_to_ds(data)
        if isinstance(data, mikeio.DataArray):
            return self._mikeioda_to_ds(data)
        if isinstance(data, TimeseriesItem):
            return self._xa_to_ds(data.to_xarray(), names=names)
        raise ValueError(f"Cannot set item from data type {type(data)}")

    def _add_items(
        self,
        data,
        feature_or_target="features",
        attrs=None,
        names=None,
        time=None,
        join="inner",
    ):
        """Non-public method to add features or targets to the dataset"""

        # parse data type. Covnert to Xarray.dataset from multiple datatypes
        data = self._type_to_ds(data, names=names, index=time)

        # Get names
        item_names = list(data.data_vars)
        ## Rename
        if names is not None:
            if not hasattr(names, "__len__"):
                names = [names]
            ## QC: Must be same length as length of data
            if len(names) != len(item_names):
                raise ValueError(
                    f"Length of names ({len(item_names)}) and rename ({len(names)}) must be equal"
                )
            item_names = names
            ## Rename dataset Update names in data
            data = data.rename({k: v for k, v in zip(list(data.data_vars), item_names)})
        ## QC Names
        for itm in item_names:
            if itm in self._ds.data_vars:
                raise ValueError(
                    f"Item name '{itm}' already exists in dataset, consider using rename parameter"
                )

        # Save names
        if feature_or_target == "features":
            [self._feature_names.append(i) for i in item_names]
        if feature_or_target == "targets":
            [self._target_names.append(i) for i in item_names]

        # Merge with backend data array
        ##override_join
        if self.n_time == 0:
            join = "outer"
        self._ds = xr.merge([self._ds, data], join=join)

        # Re-sort
        self._ds = self._ds[self._feature_names + self._target_names]

        # Validate
        if not self._validate_names():
            raise ValueError("Names do not match")

    def add_feature(
        self,
        data,
        names=None,
        time=None,
        attrs=None,
        join="inner",
    ):
        # Covnert to XArray
        self._add_items(
            data,
            names=names,
            time=time,
            feature_or_target="features",
            attrs=attrs,
            join=join,
        )

    def add_target(
        self,
        data,
        names=None,
        time=None,
        attrs=None,
        join="inner",
    ):
        # Covnert to XArray
        self._add_items(
            data,
            names=names,
            time=time,
            feature_or_target="targets",
            attrs=attrs,
            join=join,
        )

    def drop(self, value):
        ts = self.copy()
        ts._ds = ts._ds.drop_vars(value)
        if ts.is_feature(value):
            ts._feature_names.remove(value)
        if ts.is_target(value):
            ts._target_names.remove(value)
        return ts

    def add_time_feature(self, cycle="24h", target="time", offset=None):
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
                f"{target}_cos": (["time"], time_cos),
                f"{target}_sin": (["time"], time_sin),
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
        indexers=None,
        method: "str | None" = None,
        tolerance: "int | float | Iterable[int | float] | None" = None,
        drop: "bool" = False,
        **indexers_kwargs,
    ):
        ds = self._ds.sel(
            indexers=indexers,
            method=method,
            tolerance=tolerance,
            drop=drop,
            **indexers_kwargs,
        )
        return Timeseries(
            ds, _feature_names=self._feature_names, _target_names=self._target_names
        )

    def isel(
        self,
        indexers=None,
        drop: "bool" = False,
        missing_dims="raise",
        **indexers_kwargs,
    ):
        ds = self._ds.isel(
            indexers=indexers, drop=drop, missing_dims=missing_dims, **indexers_kwargs
        )
        return Timeseries(
            ds, _feature_names=self._feature_names, _target_names=self._target_names
        )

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
            splits.append(
                self.isel(time=slice(idx, None))
            )  # the isel is to skip 1 timestep

        return splits

    def train_test_split(self, split_threshold=[0.7, 0.9]):
        # Legacy
        return self.split(locations=split_threshold)

    def to_dataframe(self):
        midx = [("X", l) for l in self._feature_names] + [
            ("Y", l) for l in self._target_names
        ]
        df_out = self._ds.to_dataframe()
        df_out.columns = pd.MultiIndex.from_tuples(midx)

        return df_out

    @property
    def n_features(self):
        return len(self._feature_names)

    @property
    def n_targets(self):
        return len(self._target_names)

    @property
    def n_time(self):
        return len(self._ds.time)

    @property
    def is_time_valid(self):
        raise NotImplementedError("method not used anymore")
        t0, t1 = self._time_all, self.time  # outer, inner
        if (len(t0) == len(t1)) and (np.all(t0 == t1)):
            return True
        else:
            return False

    @property
    def _time_all(self):
        raise NotImplementedError("method not used anymore")
        df_ = self.to_dataframe(join="outer")
        return df_.index

    @property
    def values(self):
        return self.to_dataframe().values

    @values.setter
    def values(self, other):
        for i, key in enumerate(self._ds.keys()):
            self._ds[key].values = other[:, i]

    @property
    def names(self):
        return list(self._feature_names) + list(self._target_names)

    # _names is different to names as it is a mapped property, allowing setting as well
    @property
    def _names(self):
        return {"X": list(self._feature_names), "Y": list(self._target_names)}

    @_names.setter
    def _names(self, value):
        self._feature_names = value["X"]
        self._target_names = value["Y"]
        value_flat = list(value["X"]) + list(value["Y"])
        self._ds = self._ds.rename_vars(
            {n0: n1 for n0, n1 in zip(self.names, value_flat)}
        )

        if not self._validate_names():
            raise ValueError("Error in renaming")

    def rename(self, rename_dict):
        ts = self.copy()
        names_ = ts._names.copy()
        for x in ts._names["X"]:
            if x in rename_dict:
                names_["X"][names_["X"].index(x)] = rename_dict[x]

        for y in ts._names["Y"]:
            if y in rename_dict:
                names_["Y"][names_["Y"].index(y)] = rename_dict[y]

        ts._feature_names = names_["X"]
        ts._target_names = names_["Y"]
        value_flat = list(names_["X"]) + list(names_["Y"])
        ts._ds = ts._ds.rename_vars(
            {n0: n1 for n0, n1 in zip(list(ts._ds.data_vars), value_flat)}
        )

        return ts

    # Attributes based functions
    @property
    def _attrs(self):
        dct_attrs = {}
        attrs_main = self._ds.attrs
        attrs_vars = {v: self._ds[v].attrs for v in self._ds.data_vars}
        dct_attrs["Timeseries"] = attrs_main
        dct_attrs.update(attrs_vars)
        return dct_attrs

    @_attrs.setter
    def _attrs(self, value):
        if value is not None:
            attrs_main = value["Timeseries"]
            attrs_vars = {v: value[v] for v in self._ds.data_vars}

            self._ds.attrs = attrs_main
            for v in self._ds.data_vars:
                if v in self._ds and v in attrs_vars:
                    self._ds[v].attrs = attrs_vars[v]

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
                if np.all(
                    [
                        (key in dct_attr_k and val == dct_attr_k[key])
                        for key, val in keyval_pair.items()
                    ]
                ):
                    keys_found.append(k)
            return {k: dct_vars[k] for k in keys_found}

        _data_vars_features = find_keys_in_dct(
            keyval_pair, dct_attrs["features"], self._data_vars_features
        )
        _data_vars_targets = find_keys_in_dct(
            keyval_pair, dct_attrs["targets"], self._data_vars_targets
        )
        dct_cons = {
            "_data_vars_features": _data_vars_features,
            "_data_vars_targets": _data_vars_targets,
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
        dct_unique.update(find_keys_in_dct(dct_attrs["targets"], dct_unique))
        if key is not None:
            if key in dct_unique:
                return list(dct_unique[key])
            else:
                raise KeyError(f"No key named: {key}. Valid keys: {dct_unique.keys()}")

        return dct_unique

    def copy(self):
        return deepcopy(self)


class _TimeseriesView(DataAccessor, MathFunctions):
    """Hidden class for subset of timeseries data (targets or features)"""

    def __init__(self, ts):
        self.ts = ts
        self._x_class_ = "_features_or_targets_"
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
        return (
            self._get_ds_subset()
            .__repr__()
            .replace("xarray.Dataset", f"Timeseries.{self._x_class_}View")
        )

    def _repr_html_(self):
        return (
            self._get_ds_subset()
            ._repr_html_()
            .replace("xarray.Dataset", f"Timeseries.{self._x_class_}View")
        )


    def _get_ds_subset(self):
        if self._x_class_ == "features":
            return self.ts._ds[self.ts._feature_names]
        if self._x_class_ == "targets":
            return self.ts._ds[self.ts._target_names]

    def to_dataframe(self):
        return self._get_ds_subset().to_dataframe()

    # Attributes based functions
    @property
    def _attrs(self):
        dct_attrs = {}
        attrs_main = self._ds.attrs
        attrs_vars = {
            v: self._ds[v].attrs for v in self._ds.data_vars if v in self.names
        }
        dct_attrs["Timeseries"] = attrs_main
        dct_attrs.update(attrs_vars)
        return dct_attrs

    @_attrs.setter
    def _attrs(self, value):
        if value is not None:
            attrs_main = value["Timeseries"]
            attrs_vars = {v: value[v] for v in self._ds.data_vars}

            self._ds.attrs = attrs_main
            for v in self._ds.data_vars:
                if v in self._ds and v in attrs_vars:
                    self._ds[v].attrs = attrs_vars[v]

    @property
    def values(self) -> np.ndarray:
        return self.to_dataframe().values

    @values.setter
    def values(self, other):
        for i, key in enumerate(self.names):
            self.ts._ds[key].values = other[:, i]

    @property
    def _ds(self):
        return self._get_ds_subset()

    @property
    def names(self):
        return list(self._get_ds_subset().data_vars)

    @property
    def _names(self):
        return {"X": list(self._feature_names), "Y": list(self._target_names)}

    @property
    def n_items(self):
        return len(self.names)

    def drop(self, value):
        fv = self.copy()
        ts = self.ts.copy()
        ts._ds = ts._ds.drop_vars(value)
        if ts.is_feature(value):
            ts._feature_names.remove(value)
        if ts.is_target(value):
            ts._target_names.remove(value)
        fv.ts = ts
        return fv


class FeaturesView(_TimeseriesView, DataAccessor, MathFunctions):
    def __init__(self, ts):
        super().__init__(ts=ts)
        self._x_class_ = "features"
        self._item_class_ = "X"

    @property
    def _feature_names(self):
        return self.ts._feature_names

    @property
    def _target_names(self):
        return []
    
    def __setitem__(self, key, value):
        if key in self._feature_names:
            self.ts._ds[key].values = value
        else:
            self.add_feature(value, names=[key])

    def add_feature(
        self,
        data,
        names=None,
        time=None,
        attrs=None,
        join="inner",
    ):
        # Covnert to XArray
        self.ts._add_items(
            data,
            names=names,
            time=time,
            feature_or_target="features",
            attrs=attrs,
            join=join,
        )


class TargetsView(_TimeseriesView, DataAccessor, MathFunctions):
    def __init__(self, ts):
        super().__init__(ts=ts)
        self._x_class_ = "targets"
        self._item_class_ = "Y"

    @property
    def _feature_names(self):
        return []

    @property
    def _target_names(self):
        return self.ts._target_names

    def __setitem__(self, key, value):
        if key in self._target_names:
            self.ts._ds[key].values = value
        else:
            self.add_target(value, names=[key])

    def add_target(
        self,
        data,
        names=None,
        time=None,
        attrs=None,
        join="inner",
    ):
        # Covnert to XArray
        self.ts._add_items(
            data,
            names=names,
            time=time,
            feature_or_target="targets",
            attrs=attrs,
            join=join,
        )


class TimeseriesItem(MathFunctions):
    """Non-public xr.DataArray view class for item based operations"""
    def __init__(self, ts, key):
        self.ts = ts
        self.key = key

    def _repr_html_(self):
        repr_str = array_repr_html(self, self.key)

        return repr_str

    def __repr__(self) -> str:
        return self.ts._ds[self.key].__repr__()
    
    @property
    def values(self):
        return self.ts._ds[self.key].values

    @values.setter
    def values(self, other):
        self.ts._ds[self.key].values = other

    @property
    def attrs(self):
        return self.ts._ds[self.key].attrs
    @attrs.setter
    def attrs(self, value):
        self.ts._ds[self.key].attrs = value

    # Data conversion
    def to_xarray(self):
        return self.ts._ds[self.key]
    
    def to_dataframe(self):
        return self.to_xarray().to_dataframe()
