from __future__ import annotations

import os

os.environ["DARTS_CONFIGURE_MATPLOTLIB"] = "0"

import sys
import warnings
import mikeio
import numpy as np
import pandas as pd
import xarray as xr

from enum import Enum
from copy import deepcopy
from collections.abc import Iterable
from typing import Dict, List, Literal, Optional, Tuple, Union

from darts.timeseries import TimeSeries as DartsTimeSeries
from darts.utils.missing_values import fill_missing_values

from blue_ml.timeseries._report import TimeseriesReport
from blue_ml.timeseries._repr_hook import (
    array_repr_html,
    dataset_repr,
    dataset_repr_html,
)
from blue_ml.timeseries.plotting._plot import _Plotter
from blue_ml.timeseries.preprocessing import BlueItem, DatasetCollection, Dfs0Dataset

if sys.version_info < (3, 11):  # Self is not available in typing module before 3.11
    from typing_extensions import Self
else:
    from typing import Self


class ItemClass(Enum):
    TARGET = "target"
    FEATURE = "feature"


def _parse_item_class(item_class: Union[str, ItemClass]) -> ItemClass:
    target_aliases = ["target", "targets"]
    feature_aliases = ["feature", "features"]

    if isinstance(item_class, ItemClass):
        return item_class
    else:
        if item_class.lower() in target_aliases:
            return ItemClass.TARGET
        elif item_class.lower() in feature_aliases:
            return ItemClass.FEATURE
        else:
            raise ValueError("Invalid item class: try `target` or `feature`")


class _BaseFunctionsMixin:
    def copy(self):
        return deepcopy(self)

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

        if (
            ((not isinstance(data, self._UNNAMED_TYPES)) and (names is not None))
            or (isinstance(data, pd.Series) and data.name is not None)
            or (isinstance(data, xr.DataArray) and data.name is not None)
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
            if names is None:
                if data.name is None:
                    raise ValueError(
                        "DataArray has no name, so 'names' arguments should not be empty"
                    )
            else:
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
        elif isinstance(data, TimeseriesData):
            return data._ds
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
        elif isinstance(data, Timeseries):
            return data.names


class Timeseries(_BaseFunctionsMixin, _TSDataFormatMapperMixin):
    """Xarray based timeseries data structure with features and targets

    Parameters
    ----------
    data : Timeseries | xr.Dataset, optional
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

    plotter = _Plotter
    transform = None
    _empty_ds = xr.Dataset(coords={"time": ("time", pd.to_datetime([]))})

    def __init__(
        self,
        data: Optional[Union[Timeseries, xr.Dataset]] = None,
        *,
        features: Optional[Union[mikeio.DataArray, pd.DataFrame, xr.Dataset]] = None,
        targets: Optional[Union[mikeio.DataArray, pd.DataFrame, xr.Dataset]] = None,
        attrs: Optional[Dict] = None,
        join: Literal["inner"] = "inner",
        **kwargs,
    ):
        def load_data_from_similar_class(data) -> xr.Dataset:
            if data is not None:
                try:
                    return self._type_to_ds(data)
                except ValueError as e:
                    if "Timeseries" in str(e):
                        return data._ds.copy()
                    else:
                        raise e
            else:
                return self._empty_ds

        def add_features_and_targets(features, targets):
            if features is not None:
                self.add_features(features, join=join, override=True)
            if targets is not None:
                self.add_targets(targets, join=join, override=True)

        self._ds = load_data_from_similar_class(data)
        if isinstance(data, Timeseries):
            self.features = data.features
            self.targets = data.targets
            self._feature_names = data._feature_names
            self._target_names = data._target_names
            if attrs is not None and data.attrs is not None:
                warnings.warn(
                    "This type already contains attributes, so the passed 'attrs' argument will be ignored.",
                    UserWarning,
                )
            attrs = data.attrs
        else:
            self.features = None
            self.targets = None
            self._feature_names = []
            self._target_names = []
            add_features_and_targets(features, targets)

        if attrs is not None:
            self.set_attrs_by_item(attrs)
        self.report = TimeseriesReport(self)
        self.plot = Timeseries.plotter(self)

    def __eq__(self, other: Timeseries) -> bool:
        data_is_equal = np.allclose(self.values, other.values)
        names_are_equal = np.all(self.names == other.names)
        time_is_equal = np.all(self.time == other.time)

        return data_is_equal and names_are_equal and time_is_equal

    def __getitem__(
        self, key: Union[str, Iterable]
    ) -> Union[Timeseries, TimeseriesItem]:
        if isinstance(key, str):
            return TimeseriesItem(self._ds, key)
        elif isinstance(key, Iterable):
            ts = self.copy()

            feature_names = list(set(self._feature_names).intersection(set(key)))
            target_names = list(set(self._target_names).intersection(set(key)))

            if len(feature_names) > 0 and len(target_names) > 0:
                ts.features._ds = ts.features._ds[feature_names]
                ts.targets._ds = ts.targets._ds[feature_names]
            elif len(feature_names) > 0 and len(target_names) == 0:
                ts.features._ds = ts.features._ds[feature_names]
                ts = ts.drop(ts._target_names)
            elif len(feature_names) == 0 and len(target_names) > 0:
                ts = ts.drop(ts._feature_names)
                ts.targets._ds = ts.targets._ds[feature_names]
            else:
                raise ValueError("The passed variables are not found in Timeseries")

            ts._ds = ts._ds[feature_names + target_names]
            return ts

    def __setitem__(self, key, value):
        if key in self.names:
            self._ds[key].values = value
        else:
            raise NotImplementedError(
                f"Cannot set item from Timeseries['{key}']. Use Timeseries.features['{key}'] or Timeseries.targets['{key}']"
            )

    def __iter__(self):
        self._pointer = 0
        return self

    def __next__(self):
        self._pointer += 1
        if self._pointer < (len(self.names) + 1):
            return self.to_dataframe().iloc[:, self._pointer - 1]
        raise StopIteration

    def __repr__(self):
        repr_str = dataset_repr(self)
        return repr_str

    def _repr_html_(self):
        repr_str = dataset_repr_html(self)
        return repr_str

    @property
    def shape(self):
        return self.values.shape

    def __len__(self):
        return len(self.values)

    @property
    def is_valid_for_ml(self) -> bool:
        """Check if the dataset is valid for ML use

        see `self.report` for details

        Returns
        -------
        bool
            True if valid, False otherwise
        """
        return self.report.warnings.is_valid

    @property
    def is_empty(self) -> bool:
        equals_default_empty_ds = self._ds.equals(self._empty_ds)
        has_no_variables = len(self._ds.data_vars) == 0
        return equals_default_empty_ds or has_no_variables

    @property
    def time(self):
        return self.to_dataframe().index

    @staticmethod
    def read(
        filename: str, force_unspecified: Union[None, str] = None, **kwargs
    ) -> Timeseries:
        """Open and decode a Timeseries from a netcdf file or file-like object.

        Will infer target/feature from tags as a _vartype attribute.

        Parameters
        ----------
        filename : str
            Filepath to read from
        force_unspecified : None | str
            If 'feature' or 'target', will force all unspecified variables to be of that type
        **kwargs : key-value pairs
            Additional keyword arguments to be passed to the reader
            See `xarray.open_dataset`

        Returns
        -------
        Timeseries
            Timeseries object
        """
        ds = xr.open_dataset(filename, **kwargs)
        return Timeseries.from_dataset(ds, force_unspecified=force_unspecified)

    def write(self, filename: str, **kwargs) -> None:
        """Write Timeseries contents to a netCDF file.

        Will save target/feature tags as a _vartype attribute for reading later.

        Parameters
        ----------
        filename : str
            Path to which to save this dataset
        **kwargs : key-value pairs
            Additional keyword arguments to be passed to the writer
            See `xarray.Dataset.to_netcdf`
        """

        # We need to add the _vartype attribute to the data variables
        # in order for the .read() function to work properly
        # We save  target/feature tags as a _vartype attribute
        features, targets = self._feature_names, self._target_names
        ds = self._ds.copy()

        for name in features:
            ds[name].attrs.update({"_vartype": ItemClass.FEATURE.name.lower()})
        for name in targets:
            ds[name].attrs.update({"_vartype": ItemClass.TARGET.name.lower()})

        ds.to_netcdf(filename)

        if ".nc" not in filename:
            filename = filename + ".nc"

        # Write
        ds.to_netcdf(filename)

    def resample(
        self,
        rule: str,
        method: Literal[
            "mean", "sum", "max", "min", "median", "std", "first", "last"
        ] = "mean",
    ) -> Self:
        supported_functions = [
            "mean",
            "sum",
            "max",
            "min",
            "median",
            "std",
            "first",
            "last",
        ]

        df = self.to_dataframe()

        if method.lower() in supported_functions:
            # Using pandas resample since xarray's is too slow in the current implementation
            df = df.resample(rule).apply(method)
        else:
            raise ValueError(
                f"Method '{method}' not supported, Supported methods include: {supported_functions}"
            )

        ts = Timeseries.from_index_and_values(
            values=df.values,
            index=df.index,
            column_names=self.names,
            target_names=self._target_names,
            attrs=self.attrs,
        )
        return ts

    def contains_item(
        self,
        name: str,
        item_class: Optional[Union[ItemClass, Literal["target", "feature"]]] = None,
    ) -> bool:
        if item_class is None:
            return name in self.names
        else:
            item_class = _parse_item_class(item_class)
            if item_class == ItemClass.FEATURE:
                return name in self._feature_names
            elif item_class == ItemClass.TARGET:
                return name in self._target_names
            else:
                raise ValueError("Invalid item class")

    @classmethod
    def from_index_and_values(
        cls,
        values: np.ndarray,
        index: pd.Index,
        target_names: Union[str, List[str]],
        column_names: List[str],
        attrs: Optional[Dict] = None,
    ) -> Self:
        if "__len__" not in dir(target_names):
            target_names = [target_names]
        data = xr.DataArray(
            values, coords=[index, column_names], dims=["time", "columns"]
        ).to_dataset("columns")
        for name in target_names:
            column_names.remove(name)
        return cls(features=data[column_names], targets=data[target_names], attrs=attrs)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        target_name: List[str],
        attrs: Optional[Dict] = None,
    ) -> Self:
        return cls.from_index_and_values(
            values=df.values,
            index=df.index,
            target_names=target_name,
            column_names=df.columns,
            attrs=attrs,
        )

    @classmethod
    def from_dataset(
        cls,
        ds: xr.Dataset,
        force_unspecified: Literal["target", "feature"],
        drop_tags: bool = True,
    ) -> Self:
        """Convert xarray.Dataset to Timeseries

        Will infer target/feature from tags as a _vartype attribute.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset to convert
        features : List of strings
            Names of data_vars to be considered as features
        targets : List of strings
            Names of data_vars to be considered as targets

        Returns
        -------
        Timeseries
            Timeseries object
        """

        def classify_features_or_targets(which: ItemClass):
            all_names = ds.data_vars
            item_class = which.name.lower()
            names_of_matching_class = [
                name
                for name in all_names
                if ds[name].attrs.get("_vartype") == item_class
            ]
            matching_names = []
            for name in names_of_matching_class:
                if drop_tags:
                    ds[name].attrs.pop("_vartype")
                matching_names.append(name)

            other_names = list(set(all_names).difference(matching_names))

            return matching_names, other_names

        target_names, non_target_names = classify_features_or_targets(ItemClass.TARGET)
        feature_names, non_feature_names = classify_features_or_targets(
            ItemClass.FEATURE
        )

        if force_unspecified is not None:
            force_unspecified = _parse_item_class(force_unspecified)
            unspecified_names = list(
                set(non_target_names).symmetric_difference(non_feature_names)
            )
            if force_unspecified == ItemClass.FEATURE:
                feature_names += unspecified_names
            elif force_unspecified == ItemClass.TARGET:
                target_names += unspecified_names
            else:
                raise ValueError("Unsupported item class")

        return cls(features=ds[feature_names], targets=ds[target_names])

    @classmethod
    def from_darts(
        cls,
        ts: DartsTimeSeries,
        features: Optional[List[str]] = None,
        targets: Optional[List[str]] = None,
        attrs: Optional[Dict] = None,
    ) -> Self:
        ds = ts._xa.to_dataset("component").isel({"sample": 0})
        if features is not None and len(features) > 0:
            features = ds[features]
        else:
            features = None  # handling for features = []
        if targets is not None and len(targets) > 0:
            targets = ds[targets]
        else:
            targets = None
        return cls(features=features, targets=targets, attrs=attrs)

    @classmethod
    def from_dataset_collection(
        cls,
        collection: DatasetCollection,
        target_filename: str,
        target_variable: str,
    ) -> Self:
        """Initializes a Timeseries object from a collection of dfs0 files.

        The files should be compiled in a DatasetCollection object. Also, it is
        necessary to define which file from the collection contains the target
        variable and which is the target variable. All global variables are treated as features.

        Parameters
        ----------
        collection : DatasetCollection
            Collection of dfs0 files
        target_filename : str
            Name of the dfs0 file containing the target variable
        target_variable : str
            Name of the target variable

        Returns
        -------
        Self
            Timeseries object with defined target
        """

        # TODO: expand for multiple target variables
        def write_alias(filename: str):
            if collection.alias_generator is None:
                return filename
            else:
                return collection.alias_generator(filename)

        def renamer_dict(md: Dfs0Dataset) -> Dict:
            variable_names = md.data.names
            item_names = [
                BlueItem(varname, write_alias(md.filename)).name
                for varname in variable_names
            ]
            return {key: value for key, value in zip(variable_names, item_names)}

        def set_target_dataset(
            datasets: List[Dfs0Dataset],
        ) -> Tuple[Dfs0Dataset, List[Dfs0Dataset]]:
            is_reference = [md.filename == target_filename for md in datasets]

            assert (
                sum(is_reference) == 1
            ), "There needs to be exactly one target dataset"
            idx_ref = np.where(is_reference)[0][0]

            target_ds = datasets[idx_ref]
            other_ds = np.delete(datasets, idx_ref)

            target_ds.data = target_ds.data[[target_variable]]
            target_ds.data = target_ds.data.rename(renamer_dict(target_ds))

            return target_ds, other_ds

        def assemble_timeseries(
            target_ds: Dfs0Dataset, global_ds: List[Dfs0Dataset]
        ) -> Timeseries:
            ts = cls(
                features=global_ds[0].data.rename(renamer_dict(global_ds[0])),
                targets=target_ds.data,
            )
            for md in global_ds[1:]:
                ts.add_features(md.data.rename(renamer_dict(md)))
            return ts

        target_ds, other_ds = set_target_dataset(collection.datasets)
        ts = assemble_timeseries(target_ds, other_ds)

        return ts

    def set_attrs_by_item(self, attrs: Dict[str, dict]):
        """Set metadata for items in Timeseries.

        Parameters
        ----------
        attrs : dictionary
            Mapping between item (str) to attr_dict (dict)
        """
        if isinstance(attrs, dict):
            for item_name_i, attrs_i in attrs.items():
                self._ds[item_name_i].attrs = attrs_i
                if self.contains_item(item_name_i, ItemClass.FEATURE):
                    self.features._ds[item_name_i].attrs = attrs_i
                elif self.contains_item(item_name_i, ItemClass.TARGET):
                    self.targets._ds[item_name_i].attrs = attrs_i
        else:
            raise ValueError("attrs must be a dictionary")

    def to_dataframe(self, contains_features_and_targets: bool = True) -> pd.DataFrame:
        df_out = self._ds.to_dataframe()
        if contains_features_and_targets:
            midx = [("Features", l) for l in self._feature_names] + [  # noqa: E741
                ("Targets", l)
                for l in self._target_names  # noqa: E741
            ]

            df_out.columns = pd.MultiIndex.from_tuples(midx)

        return df_out

    def to_darts(self) -> DartsTimeSeries:
        def _ds_to_darts(ds: xr.Dataset):
            def find_freq(time: np.ndarray) -> str:
                inferred_freq = pd.infer_freq(
                    time.values
                )  # returns None if no clear frequency
                if inferred_freq is None:
                    n_obs = len(time)
                    step_sizes_in_seconds = (
                        time.to_series().diff().dropna().apply(lambda x: x.seconds)
                    )
                    timestep_counts = step_sizes_in_seconds.value_counts()
                    most_frequent_step_size = timestep_counts.idxmax()
                    n_obs_1 = timestep_counts[most_frequent_step_size]
                    timestep_counts.pop(most_frequent_step_size)

                    inferred_freq = f"{most_frequent_step_size // 3600}h"
                    # We want to check whether the most frequent step size and its double take more
                    # than 99% of the observations. The reason of including the double is that the interpolation
                    # will be most reliable. In case they do not take the 99%, we will raise a warning.
                    next_step_size = 2 * most_frequent_step_size
                    if next_step_size in timestep_counts.index:
                        n_obs_2 = timestep_counts[next_step_size]
                    else:
                        n_obs_2 = 0
                    if (n_obs_1 + n_obs_2) / n_obs < 0.99:
                        fraction = 1 - round((n_obs_1 + n_obs_2) / n_obs, 1)
                        warnings.warn(
                            f"Time step is non-equidistant. {fraction}% of samples are separated by gaps "
                            f"wider than ({most_frequent_step_size}) or ({next_step_size})",
                            UserWarning,
                        )

                return inferred_freq

            xa_ = ds.to_dataarray("component")
            xa_ = xa_.expand_dims({"sample": 1}).transpose(
                "time", "component", "sample"
            )  # Correct order
            inferred_freq = find_freq(
                xa_["time"]
            )  # If no frequency is found, an error is raised by darts

            return DartsTimeSeries.from_xarray(xa_, freq=inferred_freq)

        return _ds_to_darts(self._ds)

    def fill_missing_values(
        self, fill: Union[str, float] = "auto", **interpolate_kwargs
    ):
        """
        Fills missing values in the provided time series

        wraps the `darts.utils.missing_values.fill_missing_values` method

        Parameters
        ----------
        fill
            The value used to replace the missing values.
            If set to 'auto', will auto-fill missing values using the `pandas.Dataframe.interpolate()` method.
        interpolate_kwargs
            Keyword arguments for `pandas.Dataframe.interpolate()`, only used when fit is set to 'auto'.
            See `the documentation
            <https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.interpolate.html>`_
            for the list of supported parameters.

        Returns
        -------
        Timeseries
            A new Timeseries with all missing values filled according to the rules above.
        """

        attrs = {var: self._ds[var].attrs for var in self.names}
        darts_ts = self.to_darts()
        return Timeseries.from_darts(
            fill_missing_values(darts_ts, fill=fill, **interpolate_kwargs),
            features=self.features.names,
            targets=self.targets.names,
            attrs=attrs,
        )

    def gaps(self, mode="all") -> pd.DataFrame:
        return self.to_darts().gaps(mode=mode)

    def dropna(self, how: Literal["any", "all"] = "any", thresh: "int | None" = None):
        """
        Drop missing values

        Parameters
        ----------
        how : {'any', 'all'}, optional
            If 'any', drop the row if any of the values is missing.
            If 'all', drop the row if all of the values are missing.
            Default is 'any'.
        thresh : int, optional
            Require that many non-NA values, by default None

        Returns
        -------
        Timeseries
            A new Timeseries with missing values dropped.
        """
        x = self.copy()
        x._ds = x._ds.dropna(dim="time", how=how, thresh=thresh)
        return x

    def _validate_data(self):
        ts_data = self._ds.copy()
        if self.features is not None and self.targets is not None:
            features_data = self.features._ds.copy()
            targets_data = self.targets._ds.copy()
            combined_data = features_data.merge(targets_data, join="inner")
        elif self.features is None and self.targets is not None:
            combined_data = self.targets._ds.copy()
        elif self.features is not None and self.targets is None:
            combined_data = self.features._ds.copy()
        else:
            raise ValueError(
                "Both features and targets are empty: there is nothing to validate."
            )

        assert ts_data.equals(combined_data), "Missmatch in data!"

    def _add_items(
        self,
        data: xr.Dataset,
        item_class: ItemClass,
        attrs: Optional[Dict] = None,
        override: bool = False,
        join: str = "inner",
    ):
        """Non-public method to add features or targets to the dataset"""

        def overwrite_existing_names(item_names: List[str]) -> List[str]:
            names_already_present = set(self.names).intersection(set(item_names))
            for name in names_already_present:
                if override:
                    self._ds[name] = data[name]
                else:
                    raise ValueError(
                        f"'{names_already_present}' already exists in dataset, and override is set to {override}. Consider using rename parameter."
                    )
            return list(set(item_names).symmetric_difference(names_already_present))

        def include_new_names(item_names: List[str]):
            if item_class == ItemClass.FEATURE:
                self._feature_names.extend(item_names)
            elif item_class == ItemClass.TARGET:
                self._target_names.extend(item_names)

        def merge_new_data_and_store(data: xr.Dataset, join: str):
            if self.is_empty:
                self._ds = data
            else:
                if self.n_time != len(data.time):
                    warnings.warn(
                        f"Time length mismatch: {self.n_time} != {len(data.time)}."
                    )
                self._ds = xr.merge([self._ds, data], join=join)

        def update_timeseries_data(data: xr.Dataset, join: str):
            item_is_target = item_class == ItemClass.TARGET
            item_is_feature = item_class == ItemClass.FEATURE

            if item_is_target:
                ts_data = self.targets
                if ts_data is not None:
                    data = xr.merge([ts_data._ds, self._type_to_ds(data)], join=join)
                self.targets = TimeseriesData(data, item_class)

            elif item_is_feature:
                ts_data = self.features
                if ts_data is not None:
                    data = xr.merge([ts_data._ds, self._type_to_ds(data)], join=join)
                self.features = TimeseriesData(data, item_class)

        def update_attributes(attrs: Dict[str, Dict]):
            if attrs is not None:
                for item_name, attrs_i in attrs.items():
                    if item_name not in self.names:
                        raise ValueError(
                            f"Item '{item_name}' not found in dataset. Attributes must be mapped to items."
                        )
                    else:
                        # TODO: This only updates the main _ds and not the features and targets
                        self._ds[item_name].attrs.update(attrs_i)

        incoming_item_names = list(data.data_vars)

        item_names = overwrite_existing_names(incoming_item_names)
        include_new_names(item_names)
        merge_new_data_and_store(data, join)
        update_timeseries_data(data, join)
        update_attributes(attrs)
        self._validate_data()

    def add_features(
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
        time: Optional[pd.Index] = None,
        attrs: Optional[Dict] = None,
        override: bool = False,
        join: str = "inner",
    ):
        data = self._type_to_ds(data, names=names, time=time)
        self._add_items(
            data,
            item_class=ItemClass.FEATURE,
            attrs=attrs,
            override=override,
            join=join,
        )

    def add_targets(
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
        time: Optional[pd.Index] = None,
        attrs: Optional[Dict] = None,
        override: bool = False,
        join: str = "inner",
    ):
        data = self._type_to_ds(data, names=names, time=time)
        self._add_items(
            data,
            item_class=ItemClass.TARGET,
            attrs=attrs,
            override=override,
            join=join,
        )

    def drop(self, values: Union[str, List[str]]) -> Timeseries:
        # As per https://github.com/DHI/blue_ml/issues/25, currently target/feature names are handled independantly of the data
        ts = self.copy()
        ts._ds = ts._ds.drop_vars(values)

        # Can't iterate and remove at the same time
        feature_names = ts._feature_names.copy()
        for varname in ts._feature_names:
            if varname not in ts._ds.data_vars:
                feature_names.remove(varname)
                ts.features._ds = ts.features._ds.drop_vars(varname)

        target_names = ts._target_names.copy()
        for varname in ts._target_names:
            if varname not in ts._ds.data_vars:
                target_names.remove(varname)
                ts.targets._ds = ts.targets._ds.drop_vars(varname)

        ts._feature_names = feature_names
        ts._target_names = target_names

        ts._validate_data()

        return ts

    def sel(
        self,
        indexers=None,
        method: "str | None" = None,
        tolerance: "int | float | Iterable[int | float] | None" = None,
        drop: "bool" = False,
        **indexers_kwargs,
    ) -> Timeseries:
        ds = self._ds.sel(
            indexers=indexers,
            method=method,
            tolerance=tolerance,
            drop=drop,
            **indexers_kwargs,
        )
        return Timeseries(
            features=ds[self._feature_names], targets=ds[self._target_names]
        )

    def isel(
        self,
        indexers=None,
        drop: "bool" = False,
        missing_dims="raise",
        **indexers_kwargs,
    ) -> Timeseries:
        ds = self._ds.isel(
            indexers=indexers, drop=drop, missing_dims=missing_dims, **indexers_kwargs
        )
        return Timeseries(
            features=ds[self._feature_names], targets=ds[self._target_names]
        )

    def split(
        self, locations=[0.7, 0.9], incl_start=True, incl_end=True
    ) -> List[Timeseries]:
        """
        Split data into subsets, e.g. train, val and test
        """
        if not hasattr(locations, "__len__"):
            locations = np.array([locations])

        def _split_idx(i):
            if isinstance(i, int):
                return i
            elif isinstance(i, float):
                return int(i * len(self.time))
            else:
                return self.get_time_idx(i)

        # Convert to time integer index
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

    @property
    def n_features(self) -> int:
        return len(self._feature_names)

    @property
    def n_targets(self) -> int:
        return len(self._target_names)

    @property
    def n_items(self) -> int:
        return len(self.names)

    @property
    def n_time(self) -> int:
        return len(self._ds.time)

    @property
    def values(self) -> np.ndarray:
        return self.to_dataframe().values

    @property
    def names(self) -> List[str]:
        return list(self._ds.data_vars)

    @property
    def _names_by_class(self):
        return {
            ItemClass.FEATURE.name: list(self._feature_names),
            ItemClass.TARGET.name: list(self._target_names),
        }

    @property
    def attrs(self) -> Dict:
        """Dictionary of global attributes on this dataset"""
        current_attrs = {v: self._ds[v].attrs for v in self.names}
        combined_attrs = {k: v for d in current_attrs.values() for k, v in d.items()}
        if len(combined_attrs) == 0:
            return None
        else:
            return current_attrs

    @property
    def is_classified(self) -> bool:
        features_are_defined = self.features is not None
        targets_are_defined = self.targets is not None
        assert features_are_defined, "Features are not defined"
        assert targets_are_defined, "Targets are not defined"
        self._validate_data()
        return targets_are_defined and features_are_defined

    @values.setter
    def values(self, other: Timeseries):
        for i, key in enumerate(self.names):
            self._ds[key].values = other[:, i]

    def rename(self, renamer_dict: Dict[str, str]) -> Timeseries:
        ts = self.copy()
        # If name exists as a key in renamer_dict, get(...) returns the corresponding value.
        # Otherwise, it returns the original name as a fallback.
        ts._feature_names = [
            renamer_dict.get(name, name)
            for name in ts._names_by_class[ItemClass.FEATURE.name]
        ]
        ts._target_names = [
            renamer_dict.get(name, name)
            for name in ts._names_by_class[ItemClass.TARGET.name]
        ]
        ts._ds = ts._ds.rename_vars(
            {n0: n1 for n0, n1 in zip(list(ts._ds.data_vars), ts.names)}
        )
        return ts

    def get_item_names_from_attrs(self, **attr_equals) -> List[str]:
        """For a given Timeseries object, select the items that have the specified attributes

        Parameters
        ----------
        x : Timeseries
            Timeseries instance
        attr_equals : dict of str:str or str:list of str
            All items with attribute attr_equals.key == attr_equals.value will be converted.
            For more than one key-value pair or key-list pair, the union (i.e. all) of the matching items will be converted.

        Returns
        -------
        items : list of str
            List of matching items
        """
        items = []
        for varname in self.names:
            for attr_key, values in attr_equals.items():
                if "__len__" not in dir(values):
                    values = [values]
                for vi in values:
                    variable_has_attribute = attr_key in self._ds[varname].attrs
                    attribute_equals_value = vi == self._ds[varname].attrs[attr_key]
                    if variable_has_attribute and attribute_equals_value:
                        items.append(varname)
        return items

    def get_blue_item(self, item_name: str) -> BlueItem:
        attrs = self._ds[item_name].attrs
        return BlueItem.from_name_and_attrs(name=item_name, attrs=attrs)

    def sel_from_attrs(self, **attr_equals) -> Timeseries:
        name_list = self.get_item_names_from_attrs(**attr_equals)
        return self[name_list]

    def copy_item_attributes(
        self,
        from_item: BlueItem,
        to_item: BlueItem,
        unchanged: Optional[Union[str, List[str]]] = ["name"],
    ):
        """Copy the attributes from an item in the timeseries to a different item.

        Parameters
        ----------
        from_item : BlueItem
            Item to copy the attributes from
        to_item : BlueItem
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

        self.set_attrs_by_item({to_item.name: new_attributes})

    def set_multihorizon_target(self, horizon: int) -> Timeseries:
        horizon += 1
        n_timesteps = self.n_time

        if self.n_targets > 1:
            # Currently, we can only expand from a single variable output
            return self
        else:
            target_name = self._target_names[0]
            target_attrs = self[target_name].attrs
            target_item = BlueItem.from_name_and_attrs(
                name=target_name, attrs=target_attrs
            )

            original_targets = self.targets.to_dataframe().copy()[target_name]

            next_elements = [
                original_targets.iloc[i : i + horizon].tolist()
                for i in range(n_timesteps - horizon)
            ]
            column_names = [
                target_item.update_name(suffix=f"F{n}", appendix_sep=".")
                for n in range(horizon)
            ]
            dfcast = pd.DataFrame(
                next_elements,
                columns=column_names,
                index=original_targets.index[:-horizon],
            )

            ts = self.sel(time=dfcast.index).copy()
            ts.add_targets(data=dfcast.iloc[:, 1:])
            ts._validate_data()
            return ts


class TimeseriesData(_BaseFunctionsMixin, _TSDataFormatMapperMixin):
    """Class for subset of timeseries data (targets or features)"""

    def __init__(
        self,
        data: Union[pd.DataFrame, pd.Series, xr.DataArray, mikeio.DataArray],
        item_class: ItemClass,
    ):
        self._item_class = item_class

        self._ds = self._type_to_ds(data)
        if self._item_class == ItemClass.TARGET:
            self._feature_names = []
            self._target_names = list(self._ds.data_vars)
        elif self._item_class == ItemClass.FEATURE:
            self._feature_names = list(self._ds.data_vars)
            self._target_names = []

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
        join: str = "inner",
    ):
        data = self._type_to_ds(data)
        self._ds = xr.merge([self._ds, data], join=join)

    def __repr__(self):
        return self._ds.__repr__().replace(
            "xarray.Dataset", f"Timeseries.{self.item_class}View"
        )

    def _repr_html_(self):
        return self._ds._repr_html_().replace(
            "xarray.Dataset", f"Timeseries.{self.item_class}View"
        )

    def __getitem__(
        self, key: Union[str, Iterable]
    ) -> Union[Timeseries, TimeseriesItem]:
        if isinstance(key, str):
            return TimeseriesItem(self._ds, key)
        elif isinstance(key, Iterable):
            tsd = self.copy()
            tsd._ds = self._ds[key]
            return tsd

    def to_dataframe(self) -> pd.DataFrame:
        return self._ds.to_dataframe()

    @property
    def attrs(self) -> Dict:
        return {v: self._ds[v].attrs for v in self.names}

    @property
    def time(self) -> pd.DatetimeIndex:
        return self._ds.time

    @property
    def shape(self) -> pd.DatetimeIndex:
        return self._ds.to_dataframe().shape

    @property
    def names(self) -> List[str]:
        return self.feature_names + self.target_names

    @property
    def values(self) -> List[str]:
        return self._ds.to_dataframe().values

    @property
    def item_class(self) -> ItemClass:
        return self._item_class

    @property
    def feature_names(self) -> List[str]:
        return self._feature_names

    @property
    def target_names(self) -> List[str]:
        return self._target_names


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
    def values(self, other: TimeseriesItem):
        self._as_array.values = other

    def to_xarray(self) -> xr.DataArray:
        return self._as_array

    def to_dataframe(self) -> pd.DataFrame:
        return self._as_array.to_dataframe()

    def to_series(self) -> pd.Series:
        return self._as_array.to_series()
