from __future__ import annotations

import os

os.environ["DARTS_CONFIGURE_MATPLOTLIB"] = "0"

import sys
from html import escape
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union, Any

import mikeio
import numpy as np
import pandas as pd
import xarray as xr
from darts.timeseries import TimeSeries as DartsTimeSeries
from darts.utils.missing_values import fill_missing_values
from xarray.core.formatting import (
    OPTIONS,
    _calculate_col_width,
    _get_boolean_with_default,
    attrs_repr,
    coords_repr,
    data_vars_repr,
    dim_summary_limited,
    filter_nondefault_indexes,
    indexes_repr,
    pretty_print,
    render_human_readable_nbytes,
    unindexed_dims_repr,
)
from xarray.core.formatting_html import (
    _get_indexes_dict,
    _obj_repr,
    attr_section,
    coord_section,
    datavar_section,
    dim_section,
)

from blue_ml.dataprocessing.utils import match_attrs_wildcard
from blue_ml.timeseries._mixins import (
    _BaseFunctionsMixin,
    _TSDataFormatMapperMixin,
    _DataPropertiesMixin,
)
from blue_ml._utils import warn
from blue_ml.timeseries._report import TimeseriesReport
from blue_ml.timeseries.plotting._plot import _Plotter
from blue_ml.timeseries.preprocessing import DatasetCollection, Dfs0Dataset
from blue_ml.timeseries.timeseries_data import TimeseriesData
from blue_ml.timeseries.timeseries_item import ItemAlias, ItemClass, TimeseriesItem

if sys.version_info < (3, 11):  # Self is not available in typing module before 3.11
    from typing_extensions import Self
else:
    from typing import Self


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


class Timeseries(_BaseFunctionsMixin, _TSDataFormatMapperMixin, _DataPropertiesMixin):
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
    _join_method = "outer"

    def __init__(
        self,
        data: Optional[Union[Timeseries, xr.Dataset]] = None,
        *,
        features: Optional[Union[mikeio.DataArray, pd.DataFrame, xr.Dataset]] = None,
        targets: Optional[Union[mikeio.DataArray, pd.DataFrame, xr.Dataset]] = None,
        attrs: Optional[Dict] = None,
        **kwargs,
    ):
        passed_attrs = attrs is not None
        if not passed_attrs:
            attrs = {}

        self._ds = self._load_data_from_similar_class(data)
        if isinstance(data, Timeseries):
            if passed_attrs and data.attrs is not None:
                warn(
                    "This type already contains attributes, so the passed 'attrs' argument will be ignored.",
                    UserWarning,
                )
                attrs = data.attrs
            self._copy_other_timeseries(data)
        else:
            self._initialize_empty_attributes()
            self._add_features_and_targets(features, targets)

        self.set_item_attrs(attrs)
        self.report = TimeseriesReport(self)
        self.plot = Timeseries.plotter(self)

    def _load_data_from_similar_class(
        self, data: Optional[Union[Timeseries, xr.Dataset]]
    ) -> xr.Dataset:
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

    def _add_features_and_targets(
        self,
        features: Optional[Union[mikeio.DataArray, pd.DataFrame, xr.Dataset]] = None,
        targets: Optional[Union[mikeio.DataArray, pd.DataFrame, xr.Dataset]] = None,
    ):
        if features is not None:
            self.add_features(features, overwrite=True)
        if targets is not None:
            self.add_targets(targets, overwrite=True)

    def _copy_other_timeseries(self, data: Timeseries):
        self.features = data.features
        self.targets = data.targets

    def _initialize_empty_attributes(self):
        self.features: Optional[TimeseriesData] = TimeseriesData._init_empty(
            ItemClass.FEATURE
        )
        self.targets: Optional[TimeseriesData] = TimeseriesData._init_empty(
            ItemClass.TARGET
        )

    def __getitem__(
        self, key: Union[str, Iterable]
    ) -> Union[Timeseries, TimeseriesData, TimeseriesItem]:
        if isinstance(key, str):
            return TimeseriesItem(self._ds, key)
        elif isinstance(key, Iterable):
            if len(key) == 1:
                return TimeseriesItem(self._ds, key[0])
            else:
                feature_names = list(set(self.features.names).intersection(set(key)))
                target_names = list(set(self.targets.names).intersection(set(key)))
                selected_names = feature_names + target_names

                features_as_df = self.features.to_dataframe()
                targets_as_df = self.targets.to_dataframe()

                if len(selected_names) > 0:
                    if self.attrs is not None:
                        selected_attrs = {
                            name_i: self.attrs[name_i] for name_i in selected_names
                        }
                    else:
                        selected_attrs = None
                    if len(feature_names) > 0 and len(target_names) > 0:
                        features_as_df = features_as_df.loc[:, feature_names]
                        targets_as_df = targets_as_df.loc[:, target_names]
                        return Timeseries(
                            features=features_as_df,
                            targets=targets_as_df,
                            attrs=selected_attrs,
                        )
                    elif len(target_names) == 0:
                        features_as_df = features_as_df.loc[:, feature_names].copy()
                        tsdata = TimeseriesData(
                            features_as_df, item_class=ItemClass.FEATURE
                        )
                        if selected_attrs is not None:
                            tsdata.attrs = selected_attrs
                        return tsdata
                    elif len(feature_names) == 0:
                        targets_as_df = targets_as_df.loc[:, target_names].copy()
                        tsdata = TimeseriesData(
                            targets_as_df, item_class=ItemClass.TARGET
                        )
                        if selected_attrs is not None:
                            tsdata.attrs = selected_attrs
                        return tsdata
                else:
                    raise ValueError("The passed variables are not found in Timeseries")

    def __iter__(self):
        self._pointer = 0
        return self

    def __next__(self):
        self._pointer += 1
        if self._pointer < (len(self.names) + 1):
            return self.to_dataframe().iloc[:, self._pointer - 1]
        raise StopIteration

    def __repr__(self) -> str:
        ds = self._ds

        nbytes_str = render_human_readable_nbytes(ds.nbytes)
        summary = [f"<blue_ml.Timeseries> Size: {nbytes_str}"]

        col_width = _calculate_col_width(ds.variables)
        max_rows = OPTIONS["display_max_rows"]

        dims_start = pretty_print("Dimensions:", col_width)
        dims_values = dim_summary_limited(
            ds, col_width=col_width + 1, max_rows=max_rows
        )
        summary.append(f"{dims_start}({dims_values})")

        if ds.coords:
            summary.append(
                coords_repr(ds.coords, col_width=col_width, max_rows=max_rows)
            )

        unindexed_dims_str = unindexed_dims_repr(ds.dims, ds.coords, max_rows=max_rows)
        if unindexed_dims_str:
            summary.append(unindexed_dims_str)

        summary.append(
            data_vars_repr(
                self.features._ds,
                col_width=col_width,
                max_rows=max_rows,
                title="Features",
            )
        )

        summary.append(
            data_vars_repr(
                self.targets._ds,
                col_width=col_width,
                max_rows=max_rows,
                title="Targets",
            )
        )

        display_default_indexes = _get_boolean_with_default(
            "display_default_indexes", False
        )
        xindexes = filter_nondefault_indexes(
            _get_indexes_dict(ds.xindexes), not display_default_indexes
        )
        if xindexes:
            summary.append(indexes_repr(xindexes, max_rows=max_rows))

        if ds.attrs:
            summary.append(attrs_repr(ds.attrs, max_rows=max_rows))

        return "\n".join(summary)

    def _repr_html_(self) -> str:
        """xr.core.formatting_html"""
        ds = self._ds
        obj_type = "blue_ml.Timeseries"
        header_components = [f"<div class='xr-obj-type'>{escape(obj_type)}</div>"]
        sections = [
            dim_section(ds),
            coord_section(ds.coords),
            datavar_section(self.features._ds, name="Features"),
            datavar_section(self.targets._ds, name="Targets"),
            attr_section(ds.attrs),
        ]

        return _obj_repr(ds, header_components, sections)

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
        ds = self._ds.copy()

        for name in self.features.names:
            ds[name].attrs.update({"_vartype": ItemClass.FEATURE.name.lower()})
        for name in self.targets.names:
            ds[name].attrs.update({"_vartype": ItemClass.TARGET.name.lower()})

        # Convert any dict-type attributes to strings for netCDF compatibility
        for var in ds.data_vars:
            for attr_key, attr_val in ds[var].attrs.items():
                if isinstance(attr_val, dict):
                    ds[var].attrs[attr_key] = str(attr_val)
        for attr_key, attr_val in ds.attrs.items():
            if isinstance(attr_val, dict):
                ds.attrs[attr_key] = str(attr_val)

        ds.to_netcdf(filename)

        # if ".nc" not in filename:
        #     filename = filename + ".nc"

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
            target_names=self.targets.names,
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
                return self.features is not None and name in self.features.names
            elif item_class == ItemClass.TARGET:
                return self.targets is not None and name in self.targets.names
            else:
                raise ValueError("Invalid item class")

    @classmethod
    def from_index_and_values(
        cls,
        values: np.ndarray,
        index: Union[pd.Index, pd.DatetimeIndex],
        target_names: Union[str, List[str]],
        column_names: List[str],
        attrs: Optional[Dict] = None,
    ) -> Self:
        if isinstance(target_names, str):
            target_names = [target_names]
        if not all([isinstance(s, str) for s in target_names]):
            raise ValueError(
                "'target_names' should be passed as a string or list of strings."
            )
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
        target_names: Union[str, List[str]],
        attrs: Optional[Dict] = None,
    ) -> Self:
        return cls.from_index_and_values(
            values=df.values,
            index=df.index,
            target_names=target_names,
            column_names=df.columns.to_list(),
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

        def classify_item_names(which: ItemClass):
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

        target_names, non_target_names = classify_item_names(ItemClass.TARGET)
        feature_names, non_feature_names = classify_item_names(ItemClass.FEATURE)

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

        for darts_attr_key in ["static_covariates", "hierarchy", "metadata"]:
            if darts_attr_key in ds.attrs:
                ds.attrs.pop(darts_attr_key)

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
            if collection.varname_generator is None:
                return filename
            else:
                return collection.varname_generator(filename)

        def renamer_dict(md: Dfs0Dataset) -> Dict:
            variable_names = md.data.names
            item_names = [
                ItemAlias(varname, write_alias(md.filename)).name
                for varname in variable_names
            ]
            return {key: value for key, value in zip(variable_names, item_names)}

        def set_target_dataset(
            datasets: List[Dfs0Dataset],
        ) -> Tuple[Dfs0Dataset, List[Dfs0Dataset]]:
            is_target = [md.filename == target_filename for md in datasets]

            assert sum(is_target) == 1, "There needs to be exactly one target dataset"
            idx_ref = np.where(is_target)[0][0]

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

    def set_item_attrs(self, new_attrs: Dict[str, dict]) -> None:
        """Set metadata for items in Timeseries."""

        self._ds.attrs.update(new_attrs)
        if isinstance(new_attrs, dict):
            if self.features is not None:
                feature_attrs = {
                    k: v for k, v in new_attrs.items() if k in self.features.names
                }
                self.features.update_item_attrs(feature_attrs)

            if self.targets is not None:
                target_attrs = {
                    k: v for k, v in new_attrs.items() if k in self.targets.names
                }
                self.targets.update_item_attrs(target_attrs)
        else:
            raise ValueError("attrs must be a dictionary")

    @property
    def attrs(self) -> dict[str, dict]:
        return self.features.attrs | self.targets.attrs

    def to_dataframe(self) -> pd.DataFrame:
        df_out = self._ds.to_dataframe()
        feature_cols = [
            col for col in df_out.columns if self.contains_item(col, ItemClass.FEATURE)
        ]
        target_cols = [
            col for col in df_out.columns if self.contains_item(col, ItemClass.TARGET)
        ]
        if len(feature_cols + target_cols) > 0:
            midx = [("Features", col) for col in feature_cols] + [
                ("Targets", col) for col in target_cols
            ]
            # The variables from _ds might be scrambled, so we need to make sure that
            # we match values with columns
            df_out = df_out.loc[:, feature_cols + target_cols].copy()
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
                        warn(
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

        attrs = {var: self[var].attrs for var in self.names}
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
        ts = self.copy()
        ts._ds = ts._ds.dropna(dim="time", how=how, thresh=thresh)
        ts._reset_targets_features()

        return ts

    def _reset_targets_features(self):
        """TODO: improve Timeseries vs TimeseriesData dependancies.
        Solves an  issue whewre features/targets._ds does not reflect Timeseries._ds"""
        if not self.features.is_empty:
            new_features = self._ds[self.features.names]
            self.features = TimeseriesData(new_features, ItemClass.FEATURE)
        if not self.targets.is_empty:
            new_targets = self._ds[self.targets.names]
            self.targets = TimeseriesData(new_targets, ItemClass.TARGET)

    def _validate_data(self):
        ts_data = self._ds.copy()
        features_is_none = self.features is None or self.features.is_empty
        targets_is_none = self.targets is None or self.targets.is_empty

        if self.is_empty:
            return None

        if not features_is_none and not targets_is_none:
            features_data = self.features._ds.copy()
            targets_data = self.targets._ds.copy()
            combined_data = features_data.merge(targets_data, join=self._join_method)
        elif features_is_none and not targets_is_none:
            combined_data = self.targets._ds.copy()
        elif not features_is_none and targets_is_none:
            combined_data = self.features._ds.copy()
        else:
            raise ValueError(
                "Both features and targets are empty: there is nothing to validate."
            )

        if not ts_data.equals(combined_data):
            raise ValueError("TimeseriesData does not match Timeseries Dataset")

    def _add_items(
        self,
        data: xr.Dataset,
        item_class: ItemClass,
        attrs: Optional[Dict] = None,
        overwrite: bool = False,
    ):
        """Non-public method to add features or targets to the dataset"""

        def drop_exisiting_vars(names_already_present: List[str]):
            """Create list of new names to add to the dataset"""
            if len(names_already_present) > 0:
                if overwrite:
                    self.drop(names_already_present, inplace=True)
                else:
                    raise ValueError(
                        f"'{names_already_present}' already exist in dataset, and 'overwrite' is set to {overwrite}."
                    )

        def create_name_lists():
            """Important to preserve order of names"""
            existing_names = list(self.names)  # TODO: check if self.names suffice
            incoming_item_names = list(data.data_vars)
            names_already_present = [
                name for name in existing_names if name in incoming_item_names
            ]

            return names_already_present, incoming_item_names

        def merge_new_data_and_store(data: xr.Dataset):
            """Merge new data with existing data and store it"""
            if not self.is_empty:
                if self.n_time != len(data.time):
                    warn(f"Time length mismatch: {self.n_time} != {len(data.time)}.")
                data = xr.merge(
                    [data, self._ds],
                    join=self._join_method,
                    compat="override",
                    combine_attrs="drop_conflicts",
                )
            self._ds = self._load_data_from_similar_class(data)

        def update_timeseries_data(data: xr.Dataset):
            if item_class == ItemClass.TARGET:
                if self.targets is not None:
                    new_names = [
                        name
                        for name in data.data_vars
                        if name not in self.targets.names
                    ]
                    data = self._ds[self.targets.names + new_names]
                self.targets = TimeseriesData(data, item_class)

            elif item_class == ItemClass.FEATURE:
                if self.features is not None:
                    new_names = [
                        name
                        for name in data.data_vars
                        if name not in self.features.names
                    ]
                    data = self._ds[self.features.names + new_names]
                self.features = TimeseriesData(data, item_class)

        def sort_ds_variable_names():
            feature_names, target_names = [], []
            if self.features is not None:
                feature_names = self.features.names
            if self.targets is not None:
                target_names = self.targets.names
            self._ds = self._ds[feature_names + target_names]

        def set_data_attrs(
            data: Union[xr.Dataset, xr.DataArray], attrs: Dict[str, Any]
        ) -> Dict:
            data_attrs = {var: data[var].attrs for var in data.data_vars}
            if len(attrs) > 0:
                vars_in_attrs = set(attrs.keys()).intersection(set(data.data_vars))
                if vars_in_attrs == {}:
                    # Option 1: passed attrs apply to all variables in data (attrs.keys() does not intersect with data.data_vars)
                    for k in data_attrs.keys():
                        data_attrs[k].update(attrs)
                else:
                    # Option 2: passed attrs are specified per variable
                    for var in vars_in_attrs:
                        data_attrs[var].update(attrs[var])
            return data_attrs

        names_already_present, incoming_item_names = create_name_lists()
        drop_exisiting_vars(names_already_present)
        merge_new_data_and_store(data[incoming_item_names])
        update_timeseries_data(data)
        sort_ds_variable_names()

        if attrs is None:
            attrs = {}
        matched_attrs = match_attrs_wildcard(attrs, incoming_item_names)
        data_attrs = set_data_attrs(data, matched_attrs)

        self.set_item_attrs(data_attrs)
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
        overwrite: bool = False,
    ):
        data = self._type_to_ds(data, names=names, time=time)
        self._add_items(
            data,
            item_class=ItemClass.FEATURE,
            attrs=attrs,
            overwrite=overwrite,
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
        overwrite: bool = False,
    ):
        data = self._type_to_ds(data, names=names, time=time)
        self._add_items(
            data,
            item_class=ItemClass.TARGET,
            attrs=attrs,
            overwrite=overwrite,
        )

    def drop(ts, names: Union[str, List[str]], inplace: bool = False) -> Timeseries:
        # As per https://github.com/DHI/blue_ml/issues/25, currently target/feature names are handled independantly of the data
        if not inplace:
            ts = ts.copy()
        ts._ds = ts._ds.drop_vars(names)

        if ts.features is not None:
            features_to_keep = [
                num for num in ts.features.names if num in ts._ds.data_vars
            ]
            features_to_drop = set(ts.features.names).difference(set(features_to_keep))
            if len(features_to_drop) > 0:
                ts.features = ts.features.drop(features_to_drop)

        if ts.targets is not None:
            targets_to_keep = [
                num for num in ts.targets.names if num in ts._ds.data_vars
            ]
            targets_to_drop = set(ts.targets.names).difference(set(targets_to_keep))
            if len(targets_to_drop) > 0:
                ts.targets = ts.targets.drop(targets_to_drop)

        ts._validate_data()
        if not inplace:
            return ts

    def sel(
        self,
        indexers=None,
        method: Optional[str] = None,
        tolerance: Optional[Union[int, float, Sequence[int, float]]] = None,
        drop: Optional[bool] = False,
        **indexers_kwargs,
    ) -> Timeseries:
        ds = self._ds.sel(
            indexers=indexers,
            method=method,
            tolerance=tolerance,
            drop=drop,
            **indexers_kwargs,
        )
        ts_out = Timeseries()
        if not self.features.is_empty:
            ts_out.add_features(ds[self.features.names])
        if not self.targets.is_empty:
            ts_out.add_targets(ds[self.targets.names])
        return ts_out

    def isel(
        self,
        indexers=None,
        drop: Optional[bool] = False,
        missing_dims="raise",
        **indexers_kwargs,
    ) -> Timeseries:
        ds = self._ds.isel(
            indexers=indexers, drop=drop, missing_dims=missing_dims, **indexers_kwargs
        )
        ts_out = Timeseries()
        if not self.features.is_empty:
            ts_out.add_features(ds[self.features.names])
        if not self.targets.is_empty:
            ts_out.add_targets(ds[self.targets.names])
        return ts_out

    def split(
        self,
        locations: Sequence[float] = [0.7, 0.9],
        incl_start: bool = True,
        incl_end: bool = True,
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
        return len(self.features.names)

    @property
    def n_targets(self) -> int:
        return len(self.targets.names)

    @property
    def n_items(self) -> int:
        return len(self.names)

    @property
    def n_time(self) -> int:
        return len(self._ds.time)

    @property
    def values(self) -> np.ndarray:
        return self.to_dataframe().values

    @values.setter
    def values(self, values: np.ndarray) -> None:
        for i, data_var in enumerate(self.names):
            self._ds[data_var].values = values[:, i]

        # Propagate changes to features and targets
        self._reset_targets_features()

    @property
    def names(self) -> List[str]:
        if self.is_empty:
            return []
        else:
            return self.to_dataframe().columns.droplevel(level=0).tolist()

    @property
    def _names_by_class(self):
        return {
            ItemClass.FEATURE.name: list(self.features.names),
            ItemClass.TARGET.name: list(self.targets.names),
        }

    @property
    def is_classified(self) -> bool:
        """We say a Timeseries is classified if its items have been classified as targets or features"""
        features_are_defined = self.features is not None
        targets_are_defined = self.targets is not None
        assert features_are_defined, "Features are not defined"
        assert targets_are_defined, "Targets are not defined"
        self._validate_data()
        return targets_are_defined and features_are_defined

    def rename(self, renamer_dict: Dict[str, str]) -> Timeseries:
        ts = self.copy()
        # If name exists as a key in renamer_dict, get(...) returns the corresponding value.
        # Otherwise, it returns the original name as a fallback.
        ts._ds = ts._ds.rename_vars(
            {name: renamer_dict.get(name, name) for name in ts._ds.data_vars}
        )
        # Currently, features/targets are not dynamicly linked in the dataset
        if ts.features is not None:
            ts.features = ts.features.rename(renamer_dict)
        if ts.targets is not None:
            ts.targets = ts.targets.rename(renamer_dict)

        ts._validate_data()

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
                    variable_has_attribute = attr_key in self[varname].attrs
                    attribute_equals_value = vi == self[varname].attrs[attr_key]
                    if variable_has_attribute and attribute_equals_value:
                        items.append(varname)
        return items

    def get_item_alias(self, item_name: str) -> ItemAlias:
        return ItemAlias.from_variable_name(name=item_name)

    def sel_from_attrs(self, **attr_equals) -> Timeseries:
        name_list = self.get_item_names_from_attrs(**attr_equals)
        return self[name_list]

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

        self.set_item_attrs({to_item.name: new_attributes})

    def set_multihorizon_target(self, horizon: int) -> Timeseries:
        horizon += 1
        n_timesteps = self.n_time

        if self.n_targets > 1:
            # Currently, we can only expand from a single variable output
            return self
        else:
            target_name = self.targets.names[0]
            target_attrs = self[target_name].attrs
            target_item = ItemAlias.from_variable_name(name=target_name)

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
            new_attrs = {cn: target_attrs for cn in column_names}

            ts = self.sel(time=dfcast.index).copy()
            ts.add_targets(data=dfcast.iloc[:, 1:], attrs=new_attrs)
            ts._validate_data()
            return ts
