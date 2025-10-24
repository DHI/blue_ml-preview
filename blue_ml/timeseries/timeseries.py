"""Core Timeseries class implementation."""
from __future__ import annotations

import os

os.environ["DARTS_CONFIGURE_MATPLOTLIB"] = "0"

import sys
from html import escape
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    overload,
)

import mikeio
import numpy as np
import pandas as pd
import xarray as xr
from darts.timeseries import (  # type: ignore[import-untyped]
    TimeSeries as DartsTimeSeries,
)
from darts.utils.missing_values import (  # type: ignore[import-untyped]
    fill_missing_values,
)
from xarray.core.formatting import (
    _calculate_col_width,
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
from xarray.core.options import OPTIONS, _get_boolean_with_default

from blue_ml.dataprocessing.utils import match_attrs_wildcard
from blue_ml.timeseries._mixins import (
    _BaseFunctionsMixin,
    _DataPropertiesMixin,
    _TSDataFormatMapperMixin,
)
from blue_ml.timeseries._report import TimeseriesReport
from blue_ml.timeseries.plotting._plot import _Plotter
from blue_ml.timeseries.preprocessing import DatasetCollection, Dfs0Dataset
from blue_ml.timeseries.timeseries_data import TimeseriesData
from blue_ml.timeseries.timeseries_item import (
    ItemAlias,
    ItemClass,
    TimeseriesItem,
)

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


def _find_names_by_attr(
    ds: xr.Dataset | xr.DataArray, attrs: dict[str, str]
) -> List[str]:
    """For a given ds object, select the items that have the specified attributes.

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
    attrs = match_attrs_wildcard(attrs, list(ds.data_vars))

    items: List[str] = []
    for varname in ds.data_vars:
        for attr_key, attr_value in attrs.items():
            if attr_key in ds[varname].attrs:  # Variable has attribute
                if attr_value == ds[varname].attrs[attr_key]:  # Attribute matches value
                    items.append(str(varname))
    return items


class Timeseries(_BaseFunctionsMixin, _TSDataFormatMapperMixin, _DataPropertiesMixin):
    """Xarray based timeseries data structure with features and targets.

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
    _join_method: Literal["outer", "inner", "left", "right", "exact", "override"] = (
        "outer"
    )

    def __init__(
        self,
        data: Optional[xr.Dataset] = None,
        *,
        features: Optional[
            Union[
                str,
                List[str],
                Dict[str, str],
                TimeseriesData,
                mikeio.DataArray,
                mikeio.Dataset,
                pd.DataFrame,
                pd.Series,
                xr.Dataset,
                xr.DataArray,
            ]
        ],
        targets: Optional[
            Union[
                str,
                List[str],
                Dict[str, str],
                TimeseriesData,
                mikeio.DataArray,
                mikeio.Dataset,
                pd.DataFrame,
                pd.Series,
                xr.Dataset,
                xr.DataArray,
            ]
        ] = None,
        item_attrs: Optional[Dict] = None,
        global_attrs: Optional[Dict] = None,
    ):
        def _get_item_names(
            match: Optional[Union[str, List[str], Dict[str, Any]]],
        ) -> List[str]:
            """Function to retrieve names based on either a list of strings or attrs."""
            if data is None:
                raise ValueError("'data' should not be empty.")

            if match is None:
                return []
            elif isinstance(match, Dict):
                match = _find_names_by_attr(data, match)
            elif isinstance(match, str):
                match = [match]

            return match

        def prepare_item_attrs(
            attrs: Dict[str, Any], other_attrs: Dict[str, Any], names: List[str]
        ) -> Dict[str, Any]:
            contains_wildcards = any("*" in k for k in attrs.keys())
            if contains_wildcards:
                attrs = match_attrs_wildcard(attrs, names)

            # We check if the passed attributes are defined by item or apply to all
            all_keys_are_names = set(attrs.keys()).issubset(set(names))
            some_keys_are_names = len(set(attrs.keys()).intersection(set(names))) > 0
            if some_keys_are_names and (not all_keys_are_names):
                raise ValueError(
                    "'item_attrs' should be specified per item (including wildcards) or without any item as key."
                )

            if not all_keys_are_names:  # The attrs will be applied to all items
                attrs = {key: attrs for key in names}

            shared_keys = set(other_attrs.keys()).intersection(attrs.keys())
            if len(shared_keys) > 0:
                for var in shared_keys:
                    attrs[var].update(other_attrs.pop(var))
            attrs.update(other_attrs)

            return attrs

        def transform_data_and_get_attrs(
            tsdata: Union[
                TimeseriesData,
                mikeio.DataArray,
                mikeio.Dataset,
                pd.DataFrame,
                pd.Series,
                xr.Dataset,
                xr.DataArray,
            ],
        ) -> Tuple[pd.DataFrame, Dict]:
            # TODO: improve so we do not need to convert to DataFrame
            # Currently, TimeseriesData objects cannot be initialized passing another
            # TimeseriesData object, so we transform to df

            attrs_by_item: Dict = {}
            if not isinstance(tsdata, pd.DataFrame):
                try:
                    # Check if it's an xarray Dataset with data_vars
                    if isinstance(tsdata, xr.Dataset):
                        attrs_by_item = {
                            str(var): tsdata[var].attrs for var in tsdata.data_vars
                        }
                except (AttributeError, TypeError):
                    pass
                try:
                    # Try to get global attrs from xarray or mikeio objects
                    if hasattr(tsdata, "attrs"):
                        attrs_by_item = dict(tsdata.attrs)  # type: ignore[attr-defined]
                except (AttributeError, TypeError):
                    pass
                if isinstance(tsdata, pd.Series):
                    tsdata = tsdata.to_frame()
                else:
                    # Use type ignore for the diverse types that all have to_dataframe
                    tsdata = tsdata.to_dataframe()  # type: ignore[attr-defined]
            return tsdata, attrs_by_item

        def extract_features_and_targets(
            data: Optional[xr.Dataset],
            features: Optional[
                Union[
                    str,
                    List[str],
                    Dict[str, str],
                    TimeseriesData,
                    mikeio.DataArray,
                    mikeio.Dataset,
                    pd.DataFrame,
                    pd.Series,
                    xr.Dataset,
                    xr.DataArray,
                ]
            ],
            targets: Optional[
                Union[
                    str,
                    List[str],
                    Dict[str, str],
                    TimeseriesData,
                    mikeio.DataArray,
                    mikeio.Dataset,
                    pd.DataFrame,
                    pd.Series,
                    xr.Dataset,
                    xr.DataArray,
                ]
            ],
        ) -> Tuple[
            Union[pd.DataFrame, xr.Dataset],
            Union[pd.DataFrame, xr.Dataset],
            Dict[str, Dict],
            Dict[str, Any],
        ]:
            by_item_types = (Dict, str, List)
            by_data_types = (
                pd.DataFrame,
                pd.Series,
                TimeseriesData,
                mikeio.DataArray,
                mikeio.Dataset,
                xr.DataArray,
                xr.Dataset,
            )

            global_attrs: Dict[str, Any] = {}

            data_is_passed = (
                (data is not None)
                and isinstance(features, by_item_types)
                and isinstance(targets, by_item_types)
            )
            features_and_targets_only = (
                (data is None)
                and isinstance(features, by_data_types)
                and isinstance(targets, by_data_types)
            )

            if data_is_passed:
                # Type narrowing: we know data is not None and features/targets are by_item_types here
                assert (
                    data is not None
                ), "data should not be None in data_is_passed branch"
                assert isinstance(features, (Dict, str, List)), "Type narrowing failed"
                assert isinstance(targets, (Dict, str, List)), "Type narrowing failed"

                feature_names = _get_item_names(features)
                target_names = _get_item_names(targets)

                all_names = feature_names + target_names
                all_names_in_data = all([name in data.data_vars for name in all_names])

                if all_names_in_data:
                    features_result = data[feature_names]
                    targets_result = data[target_names]
                else:
                    raise ValueError("Not all names found in data")

                global_attrs.update(data.attrs)
                attrs_by_item = {var: data[var].attrs for var in all_names}

                return features_result, targets_result, attrs_by_item, global_attrs

            elif features_and_targets_only:
                # Type narrowing: we know features and targets are by_data_types here
                assert isinstance(features, by_data_types), "Type narrowing failed"
                assert isinstance(targets, by_data_types), "Type narrowing failed"

                try:
                    # Safe attribute access with hasattr check
                    features_attrs = getattr(features, "attrs", {})
                    targets_attrs = getattr(targets, "attrs", {})
                    if features_attrs and targets_attrs:
                        global_attrs.update(features_attrs | targets_attrs)
                except (AttributeError, TypeError):
                    pass

                features_df, feature_attrs_by_item = transform_data_and_get_attrs(
                    features
                )  # type: ignore[arg-type]
                targets_df, target_attrs_by_item = transform_data_and_get_attrs(targets)  # type: ignore[arg-type]

                feature_names = list(features_df.columns)
                target_names = list(targets_df.columns)

                all_names = feature_names + target_names
                attrs_by_item = feature_attrs_by_item | target_attrs_by_item

                return features_df, targets_df, attrs_by_item, global_attrs

            else:
                raise ValueError(
                    f"Timeseries can only be initialized in two ways: passing 'data', and 'features'/'targets' as one of {by_item_types} or 'features'/'targets' as {by_data_types} and 'data' as None"
                )

        features, targets, _item_attrs, _global_attrs = extract_features_and_targets(
            data, features, targets
        )

        # At this point, features and targets are valid data types for TimeseriesData
        self.features = TimeseriesData(features, ItemClass.FEATURE)  # type: ignore[arg-type]
        self.targets = TimeseriesData(targets, ItemClass.TARGET)  # type: ignore[arg-type]

        if global_attrs is None:
            global_attrs = {}
        global_attrs.update(_global_attrs)
        self.global_attrs = global_attrs.copy()

        if item_attrs is None:
            item_attrs = {}
        item_attrs = prepare_item_attrs(item_attrs, _item_attrs, self.names)
        self.set_item_attrs(item_attrs)

        self.report = TimeseriesReport(self)
        self.plot = Timeseries.plotter(self)

    def _get_single_item(self, item: str) -> TimeseriesItem:
        try:
            result = self.features[item]
            # When accessing with a string key, features[item] should return TimeseriesItem
            assert isinstance(
                result, TimeseriesItem
            ), f"Expected TimeseriesItem, got {type(result)}"
            return result
        except KeyError:
            pass
        try:
            result = self.targets[item]
            # When accessing with a string key, targets[item] should return TimeseriesItem
            assert isinstance(
                result, TimeseriesItem
            ), f"Expected TimeseriesItem, got {type(result)}"
            return result
        except KeyError:
            pass
        raise KeyError(f"'{item}' not found in Timeseries")

    @overload
    def __getitem__(self, key: str) -> TimeseriesItem: ...

    @overload
    def __getitem__(self, key: Iterable) -> Union[TimeseriesData, TimeseriesItem]: ...

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._get_single_item(key)
        else:
            try:
                features = self.features[key]  # All selected_names are features
            except KeyError:
                features = None

            try:
                targets = self.targets[key]  # All selected_names are targets
            except KeyError:
                targets = None

            if (targets is not None) and (features is None):
                return targets
            elif (targets is None) and (features is not None):
                return features
            elif (targets is not None) and (features is not None):
                # Both features and targets are found - ensure they are TimeseriesData
                from blue_ml.timeseries.timeseries_data import TimeseriesData

                assert isinstance(
                    features, TimeseriesData
                ), f"Expected TimeseriesData for features, got {type(features)}"
                assert isinstance(
                    targets, TimeseriesData
                ), f"Expected TimeseriesData for targets, got {type(targets)}"
                return type(self)(
                    features=features,
                    targets=targets,
                    item_attrs=self.attrs,
                )
            else:
                raise KeyError(
                    "None of the passed variables are not found in Timeseries"
                )

    def __iter__(self):
        self._pointer = 0
        return self

    def __next__(self):
        self._pointer += 1
        if self._pointer < (len(self.names) + 1):
            return self.to_dataframe().iloc[:, self._pointer - 1]
        raise StopIteration

    def __repr__(self) -> str:
        ds = self.as_xarray()

        nbytes_str = render_human_readable_nbytes(ds.nbytes)
        summary = [f"<blue_ml.Timeseries> Size: {nbytes_str}"]

        col_width = _calculate_col_width(ds.variables)
        max_rows = OPTIONS["display_max_rows"]

        dims_start = pretty_print("Dimensions:", col_width)
        dims_values = dim_summary_limited(
            ds.sizes, col_width=col_width + 1, max_rows=max_rows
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
                self.features.to_dataset(),
                col_width=col_width,
                max_rows=max_rows,
                title="Features",
            )
        )

        summary.append(
            data_vars_repr(
                self.targets.to_dataset(),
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
        """xr.core.formatting_html."""
        ds = self.as_xarray()

        obj_type = "blue_ml.Timeseries"
        header_components = [f"<div class='xr-obj-type'>{escape(obj_type)}</div>"]
        sections = [
            dim_section(ds),
            coord_section(ds.coords),
            datavar_section(self.features.to_dataset(), name="Features"),
            datavar_section(self.targets.to_dataset(), name="Targets"),
            attr_section(ds.attrs),
        ]

        return _obj_repr(ds, header_components, sections)

    @property
    def is_valid_for_ml(self) -> bool:
        """Check if the dataset is valid for ML use.

        see `self.report` for details

        Returns
        -------
        bool
            True if valid, False otherwise
        """
        return self.report.warnings.is_valid

    @classmethod
    def read(
        cls, filename: str, force_unspecified: Union[None, str] = None, **xr_kwargs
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
        try:
            ds = xr.open_dataset(filename, **xr_kwargs)
        except RuntimeError as e:
            # Handle NETCDF3 files that may have been written with scipy backend
            # The netCDF4 backend may complain about endian encoding in NETCDF3 files
            if "only endian='native' allowed for NETCDF3 files" in str(e):
                ds = xr.open_dataset(filename, engine="scipy", **xr_kwargs)
            else:
                raise

        # Validate force_unspecified parameter
        if force_unspecified is not None and force_unspecified not in [
            "target",
            "feature",
        ]:
            raise ValueError("force_unspecified must be 'target' or 'feature'")

        # Default to 'feature' if None and cast to appropriate literal type
        if force_unspecified is None:
            validated_force_unspecified: Literal["target", "feature"] = "feature"
        else:
            validated_force_unspecified = force_unspecified  # type: ignore[assignment]

        return cls.from_dataset(ds, force_unspecified=validated_force_unspecified)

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

        ds = self.as_xarray()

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

        if filename.split(".")[-1] != "nc":
            filename = filename + ".nc"

        # Write - try netCDF4 engine first, fall back to scipy if it fails
        try:
            ds.to_netcdf(filename, engine="netcdf4", **kwargs)
        except RuntimeError as e:
            if "NetCDF: HDF error" in str(e):
                # Fall back to scipy engine when netCDF4/HDF5 compatibility issues occur
                # The scipy backend doesn't accept encoding parameters except _FillValue
                # So we clear all encoding from variables to let scipy handle it
                ds_clean = ds.copy(deep=True)
                for var in ds_clean.variables:
                    ds_clean[var].encoding.clear()
                ds_clean.to_netcdf(filename, engine="scipy", format="NETCDF3_64BIT")
            else:
                raise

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
        # Type checkers expect Self, but we're returning the same class type
        from typing import cast

        return cast(Self, ts)

    def contains_item(
        self,
        name: str,
        item_class: Optional[Union[ItemClass, Literal["target", "feature"]]] = None,
    ) -> bool:
        """
        Check if an item with the given name exists in the timeseries.

        Parameters
        ----------
        name : str
            Name of the item to check.
        item_class : ItemClass or {'target', 'feature'} or None, optional
            Limit search to specific item class. If None, search all items.
            Default is None.

        Returns
        -------
        bool
            True if item exists, False otherwise.
        """
        if item_class is None:
            return name in self.names
        else:
            item_class = _parse_item_class(item_class)
            if item_class == ItemClass.FEATURE:
                return self.features.contains_item(name)
            elif item_class == ItemClass.TARGET:
                return self.targets.contains_item(name)

    @classmethod
    def from_index_and_values(
        cls,
        values: np.ndarray,
        index: Union[pd.Index, pd.DatetimeIndex],
        target_names: Union[str, List[str]],
        column_names: List[str],
        attrs: Optional[Dict] = None,
    ) -> Self:
        """
        Create Timeseries from array values and index.

        Parameters
        ----------
        values : np.ndarray
            2D array of values with shape (time, columns).
        index : pd.Index or pd.DatetimeIndex
            Time index for the data.
        target_names : str or list of str
            Names of target variables (must be in column_names).
        column_names : list of str
            Names for all columns in values array.
        attrs : dict or None, optional
            Attributes for the items. Default is None.

        Returns
        -------
        Timeseries
            New Timeseries object.

        Raises
        ------
        ValueError
            If target_names is not a string or list of strings.
        """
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
        return cls(
            features=data[column_names], targets=data[target_names], item_attrs=attrs
        )

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        target_names: Union[str, List[str]],
        attrs: Optional[Dict] = None,
    ) -> Self:
        """
        Create Timeseries from pandas DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with time index and feature/target columns.
        target_names : str or list of str
            Names of target columns.
        attrs : dict or None, optional
            Attributes for the items. Default is None.

        Returns
        -------
        Timeseries
            New Timeseries object.
        """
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
        """Convert xarray.Dataset to Timeseries.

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
            parsed_force_unspecified = _parse_item_class(force_unspecified)
            unspecified_names = list(
                set(non_target_names).symmetric_difference(non_feature_names)
            )
            if parsed_force_unspecified == ItemClass.FEATURE:
                feature_names += unspecified_names
            elif parsed_force_unspecified == ItemClass.TARGET:
                target_names += unspecified_names
            else:
                raise ValueError("Unsupported item class")

        return cls(features=ds[feature_names], targets=ds[target_names])

    @classmethod
    def from_darts(
        cls,
        ts: DartsTimeSeries,
        feature_names: List[str],
        target_names: List[str],
        attrs: Optional[Dict] = None,
    ) -> Self:
        ds = ts._xa.to_dataset("component").isel({"sample": 0})
        return cls(
            features=ds[feature_names], targets=ds[target_names], item_attrs=attrs
        )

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
            if md.data is None:
                raise ValueError(
                    f"Dataset {md.filename} has not been read yet. Call .read() first."
                )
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
            other_ds = [ds for i, ds in enumerate(datasets) if i != idx_ref]

            if target_ds.data is None:
                raise ValueError(
                    f"Target dataset {target_ds.filename} has not been read yet. Call .read() first."
                )
            target_ds.data = target_ds.data[[target_variable]]
            target_ds.data = target_ds.data.rename(renamer_dict(target_ds))

            return target_ds, other_ds

        def assemble_timeseries(
            target_ds: Dfs0Dataset, global_ds: List[Dfs0Dataset]
        ) -> Timeseries:
            if global_ds[0].data is None:
                raise ValueError(
                    f"Dataset {global_ds[0].filename} has not been read yet. Call .read() first."
                )
            ts = cls(
                features=global_ds[0].data.rename(renamer_dict(global_ds[0])),
                targets=target_ds.data,
            )
            for md in global_ds[1:]:
                if md.data is None:
                    raise ValueError(
                        f"Dataset {md.filename} has not been read yet. Call .read() first."
                    )
                ts.add_features(md.data.rename(renamer_dict(md)))
            return ts

        target_ds, other_ds = set_target_dataset(collection.datasets)
        ts = assemble_timeseries(target_ds, other_ds)

        # Type checkers expect Self, but we're returning the same class type
        from typing import cast

        return cast(Self, ts)

    def set_item_attrs(self, new_attrs: Dict[str, dict]) -> None:
        """Set metadata for items in Timeseries."""
        feature_attrs = {k: v for k, v in new_attrs.items() if k in self.features.names}
        self.features.update_item_attrs(feature_attrs)

        target_attrs = {k: v for k, v in new_attrs.items() if k in self.targets.names}
        self.targets.update_item_attrs(target_attrs)

    @property
    def attrs(self) -> dict[str, dict]:
        return self.features.attrs | self.targets.attrs

    def as_xarray(self) -> xr.Dataset:
        features = self.features.to_dataset()
        targets = self.targets.to_dataset()

        return xr.merge([features, targets])

    @property
    def names(self) -> List[str]:
        return self.features.names + self.targets.names

    def fill_missing_values(
        self, fill: Union[str, float] = "auto", **interpolate_kwargs
    ):
        """
        Fills missing values in the provided time series.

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
        features_as_darts_ts = self.features.to_darts()
        targets_as_darts_ts = self.targets.to_darts()
        darts_ts = features_as_darts_ts.concatenate(
            targets_as_darts_ts, axis="component"
        )

        return Timeseries.from_darts(
            fill_missing_values(darts_ts, fill=fill, **interpolate_kwargs),
            feature_names=self.features.names,
            target_names=self.targets.names,
            attrs=self.attrs,
        )

    def gaps(self, mode="all") -> Tuple[pd.DataFrame, pd.DataFrame]:
        # TODO: unify gaps
        features_gaps = self.features.gaps(mode)
        targets_gaps = self.targets.gaps(mode)
        return features_gaps, targets_gaps

    def dropna(self, how: Literal["any", "all"] = "any", thresh: "int | None" = None):
        """
        Drop missing values.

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
        ds_without_na = ts.as_xarray().dropna(dim="time", how=how, thresh=thresh)
        return Timeseries(
            data=ds_without_na,
            features=self.features.names,
            targets=self.targets.names,
            item_attrs=self.attrs,
        )

    def _add_items(
        self,
        data: xr.Dataset,
        item_class: ItemClass,
        attrs: Optional[Dict] = None,
        overwrite: bool = False,
    ):
        """Non-public method to add features or targets to the dataset."""

        def create_item_lists():
            """Important to preserve order of names."""
            incoming_item_names = list(data.data_vars)
            names_already_present = [
                name for name in self.names if name in incoming_item_names
            ]

            return names_already_present, incoming_item_names

        def overwrite_items(items):
            if len(items) > 0:
                if overwrite:
                    for item in items:
                        self[item] = data[item].values.ravel()
                else:
                    raise ValueError(
                        f"'{items}' already exist in data, and 'overwrite' is set to {overwrite}."
                    )

            return xr.merge(
                [data, self.as_xarray()],
                join=self._join_method,
                compat="override",
                combine_attrs="drop_conflicts",
            )

        def update_timeseries_data(new: xr.Dataset):
            if item_class == ItemClass.TARGET:
                self.targets.add_items(new)
            elif item_class == ItemClass.FEATURE:
                self.features.add_items(new)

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

        present_items, incoming_items = create_item_lists()
        overwrite_items(present_items)
        update_timeseries_data(data[incoming_items])

        if attrs is None:
            attrs = {}
        matched_attrs = match_attrs_wildcard(attrs, incoming_items)
        data_attrs = set_data_attrs(data, matched_attrs)
        self.set_item_attrs(data_attrs)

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
        time: Optional[pd.DatetimeIndex] = None,
        attrs: Optional[Dict] = None,
        overwrite: bool = False,
    ):
        data = self._type_to_ds(data, names=names, time=time)
        # _type_to_ds should always return xr.Dataset
        assert isinstance(data, xr.Dataset), "Expected _type_to_ds to return xr.Dataset"
        overlapping_targets = set(data.data_vars).intersection(set(self.targets.names))
        if len(overlapping_targets) == 0:
            self._add_items(
                data,
                item_class=ItemClass.FEATURE,
                attrs=attrs,
                overwrite=overwrite,
            )
        else:
            raise ValueError(
                f"Passed data contains the following '{overlapping_targets}' that match target names in the current Timeseries. Rename before adding."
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
        time: Optional[pd.DatetimeIndex] = None,
        attrs: Optional[Dict] = None,
        overwrite: bool = False,
    ):
        data = self._type_to_ds(data, names=names, time=time)
        # _type_to_ds should always return xr.Dataset
        assert isinstance(data, xr.Dataset), "Expected _type_to_ds to return xr.Dataset"
        overlapping_features = set(data.data_vars).intersection(
            set(self.features.names)
        )
        if len(overlapping_features) == 0:
            self._add_items(
                data,
                item_class=ItemClass.TARGET,
                attrs=attrs,
                overwrite=overwrite,
            )
        else:
            raise ValueError(
                f"Passed data contains the following '{overlapping_features}' that match feature names in the current Timeseries. Rename before adding."
            )

    def rename(
        self, renamer_dict: Dict[str, str], inplace: bool = False
    ) -> None | Timeseries:
        renamer_features = {
            k: v for k, v in renamer_dict.items() if k in self.features.names
        }
        renamer_targets = {
            k: v for k, v in renamer_dict.items() if k in self.targets.names
        }

        renamed_features = self.features.rename(renamer_features)
        renamed_targets = self.targets.rename(renamer_targets)

        if inplace:
            self.features = renamed_features
            self.targets = renamed_targets
            return None
        else:
            return Timeseries(
                features=renamed_features,
                targets=renamed_targets,
                item_attrs=self.attrs,
            )

    @overload
    def drop(
        self, vars: Union[str, List[str]], inplace: Literal[False] = False
    ) -> Timeseries: ...

    @overload
    def drop(self, vars: Union[str, List[str]], inplace: Literal[True]) -> None: ...

    def drop(
        self, vars: Union[str, List[str]], inplace: bool = False
    ) -> Optional[Timeseries]:
        if isinstance(vars, str):
            vars = [vars]
        features_to_keep = [f for f in self.features.names if f not in vars]
        targets_to_keep = [t for t in self.targets.names if t not in vars]

        if len(features_to_keep) == 0:
            raise ValueError(
                "You are removing all features, there should be at least one left."
            )
        if len(targets_to_keep) == 0:
            raise ValueError(
                "You are removing all targets, there should be at least one left."
            )

        # We select only the attributes of the items that are kept
        attrs = {
            k: v
            for k, v in self.attrs.items()
            if k in features_to_keep + targets_to_keep
        }

        if not inplace:
            return Timeseries(
                self.as_xarray(),
                features=features_to_keep,
                targets=targets_to_keep,
                item_attrs=attrs,
            )

        else:
            features_result = self.features[features_to_keep]
            targets_result = self.targets[targets_to_keep]

            # Ensure we have TimeseriesData objects
            from blue_ml.timeseries.timeseries_data import TimeseriesData

            assert isinstance(
                features_result, TimeseriesData
            ), "Expected TimeseriesData for features"
            assert isinstance(
                targets_result, TimeseriesData
            ), "Expected TimeseriesData for targets"

            self.features = features_result
            self.targets = targets_result
            return None

    def sel(
        self,
        indexers=None,
        method: Optional[str] = None,
        tolerance: Optional[Union[int, float, Sequence[Union[int, float]]]] = None,
        drop: bool = False,
        **indexers_kwargs,
    ) -> Timeseries:
        ds = self.as_xarray().sel(
            indexers=indexers,
            method=method,
            tolerance=tolerance,
            drop=drop,
            **indexers_kwargs,
        )
        return Timeseries(
            features=ds[self.features.names],
            targets=ds[self.targets.names],
            item_attrs=self.attrs,
        )

    def isel(
        self,
        indexers=None,
        drop: bool = False,
        missing_dims: Literal["raise", "warn", "ignore"] = "raise",
        **indexers_kwargs,
    ) -> Timeseries:
        ds = self.as_xarray().isel(
            indexers=indexers, drop=drop, missing_dims=missing_dims, **indexers_kwargs
        )
        return Timeseries(
            features=ds[self.features.names],
            targets=ds[self.targets.names],
            item_attrs=self.attrs,
        )

    @property
    def n_features(self) -> int:
        return len(self.features.names)

    @property
    def n_targets(self) -> int:
        return len(self.targets.names)

    def sel_from_attrs(self, **attr_equals) -> Timeseries:
        name_list = _find_names_by_attr(self.as_xarray(), attr_equals)
        # Filter names into features and targets
        feature_names = [name for name in name_list if name in self.features.names]
        target_names = [name for name in name_list if name in self.targets.names]

        # Create new Timeseries with selected names
        return Timeseries(
            data=self.as_xarray(),
            features=feature_names,
            targets=target_names,
            item_attrs=self.attrs,
        )

    def get_item_names_from_attrs(self, **attr_equals) -> List[str]:
        return _find_names_by_attr(self.as_xarray(), attr_equals)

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
            return ts

    def __setitem__(self, item: str, other: Union[float, Iterable, TimeseriesItem]):
        if isinstance(other, TimeseriesItem):
            self[item]._ds.values = other.values
            # TODO: add attrs
        elif isinstance(other, float | int):
            self[item]._ds.values = np.repeat(other, self.n_time)
        elif isinstance(other, Iterable):
            # Convert to list to ensure it has __len__
            from typing import Sized, cast

            if not hasattr(other, "__len__"):
                other_sized: Sized = list(other)
            else:
                other_sized = cast(Sized, other)
            if len(other_sized) == self.n_time:
                self[item]._ds.values = other_sized
            else:
                raise ValueError(
                    f"Lengths ({self.n_time}, {len(other_sized)})do not match"
                )
        else:
            raise ValueError(
                "Values can only be set passing another 'TimeseriesItem' or an array"
            )
