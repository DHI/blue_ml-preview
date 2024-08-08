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
from ._timeseries_item import TimeseriesItem
from typing import Iterable


class _tsIndexer:
    def __init__(self, ts):
        self._ts = ts
        self._ds = ts._ds  # Pandas series

    def __getitem__(self, key):
        return TimeseriesItem(self._ds.loc[key], attrs=self._ts.attrs)


class _tsiIndexer:
    def __init__(self, ts):
        self._ts = ts
        self._ds = ts._ds  # Pandas series

    def __getitem__(self, key):
        return TimeseriesItem(self._ds.iloc[key], attrs=self._ts.attrs)


# Class based apporach
class Timeseries:

    def __init__(self, data=None, *, features=None, labels=None):
        """
        data = data array
            array of features and labels
        features = data array
            array of features
        labels = data array
            array of labels
        """
        self._data_vars_features = {}
        self._data_vars_labels = {}

        if data is not None:
            # Init from Timeseries class
            if hasattr(data, "_data_vars_features"):
                self._data_vars_features = data._data_vars_features
            if hasattr(data, "_data_vars_labels"):
                self._data_vars_labels = data._data_vars_labels

            # Init from dict
            if isinstance(data, dict) and ("_data_vars_features" in data.keys()):
                self._data_vars_features = data["_data_vars_features"]
            if isinstance(data, dict) and ("_data_vars_labels" in data.keys()):
                self._data_vars_labels = data["_data_vars_labels"]

        if features is not None:
            self.add_feature(features)

        if labels is not None:
            self.add_label(labels)

    def _repr_features_(self):
        str_features = "no features"
        str_features_h = "features: 0"
        if len(self._data_vars_features) > 0:
            lst_features = list(self._data_vars_features.keys())
            feature_strs = []
            for i, s in enumerate(lst_features):
                attrs_ = self._data_vars_features[s].attrs
                attrs_str = attrs_._repr_str(sep=",", tab=" ", str_header="attrs:")
                feature_strs.append(f"   [{i}] {s} | ({attrs_str})")

            feature_str = "\n".join(feature_strs)
            str_features = f"X = features ({len(lst_features)}):\n{feature_str}"
            str_features_h = f"features: {len(lst_features)}"

        return str_features, str_features_h

    def _repr_labels_(self):
        str_labels = "no labels"
        str_labels_h = "labels: 0"
        if len(self._data_vars_labels) > 0:
            lst_labels = list(self._data_vars_labels.keys())
            label_strs = []
            for i, s in enumerate(lst_labels):
                attrs_ = self._data_vars_labels[s].attrs
                attrs_str = attrs_._repr_str(sep=",", tab=" ", str_header="attrs:")
                label_strs.append(f"   [{i}] {s} | ({attrs_str})")
            labels_str = "\n".join(label_strs)
            str_labels = f"Y = labels ({len(lst_labels)}):\n{labels_str}"
            str_labels_h = f"labels: {len(lst_labels)}"

        return str_labels, str_labels_h

    def _repr_time_(self):
        str_time = "no time index"
        str_time_h = "time: 0"
        if self.n_time > 0:
            if self.is_time_valid:
                lst_time = pd.to_datetime(self.time)
                date_str = f"   {lst_time[0]:%Y-%m-%d %H:%M:%S} - {lst_time[-1]:%Y-%m-%d %H:%M:%S}"
                str_time = f"time ({len(lst_time)}):\n{date_str} (all)"
                str_time_h = f"time: {len(lst_time)}"

            if not self.is_time_valid:
                lst_time_out = pd.to_datetime(self._time_all)
                lst_time_in = pd.to_datetime(self.time)
                date_str_out = f"   {lst_time_out[0]:%Y-%m-%d %H:%M:%S} - {lst_time_out[-1]:%Y-%m-%d %H:%M:%S}"
                date_str_in = f"   {lst_time_in[0]:%Y-%m-%d %H:%M:%S} - {lst_time_in[-1]:%Y-%m-%d %H:%M:%S}"
                str_time = f"time ({len(date_str_out)}, {len(lst_time_in)}):\n{date_str_out} (all)\n{date_str_in} (joint)"
                str_time_h = (
                    f"time: {len(lst_time_out)} (all), {len(lst_time_in)} (joint)"
                )

        return str_time, str_time_h

    def __repr__(self):
        # Date time info
        str_time, str_time_h = self._repr_time_()
        str_features, str_features_h = self._repr_features_()
        str_labels, str_labels_h = self._repr_labels_()

        str_header = " ".join([str_features_h, str_labels_h, str_time_h])
        str_header = f"Timeseries data ({str_header})"

        repr_str = "\n".join([str_header, str_time, str_features, str_labels])

        return repr_str

    @staticmethod
    def _from_xarray(ds):
        """Hidden construction method"""
        ts = Timeseries()
        ts._data_arrays_xy_ = ds
        return ts

    def __getitem__(self, idx):
        _data_vars_features = {}
        for k, v in self.features.items():
            _data_vars_features[k] = v[idx]

        _data_vars_labels = {}
        for k, v in self.labels.items():
            _data_vars_labels[k] = v[idx]

        dct_cons = {
            "_data_vars_features": _data_vars_features,
            "_data_vars_labels": _data_vars_labels,
        }
        return Timeseries(dct_cons)
        # raise ValueError(f'Timeseries class is not subscriptable. Access using .labels[index] or .features[index]')

    # Dunder methods =================================================
    def isel(self, time=None):
        """Select by index. Only time supported"""
        if not self.is_time_valid:
            warnings.warn(
                "Time axes may not be aligned. Use .joint() to align time axes"
            )

        _data_vars_features = {}
        for k, v in self.features.items():
            _data_vars_features[k] = v.iloc[time]

        _data_vars_labels = {}
        for k, v in self.labels.items():
            _data_vars_labels[k] = v.iloc[time]

        dct_cons = {
            "_data_vars_features": _data_vars_features,
            "_data_vars_labels": _data_vars_labels,
        }
        ts_out = self.__class__(dct_cons)
        return ts_out

    def sel(self, time=None):
        """Select by index. Only time supported"""
        _data_vars_features = {}
        for k, v in self.features.items():
            _data_vars_features[k] = v.loc[time]

        _data_vars_labels = {}
        for k, v in self.labels.items():
            _data_vars_labels[k] = v.loc[time]

        dct_cons = {
            "_data_vars_features": _data_vars_features,
            "_data_vars_labels": _data_vars_labels,
        }
        ts_out = self.__class__(dct_cons)

        return ts_out

    # Class methods =================================================

    def _add_items(
        self,
        data,
        item_type=ItemType.Undefined,
        preprocessing="auto",
        feature_or_label="feature",
        attrs=None,
    ):
        """Handle multiple data types"""

        def _add_item(
            self,
            data,
            item_type=ItemType.Undefined,
            preprocessing="auto",
            feature_or_label="feature",
        ):
            """Internal function to add a single label/feature. Handle conversion on the fly"""

            # TimeseriesItem class handles class conversion
            if preprocessing == "auto":
                if 'item_type' in attrs and attrs['item_type'] == ItemType.WaveDirection:

                    data = TimeseriesItem(data, attrs=attrs)
                    item_name = data.names[0] + '_x'

                    if feature_or_label == "feature":
                        self._data_vars_features[item_name] = data
                    if feature_or_label == "label":
                        self._data_vars_labels[item_name] = data
            else:

        if (
            isinstance(data, pd.Series)
            | isinstance(data, TimeseriesItem)
            | isinstance(data, mikeio.DataArray)
        ):
            _add_item(
                self,
                data,
                item_type=item_type,
                preprocessing=preprocessing,
                feature_or_label=feature_or_label,
            )
        elif isinstance(data, pd.DataFrame):
            for i in data.columns:
                _add_item(
                    self,
                    data[i],
                    item_type=item_type,
                    preprocessing=preprocessing,
                    feature_or_label=feature_or_label,
                )
        elif isinstance(data, mikeio.Dataset):
            for i in data.items:
                _add_item(
                    self,
                    data[i],
                    item_type=item_type,
                    preprocessing=preprocessing,
                    feature_or_label=feature_or_label,
                )

        elif isinstance(data, Timeseries):
            if feature_or_label == "feature":
                self._data_vars_features = data._data_vars_features
            if feature_or_label == "label":
                self._data_vars_labels = data._data_vars_labels

        # Init from dict - in Timeseries specific format
        if isinstance(data, dict):
            if "_data_vars_features" in data.keys():
                self._data_vars_features = data["_data_vars_features"]
            if "_data_vars_labels" in data.keys():
                self._data_vars_labels = data["_data_vars_labels"]

    def add_feature(
        self, data, item_type=ItemType.Undefined, preprocessing="auto", attrs=None
    ):
        # Covnert to XArray
        self._add_items(
            data,
            item_type=item_type,
            preprocessing=preprocessing,
            feature_or_label="feature",
            attrs=attrs,
        )

    def add_label(
        self, data, item_type=ItemType.Undefined, preprocessing="auto", attrs=None
    ):
        # Covnert to XArray
        self._add_items(
            data,
            item_type=item_type,
            preprocessing=preprocessing,
            feature_or_label="label",
            attrs=attrs,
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

    def split(self, locations=[70, 90], incl_start=True, incl_end=True):
        """
        Split data into subsets, e.g. train, val and test
        """
        # Validate/make sure time axes are aligned.
        ts_split = self.joint()

        def _split_idx(time, i):
            if isinstance(i, int) | isinstance(i, float):
                return time[int(i * len(time))]
            else:
                return time[np.argmin(np.abs(time - pd.Timestamp(i)))]

        if not hasattr(locations, "__len__"):
            locations = np.array([locations])

        splits = []
        if incl_start:
            idx = _split_idx(ts_split.time, locations[0])
            splits.append(
                ts_split.sel(time=slice(None, idx)).isel(time=slice(None, -1))
            )
        for i in range(len(locations) - 1):
            idx1 = _split_idx(ts_split.time, locations[i])
            idx2 = _split_idx(ts_split.time, locations[i + 1])
            splits.append(
                ts_split.sel(time=slice(idx1, idx2)).isel(time=slice(None, -1))
            )

        if incl_end:
            idx = _split_idx(ts_split.time, locations[-1])
            splits.append(
                ts_split.sel(time=slice(idx, None))
            )  # the isel is to skip 1 timestep

        return splits

    def train_test_split(self, split_threshold=[0.7, 0.9]):
        # Legacy
        return self.split(locations=split_threshold)

    def to_dataframe(self, join="inner"):
        if self.n_features > 0:
            tlist = [j.to_dataframe() for i, j in self._data_vars_features.items()]
            df_features = pd.concat(tlist, axis=1, join=join)
            multi_column = pd.MultiIndex.from_tuples(
                [("x", k) for k in df_features.columns]
            )
            df_features.columns = multi_column
        else:
            df_features = pd.DataFrame()

        if self.n_labels > 0:
            tlist = [j.to_dataframe() for i, j in self._data_vars_labels.items()]
            df_labels = pd.concat(tlist, axis=1, join=join)
            multi_column = pd.MultiIndex.from_tuples(
                [("y", k) for k in df_labels.columns]
            )
            df_labels.columns = multi_column
        else:
            df_labels = pd.DataFrame()

        if (self.n_features > 0) & (self.n_labels > 0):
            return pd.concat([df_features, df_labels], axis=1, join=join)
        elif self.n_features > 0:
            return df_features
        elif self.n_labels > 0:
            return df_labels
        else:
            return pd.DataFrame()

    @property
    def features(self):
        if self.n_features > 0:
            return FeaturesView(
                Timeseries({"_data_vars_features": self._data_vars_features})
            )
        else:
            return FeaturesView(None)

    @property
    def n_features(self):
        return len(self._data_vars_features)

    @property
    def labels(self):
        if self.n_labels > 0:
            return LabelsView(Timeseries({"_data_vars_labels": self._data_vars_labels}))
        else:
            return LabelsView(None)

    @property
    def n_labels(self):
        return len(self._data_vars_labels)

    @property
    def n_time(self):
        return len(self.time)

    @property
    def time(self):
        df_ = self.to_dataframe(join="inner")
        return df_.index

    def time_plot(self, ax=None, group_by_attr=None):
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))

        plt_sts = dict(solid_capstyle="butt", lw=1)
        plt_sts_features = dict(c="r")
        plt_sts_labels = dict(c="b")

        if group_by_attr is None:
            n_features = self.n_features
            n_labels = self.n_labels
            n_items = n_features + n_labels
            names = self.features.names + self.labels.names

            for i, (k, v) in enumerate(self.features.items()):
                time = v.time
                values = ~np.isnan(v.values)[:, 0] * i
                ax.plot(time, values, **plt_sts_features, **plt_sts)

            for i, (k, v) in enumerate(self.labels.items()):
                time = v.time
                values = ~np.isnan(v.values)[:, 0] * (i + n_features)
                ax.plot(time, values, **plt_sts_labels, **plt_sts)

        else:
            unique_groups = self.attrs_unique(group_by_attr)
            valid_groups_features = [
                self.sel_attr({group_by_attr: ug}).n_features != 0
                for ug in unique_groups
            ]
            valid_group_labels = [
                self.sel_attr({group_by_attr: ug}).n_labels != 0 for ug in unique_groups
            ]
            n_features = np.sum(valid_groups_features)
            n_labels = np.sum(valid_group_labels)
            n_items = n_features + n_labels
            names = [i for i, j in zip(unique_groups, valid_groups_features) if j] + [
                i for i, j in zip(unique_groups, valid_group_labels) if j
            ]

            c = 0
            for i, (g, cond) in enumerate(zip(unique_groups, valid_groups_features)):
                if cond:
                    ts_subset = self.features.sel_attr({group_by_attr: g})
                    time = ts_subset.time
                    values = ~np.isnan(ts_subset.values)[:, 0] * c
                    ax.plot(time, values, **plt_sts_features, **plt_sts)
                    c += 1

            for i, (g, cond) in enumerate(zip(unique_groups, valid_group_labels)):
                if cond:
                    ts_subset = self.labels.sel_attr({group_by_attr: g})
                    time = ts_subset.time
                    values = ~np.isnan(ts_subset.values)[:, 0] * c
                    ax.plot(time, values, **plt_sts_labels, **plt_sts)
                    c += 1

        # Dummy plots for legend
        ax.plot(
            [np.nan],
            [np.nan],
            label="Feature (n={})".format(n_features),
            **plt_sts_features,
        )
        ax.plot(
            [np.nan], [np.nan], label="Label (n={})".format(n_labels), **plt_sts_labels
        )

        # Plot time available
        time_in = self.time
        if not self.is_time_valid:
            time_out = self._time_all
            ax.plot(
                time_out,
                [-1] * len(time_out),
                c="k",
                ls="--",
                solid_capstyle="butt",
                label="Time, all",
            )
            ax.fill_betweenx(
                [-1.5, n_items + 0.5],
                time_out[0],
                time_out[-1],
                facecolor="k",
                alpha=0.1,
                zorder=-1,
            )

        ax.fill_betweenx(
            [-1.5, n_items + 0.5],
            time_in[0],
            time_in[-1],
            facecolor="k",
            alpha=0.2,
            zorder=-1,
        )
        ax.plot(
            time_in,
            [-1] * len(time_in),
            c="k",
            lw=2,
            solid_capstyle="butt",
            label="Time, joint",
        )

        # Format plot
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1))
        ax.set_ylim(-1.5, n_items - 0.5)

        ax.invert_yaxis()
        ax.set_yticks(np.arange(-1, len(names)))
        ax.set_yticklabels(["Time available"] + names)

        ax.grid(axis="x")
        ax.grid(axis="y", ls=":")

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
        dct_names = {
            "features": [k for k, v in self.features.items()],
            "labels": [k for k, v in self.labels.items()],
        }
        return dct_names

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
                if np.all(
                    [
                        (key in dct_attr_k and val == dct_attr_k[key])
                        for key, val, in keyval_pair.items()
                    ]
                ):
                    keys_found.append(k)
            return {k: dct_vars[k] for k in keys_found}

        _data_vars_features = find_keys_in_dct(
            keyval_pair, dct_attrs["features"], self._data_vars_features
        )
        _data_vars_labels = find_keys_in_dct(
            keyval_pair, dct_attrs["labels"], self._data_vars_labels
        )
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

    # Plotting
    def plot(self, group_by_attr=None, figsize=None):

        if group_by_attr is None:
            if figsize is None:
                figsize = (8, 4)
            fig, ax = plt.subplots()

            n_features = self.n_features
            n_labels = self.n_labels
            n_items = n_features + n_labels
            names = self.features.names + self.labels.names

            for k, v in self._data_vars_features.items():
                x = v.time
                y = v.values[:, 0]
                ax.plot(x, y, label=k)

            for k, v in self._data_vars_labels.items():
                x = v.time
                y = v.values[:, 0]
                ax.plot(x, y, label=k)

            ax.legend()

        else:
            unique_groups = self.attrs_unique(group_by_attr)
            valid_groups_features = [
                self.sel_attr({group_by_attr: ug}).n_features != 0
                for ug in unique_groups
            ]
            valid_group_labels = [
                self.sel_attr({group_by_attr: ug}).n_labels != 0 for ug in unique_groups
            ]
            n_features = np.sum(valid_groups_features)
            n_labels = np.sum(valid_group_labels)
            n_items = n_features + n_labels
            names = [i for i, j in zip(unique_groups, valid_groups_features) if j] + [
                i for i, j in zip(unique_groups, valid_group_labels) if j
            ]

            # Init plot
            if figsize is None:
                figsize = (8, 3 * n_items)
            fig, axs = plt.subplots(nrows=n_items, figsize=figsize, sharex=True)

            c = 0
            for i, (g, cond) in enumerate(zip(unique_groups, valid_groups_features)):
                if cond:
                    ts_subset = self.features.sel_attr({group_by_attr: g})
                    for k, v in ts_subset._data_vars_features.items():
                        x = v.time
                        y = v.values[:, 0]
                        axs[c].plot(x, y, label=k)
                    axs[c].legend()
                    axs[c].set_title("Features: " + str(g))
                    c += 1

            for i, (g, cond) in enumerate(zip(unique_groups, valid_group_labels)):
                if cond:
                    ts_subset = self.labels.sel_attr({group_by_attr: g})
                    for k, v in ts_subset._data_vars_labels.items():
                        x = v.time
                        y = v.values[:, 0]
                        axs[c].plot(x, y, label=k)
                    axs[c].legend()
                    axs[c].set_title("Labels: " + str(g))
                    c += 1


class _TimeseriesView(Timeseries):
    """Hidden class for subset of timeseries data (olabels or features)"""

    def __init__(self, features=None, labels=None):
        super().__init__(features=features, labels=labels)
        self._x_class_ = "_features_or_labels_"

    # Not used currently
    def ____getitem__(self, key):

        key = self._key_to_str(key)

        if isinstance(key, str):
            if key in self.names:
                ds_ = self.to_dataset()
                ds_sel = ds_[key]
                return self._Class(ds_sel)
            else:
                item_names = ",".join(self.names)
                raise KeyError(f"No item named: {key}. Valid items: {item_names}")

        if hasattr(key, "__len__"):
            raise NotImplementedError(f"Multi-indexed selection is not (yet) supported")

        raise TypeError(f"indexing with a {type(key)} is not (yet) supported")

        return self._Class(self.to_xarray()[key])

    def _key_to_str(self, key):
        """Supporting function for __getitem__ to convert key to string"""
        if isinstance(key, str):
            return key
        if isinstance(key, int):
            return list(self.names)[key]

        raise TypeError(f"indexing with type {type(key)} is not supported")

    @property
    def names(self):
        dct_names = super().names
        return dct_names[self._x_class_]

    def items(self):
        _data_vars = self.__dict__[f"_data_vars_{self._x_class_}"]
        for k, v in _data_vars.items():
            yield k, v


class FeaturesView(_TimeseriesView):
    def __init__(self, features=None):
        super().__init__(features=features)
        self._x_class_ = "features"

    def __repr__(self):
        # Date time info
        str_time, str_time_h = self._repr_time_()
        str_features, str_features_h = self._repr_features_()

        str_header = " ".join([str_features_h, str_time_h])
        str_header = f"Timeseries data ({str_header})"

        repr_str = "\n".join([str_header, str_time, str_features])

        return repr_str


class LabelsView(_TimeseriesView):
    def __init__(self, labels=None):
        super().__init__(labels=labels)
        self._x_class_ = "labels"

    def __repr__(self):
        # Date time info
        str_time, str_time_h = self._repr_time_()
        str_labels, str_labels_h = self._repr_labels_()

        str_header = " ".join([str_labels_h, str_time_h])
        str_header = f"Timeseries data ({str_header})"

        repr_str = "\n".join([str_header, str_time, str_labels])

        return repr_str
