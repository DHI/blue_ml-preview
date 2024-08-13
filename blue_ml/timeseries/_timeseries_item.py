import enum
import numpy as np
import pandas as pd
from mikeio import DataArray, Dataset
from copy import deepcopy
from ._itemtype import ItemType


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


class _Attributes:

    def __init__(self):
        self._item_type = "N/A"
        self._location_name = "N/A"
        self._transforms = None

    def _repr_str(self, sep="\n", tab="   ", str_header="Attributes:\n"):
        str_custom = sep.join([f"{tab}{i}: {j}" for i, j in self.to_dict().items()])

        return "".join([str_header, str_custom])

    def __repr__(self):
        str_custom = self._repr_str(sep="\n", tab="   ")

        return str_custom

    def __contains__(self, key):
        if key == "item_type":
            return True
        elif key == "location_name":
            return True
        elif key in self.__dict__.keys():
            return True
        else:
            return False

    def __getitem__(self, key):
        if key == "item_type":
            return self._item_type
        elif key == "location_name":
            return self._location_name
        elif key in self.__dict__.keys():
            return self.__dict__[key]
        else:
            raise KeyError(f"{key} not found in attributes")

    def to_dict(self):
        dict_tmp = {"item_type": self.item_type, "location_name": self.location_name, "transforms": self.transforms}
        user_dict = {i: j for i, j in self.__dict__.items() if i not in ["_item_type", "_location_name", "_transforms"]}
        dict_tmp.update(user_dict)
        return dict_tmp

    def add(self, key, value):
        self.__setattr__(key, value)

    # Item tpye
    def set_item_type(self, item_type):
        self._item_type = item_type

    @property
    def item_type(self):
        return self._item_type

    # Transforms
    def set_transforms(self, transforms, is_fitted=False):
        self._transforms = transforms
        self._is_trans_fitted = is_fitted

    @property
    def transforms(self):
        return self._transforms

    # Location name
    def set_location_name(self, location_name):
        self._location_name = location_name

    @property
    def location_name(self):
        return self._location_name

    @property
    def keys(self):
        return list(self.to_dict().keys())

    @property
    def values(self):
        return list(self.to_dict().values())


class TimeseriesItem:

    def __init__(
        self,
        data=None,
        *,
        time=None,
        item_type=ItemType.Undefined,
        attrs=None,
        names=None,
        preprocess="auto",
    ):
        # Initialize
        self._init_data(data, time)
        self._init_attrs(data, item_type, attrs)
        self._init_names(names)
        self.loc = _tsIndexer(self)
        self.iloc = _tsiIndexer(self)

    def _init_data(self, data, time):
        # pandas.Series
        if isinstance(data, pd.Series):
            # Data
            self._ds = pd.DataFrame(data)

        # pandas.DataFrame
        elif isinstance(data, pd.DataFrame):
            # Data
            if data.shape[1] != 1:
                raise ValueError("Size of dataframe must be 1")
            self._ds = data.copy()

        # Mikeio.DataArray
        elif isinstance(data, DataArray):
            # Get data
            self._ds = data.to_dataframe()

        # numpy array or List
        elif isinstance(data, np.ndarray) | isinstance(data, list):
            # Data
            self._ds = pd.DataFrame(data)
            self._ds.columns = [f"Item_{i}" for i in range(len(self._ds.columns))]
            if time is not None:
                self._ds.index = pd.to_datetime(time)

        elif isinstance(data, TimeseriesItem):
            # Data
            self._ds = data._ds

        else:
            raise ValueError("Data must be a pandas series or numpy array")

    def _init_attrs(self, data, item_type, attrs):
        # Set attributes
        self.attrs = _Attributes()
        self.attrs.set_item_type(item_type)

        if isinstance(data, DataArray):
            item_type_ = ItemType.parse_from_eum(data.item.type)
            # This will overwrite the item type, no matter the user input
            self.attrs.set_item_type(item_type_)
        if isinstance(data, TimeseriesItem):
            self.attrs = data.attrs

        if isinstance(attrs, dict):
            for key, value in attrs.items():
                self.attrs.add(key, value)
        elif isinstance(attrs, _Attributes):
            self.attrs = attrs

    def _init_names(self, names):
        if names is not None:
            self.names = names

    def __getitem__(self, key):
        # Select by name
        if isinstance(key, str) and key in self._ds.columns:
            return self._ds[key]
        # Select by index
        return TimeseriesItem(self._ds.loc[key], attrs=self.attrs)

    def __len__(self):
        return len(self._ds)

    # Callable by numpy functions
    def __array__(self):
        return self._ds.values

    def __array_wrap__(self, result):
        return TimeseriesItem(result, attrs=self.attrs, names=self.names, time=self.time)

    @property
    def is_transform_fitted(self):
        return self.attrs._is_trans_fitted

    @property
    def time(self):
        return self._ds.index

    @property
    def values(self):
        return self._ds.values

    @values.setter
    def values(self, values):
        shp_in = self._ds.values.shape
        shp_out = values.shape
        if shp_in != shp_out:
            raise ValueError(f"Input shape {shp_in} does not match output shape {shp_out}")
        self._ds = self._ds.where(np.full(self._ds.values.shape, False), values)

    @property
    def shape(self):
        return self._ds.shape

    @property
    def names(self):
        return self._ds.columns

    @names.setter
    def names(self, names):
        self._ds.columns = names

    # Item tpye
    @property
    def item_type(self):
        return self.attrs._item_type

    # Transforms
    @property
    def transforms(self):
        return self.attrs._transforms

    @property
    def location_name(self):
        return self.attrs._location_name

    # Return data
    def to_series(self):
        return self._ds

    def to_dataframe(self):
        return pd.DataFrame(self._ds)

    def copy(self):
        return deepcopy(self)

    def __repr__(self):

        def str_names(names):
            return ", ".join("{:10}".format(x) for x in names) + ","

        def str_vals(vals):
            return ", ".join("{:10.4f}".format(x) for x in vals)

        def str_types(types):
            return " " * 25 + "" + ", ".join("{:10}".format(x.name) for x in types) + ","

        def str_col(time, val):
            str_val = str_vals(val)
            return f"   {time:%Y-%m-%d %H:%M:%S} : {str_val},"

        # Name
        str_name = str_names(self.names)
        str_time_hdr = f"'' (time : {len(self.time)})"
        # Time
        lst_time = pd.to_datetime(self.time.values)
        date_str = f"   {lst_time[0]:%Y-%m-%d %H:%M:%S} - {lst_time[-1]:%Y-%m-%d %H:%M:%S}"

        # Values
        str_values = []
        if len(self.time) > 6:
            for i in [0, 1, 2, -3, -2, -1]:
                str_values.append(str_col(self.time[i], self.values[i]))
                if i == 2:
                    str_values.append("   ...")
        else:
            for i in range(len(self.time)):
                str_values.append(str_col(self.time[i], self.values[i]))
        str_values = "\n".join(str_values)

        # Attributes
        str_attr = self.attrs.__repr__()

        # Combine
        repr_str = "\n".join([str_name, str_values, str_attr])
        return repr_str
