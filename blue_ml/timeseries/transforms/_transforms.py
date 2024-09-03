import mikeio
import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks
from typing import Union, Literal, Any

from pandas.tseries.offsets import DateOffset
from pandas import Timedelta

from blue_ml.timeseries.transforms._base_class import (
    ValueTransformer,
    CheckTransformer,
    SampleTransformer,
    LabelTransformer,
)
from .._timeseries import Timeseries

from collections.abc import (
    Callable,
    Iterable,
)


from typing import Dict, List

__all__ = [
    "ApplyFunc",
    "DecomposeDirections",
    "AssertNames",
    "Resample",
    "Rename",
]


def _select_items_from_attrs(x: Timeseries, attr_equals: Dict[str, Union[str, List]]):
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
    data_vars = x.names
    items = []
    # Loop through the variables in Timeseries
    for i in data_vars:
        # Loop through the attribute keys to compare
        for k, v in attr_equals.items():
            # Make sure we have a list
            if not isinstance(v, list):
                v = [v]
            # Loop through the list
            for vi in v:
                # Compare teh attribute of the variable to the value(s) specified
                if k in x._ds[i].attrs and vi == x._ds[i].attrs[k]:
                    # If found, save to list
                    items.append(i)
    return items


class DegreesToRadians(ValueTransformer):
    def fit(self, x, y=None, **params):
        return super().fit(x, y, **params)

    def transform(self, x, **params):
        x_out = x.copy()

        attr_equals = {"eumUnit": mikeio.EUMUnit.radian}
        items = _select_items_from_attrs(x_out, attr_equals)
        for item in items:
            x_out._ds[item].values = np.rad2deg(x_out._ds[item].values)
        return x_out


class FFTHarmonics(ValueTransformer):
    def __init__(
        self,
        item: str,
        period: float = 3600,
        peak_prominence: float = 0.01,
        peak_distance: int = 200,
    ):
        """Extract peak oscilating signals from signal

        Parameters
        ----------
        item : str
            Item from which to extract the harmonics
        period : int, optional
            Sample spacing of time series in seconds (inverse of the sampling rate), by default 3600
        peak_prominence : float, optional
            Required prominence of peaks, by default 0.01
            `scipy.signal.find_peaks` kwarg
        peak_distance : int, optional
            Required minimal horizontal distance (>= 1) in samples between neighbouring peaks, by default 200
            `scipy.signal.find_peaks` kwarg

        See also
        --------
        :class:`scipy.signal.find_peaks`

        :class:`scipy.fft`
        """
        super().__init__()
        self.item = item
        self.period = period
        self.peak_distance = peak_distance
        self.peak_prominence = peak_prominence

    def fit(self, x, y, **params):
        self._check_features_format_(x)
        self.x = x

        if isinstance(x, pd.DataFrame):
            self.feature_names_in_ = x.columns

        x_out = x
        if isinstance(self.item, str):
            current_speed = x_out[self.item].values.flatten()
        elif isinstance(self.item, int):
            current_speed = x_out.iloc[:, self.item].values.flatten()
        else:
            raise ValueError("Item must be a string or an integer")

        n = len(current_speed)
        period = self.period  # in seconds

        yf = fft(current_speed)[0 : n // 2]
        xf = fftfreq(n, period)[: n // 2]
        yf_n = 2.0 / n * np.abs(yf)

        # TODO: the parameters of find_peaks were included ad-hoc with trial and error.
        # we might need a better version to ensure that we capture the peaks
        peak_indexes, peak_details = find_peaks(
            yf_n, prominence=self.peak_prominence, distance=self.peak_distance
        )
        self.peak_indexes = peak_indexes
        self.xf = xf
        self.yf = yf

        return self

    def transform(self, x: Union[pd.Series, pd.DataFrame], **params):
        if isinstance(x, pd.Series):
            x = x.to_frame()

        x_out = x.copy()

        # Load data from fit
        peak_indexes = self.peak_indexes
        period = self.period  # in seconds
        xf = self.xf
        yf = self.yf
        cs = str(self.item)

        t = np.arange(0, x_out.shape[0], 1)  # hours
        for i in peak_indexes:
            freq_i = xf[i]
            amp_i = np.abs(yf[i])
            t_i = (1 / freq_i) / period  # period in hours
            x_out[f"{cs}_s{int(t_i)}"] = amp_i * np.sin(
                (freq_i * period) * 2 * np.pi * t
            )
            x_out[f"{cs}_c{int(t_i)}"] = amp_i * np.cos(
                (freq_i * period) * 2 * np.pi * t
            )
        # self.feature_names_out_ = x_out.columns
        return x_out


class ApplyFunc(ValueTransformer):
    """Transformer to apply a generic function to (all) the data"""

    def __init__(
        self,
        func: Callable,
        items: str | Iterable[str] = None,
        attr_equals: Dict[str, Union[str, List]] = None,
    ):
        """Apply a function to each data variable in this dataset

        Parameters
        ----------
        func : Callable
            Function to apply to the data
        items : str | Iterable[str], optional
            Item or items on which to apply the function, by default None. If None, the function is applied to all items
        attr_equals : dict of str:str or str:list of str
            All items with attribute attr_equals.key == attr_equals.value will be converted.
            For more than one key-value pair or key-list pair, the union (i.e. all) of the matching items will be converted.

        Raises
        ------
        ValueError
            If items is not a string or a list of strings
        """
        super().__init__()
        self.func = func

        if items is not None and attr_equals is not None:
            raise ValueError(
                "items and attr_equals cannot be provided at the same time"
            )

        if items is not None:
            if isinstance(items, str):
                items = [items]
            elif isinstance(items, list):
                items = items
            else:
                raise ValueError("items must be a string or a list of strings")
        self.items = items
        self.attr_equals = attr_equals

    def fit(self, x, y=None, **params):
        self._check_features_format_(x)
        if self.attr_equals is not None:
            self.items = _select_items_from_attrs(x, self.attr_equals)

        return super().fit(x, y, **params)

    def transform(self, x, **params):
        if self.items is None:
            x_out = self.func(x)
            return x_out
        else:
            x_out = x.copy()

            for item in self.items:
                x_out._ds[item].values = self.func(x_out._ds[item].values)
            return x_out


class DecomposeDirections(ValueTransformer):
    """Transformer to convert a direction to its cosine and sine components"""

    def __init__(
        self,
        items: str = None,
        replace: bool = True,
        suffix_x: str = "_X",
        suffix_y: str = "_Y",
    ):
        """Convert direction to vector components (x and y vectors)

        Parameters
        ----------
        items : str or list of str
            Directional component to convert
        attr_equals : dict of str:str or str:list of str
            All items with attribute attr_equals.key == attr_equals.value will be converted.
            For more than one key-value pair or key-list pair, the union (i.e. all) of the matching items will be converted.
        replace : bool, optional
            Replace or drop the original item, by default True
        suffix_x : str, optional
            New x item name is `original_name` + `suffix_x`, by default "_X"
        suffix_y : str, optional
            New y item name is `original_name` + `suffix_x`, by default "_Y"

        Raises
        ------
        ValueError
            If `items` or `attr_equals` is not provided
            If `items` and `attr_equals` are provided at the same time
        """
        super().__init__()

        self.suffixes = {"x": suffix_x, "y": suffix_y}
        self.replace = replace
        self.items = items

    def fit(self, x, y=None, **params):
        if self.items is None:
            attr_equals = {
                "eumType": [
                    mikeio.EUMType.Wave_direction,
                    mikeio.EUMType.Mean_Wave_Direction,
                    mikeio.EUMType.Wind_Direction,
                    mikeio.EUMType.Current_Direction,
                ]
            }
            self.items = _select_items_from_attrs(x, attr_equals)

        return super().fit(x, y, **params)

    def transform(self, x, **params):
        x_out = x.copy()

        for item in self.items:
            transform_data = x_out._ds[item]

            transform_data_x = np.cos(transform_data)
            transform_data_y = np.sin(transform_data)

            if x_out.is_feature(item):
                x_out.add_feature(transform_data_x, rename=[item + self.suffixes["x"]])
                x_out.add_feature(transform_data_y, rename=[item + self.suffixes["y"]])
            if x_out.is_label(item):
                x_out.add_label(transform_data_x, rename=[item + self.suffixes["x"]])
                x_out.add_label(transform_data_y, rename=[item + self.suffixes["y"]])

            if self.replace:
                x_out = x_out.drop(item)

        return x_out


class AssertNames(CheckTransformer):
    def __init__(self, items: List[str]):
        """Component to assert that the input and output names are the same

        Parameters
        ----------
        items : list of str
            List of input and output names
        """
        super().__init__()
        self.items = items

    def fit(self, x: pd.DataFrame, y: Any = None, **params):
        self._check_features_format_(x)
        return super().fit(x, y, **params)

    def transform(self, x, **params):
        for item_in, item_out in zip(self.items, x.names):
            if item_in != item_out:
                raise ValueError("Item assertion fail")

        return x


class Resample(SampleTransformer):
    def __init__(self, resample_freq: Union[Timedelta, DateOffset, str], method="mean"):
        """Transformer to resample the time axis of the data

        Parameters
        ----------
        resample_freq : `DateOffset`, `Timedelta` or str
            The offset string or object representing target conversion.
        method : str, optional
            Method to use for resampling, by default "mean"
            Supported methods include "mean", "sum", "max", "min", "median", "std", "first", "last"

        See also
        --------
        :class:`pandas.DataFrame.resample`
        """
        super().__init__()
        self.resample_freq = resample_freq
        self.method = method

    def fit(self, x: pd.DataFrame, y: Any = None, **params):
        self._check_features_format_(x)
        return super().fit(x, y, **params)

    def transform(self, x: pd.DataFrame, **params):
        x_out = x.copy()
        x_out = x_out.resample(self.resample_freq, method=self.method)

        return x_out


class Scale(ValueTransformer):
    def __init__(self, method: Literal["minmax"] = "minmax"):
        """Transformer to scale data

        Parameters
        ----------
        method : str, optional
            Currently only supports "minmax"

        See also
        --------
        :class:`sklearn.preprocessing.MinMaxScaler`
        """
        self.method = method

    def fit(self, x: pd.DataFrame, y: Any = None, **params):
        self._check_features_format_(x)
        return super().fit(x, y, **params)

    def transform(self, x: Union[pd.DataFrame, Timeseries], **params):

        def scale_value(x: float, x_min: float, x_max: float) -> float:
            return (x - x_min) / (x_max - x_min)

        if isinstance(x, Timeseries):
            x = x.to_dataframe()

        x_out = x.copy()
        for column in x.columns:
            x_min, x_max = x_out[column].min(), x_out[column].max()
            x_out[column] = x_out[column].apply(scale_value, args=(x_min, x_max))

        return x_out


class Rename(LabelTransformer):
    def __init__(self, rename_dict: Dict[str, str]):
        """Transformer to rename items in the data

        Parameters
        ----------
        rename_dict : dict of str:str
            Mapping of input:output names
        """
        super().__init__()
        self.rename_dict = rename_dict

    def fit(self, x: pd.DataFrame, y: Any = None, **params):
        self._check_features_format_(x)
        return super().fit(x, y, **params)

    def transform(self, x, **params):
        x_out = x.rename(self.rename_dict)

        return x_out
