import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks
from typing import Union
from sklearn.base import (
    BaseEstimator,
    OneToOneFeatureMixin,
    TransformerMixin,
)

from pandas.tseries.offsets import DateOffset
from pandas import Timedelta

from .._timeseries import Timeseries, _TimeseriesView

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

from typing import Any, Dict, List, Tuple, Type, Union


__all__ = [
    "TransFormGeneric",
    "ApplyFunc",
    "Dir2Components",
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


class TransFormGeneric(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Generic transformer class to be used in the pipeline"""

    def __init__(self):
        pass

    def fit(self, x, y=None, **params):
        self.x = x

        if isinstance(x, pd.DataFrame):
            self.feature_names_in_ = x.columns
        if isinstance(x, Timeseries) | isinstance(x, _TimeseriesView):
            self.feature_names_in_ = x.names

        if not hasattr(self, "feature_names_out_"):
            self.feature_names_out_ = self.feature_names_in_

        x = self._validate_data(
            x,
            # accept_sparse=("csr", "csc"),
            # dtype=FLOAT_DTYPES,
            # force_all_finite="allow-nan",
            # reset=first_call,
        )

        return self

    def get_feature_names_out(self, input_features=None):
        if hasattr(self, "feature_names_out_"):
            return self.feature_names_out_
        else:
            self.feature_names_out_ = input_features
            return input_features

    def transform_date(self, date_index):
        return date_index

    def transform(self, x, **params):
        return x

    def set_output(self, transform):
        super().set_output(transform=transform)
        return self

    def fit_transform(self, x, y, **params):
        return self.fit(x, y, **params).transform(x, **params)


class FFTHarmonics(TransFormGeneric):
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
        self.x = x

        if isinstance(x, pd.DataFrame):
            self.feature_names_in_ = x.columns

        x_out = x
        if isinstance(self.item, int):
            self.item = list(self._ds.data_vars).index(self.item)
        if isinstance(self.item, str):
            current_speed = x_out._ds[self.item].values.flatten()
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

        if x_out.is_target(self.item):
            x_out._add_func = x_out.add_target
        elif x_out.is_feature(self.item):
            x_out._add_func = x_out.add_feature
        else:
            raise ValueError("Item must be a feature or a target")

        t = np.arange(0, x_out.shape[0], 1)  # hours
        for i in peak_indexes:
            freq_i = xf[i]
            amp_i = np.abs(yf[i])
            t_i = (1 / freq_i) / period  # period in hours
            # Rounding to int causes duplicate name errors where frequencies are close
            x_out._add_func(
                amp_i * np.sin((freq_i * period) * 2 * np.pi * t),
                names=[f"{cs}_sin{t_i:.3f}"],time=x_out.time
            )
            x_out._add_func(
                amp_i * np.cos((freq_i * period) * 2 * np.pi * t),
                names=[f"{cs}_cos{t_i:.3f}"],time=x_out.time
            )

        # self.feature_names_out_ = x_out.columns
        return x_out


class ApplyFunc(TransFormGeneric):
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


class Dir2Components(TransFormGeneric):
    """Transformer to convert a direction to its cosine and sine components"""

    def __init__(
        self,
        items: str = None,
        attr_equals: Dict[str, Union[str, List]] = None,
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

        if items is None and attr_equals is None:
            raise ValueError("items or attr_equals must be provided")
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

        self.replace = replace
        self.suffix_x = suffix_x
        self.suffix_y = suffix_y

    def fit(self, x, y=None, **params):
        if self.attr_equals is not None:
            self.items = _select_items_from_attrs(x, self.attr_equals)

        return super().fit(x, y, **params)

    def transform(self, x, **params):
        x_out = x.copy()

        for item in self.items:
            transform_data = x_out._ds[item]

            transform_data_x = np.cos(transform_data)
            transform_data_y = np.sin(transform_data)

            if x_out.is_feature(item):
                x_out.add_feature(transform_data_x, rename=[item + self.suffix_x])
                x_out.add_feature(transform_data_y, rename=[item + self.suffix_y])
            if x_out.is_target(item):
                x_out.add_target(transform_data_x, rename=[item + self.suffix_x])
                x_out.add_target(transform_data_y, rename=[item + self.suffix_y])

            if self.replace:
                x_out = x_out.drop(item)

        return x_out


class AssertNames(TransFormGeneric):
    def __init__(self, items: List[str]):
        """Component to assert that the input and output names are the same

        Parameters
        ----------
        items : list of str
            List of input and output names
        """
        super().__init__()
        self.items = items

    def transform(self, x, **params):
        for item_in, item_out in zip(self.items, x.names):
            if item_in != item_out:
                raise ValueError("Item assertion fail")

        return x


class Resample(TransFormGeneric):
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

    def transform(self, x, **params):
        x_out = x
        x_out = x_out.resample(self.resample_freq, method=self.method)

        return x_out


class Rename(TransFormGeneric):
    def __init__(self, rename_dict: Dict[str, str]):
        """Transformer to rename items in the data

        Parameters
        ----------
        rename_dict : dict of str:str
            Mapping of input:output names
        """
        super().__init__()
        self.rename_dict = rename_dict

    def transform(self, x, **params):
        x_out = x.rename(self.rename_dict)

        return x_out
