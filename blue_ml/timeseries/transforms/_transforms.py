import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks
from sklearn.base import (
    BaseEstimator,
    OneToOneFeatureMixin,
    TransformerMixin,
)

from .._timeseries import Timeseries

__all__ = [
    "TransFormGeneric",
    "ApplyFunc",
    "Dir2Components",
    "AssertNames",
    "Resample",
    "Rename",
]


class TransFormGeneric(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Generic transformer class to be used in the pipeline"""

    def __init__(self):
        pass

    def fit(self, x, y=None, **params):
        self.x = x

        if isinstance(x, pd.DataFrame):
            self.feature_names_in_ = x.columns
        if isinstance(x, Timeseries):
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
    def __init__(self, item, period=3600):
        super().__init__()
        self.item = item
        self.period = period

    def fit(self, x, y, **params):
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
        peak_indexes, peak_details = find_peaks(yf_n, prominence=0.01, distance=200)
        self.peak_indexes = peak_indexes
        self.xf = xf
        self.yf = yf

        return self

    def transform(self, x, **params):
        x_out = x
        if isinstance(self.item, str):
            current_speed = x_out[self.item].values.flatten()
        elif isinstance(self.item, int):
            current_speed = x_out.iloc[:, self.item].values.flatten()
        else:
            raise ValueError("Item must be a string or an integer")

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


class ApplyFunc(TransFormGeneric):
    """Transformer to apply a generic function to (all) the data"""

    def __init__(self, func, items=None):
        super().__init__()
        self.func = func
        if items is not None:
            if isinstance(items, str):
                items = [items]
            elif isinstance(items, list):
                pass
            else:
                raise ValueError("items must be a string or a list of strings")
        self.items = items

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

    def __init__(self, item, replace=True, suffix_x="_X", suffix_y="_Y"):
        super().__init__()
        self.item = item
        self.replace = replace
        self.suffix_x = suffix_x
        self.suffix_y = suffix_y

    def transform(self, x, **params):
        x_out = x.copy()

        transform_data = x_out._ds[self.item]

        transform_data_x = np.cos(transform_data)
        transform_data_y = np.sin(transform_data)

        if x_out.is_feature(self.item):
            x_out.add_feature(transform_data_x, rename=[self.item + self.suffix_x])
            x_out.add_feature(transform_data_y, rename=[self.item + self.suffix_y])
        if x_out.is_label(self.item):
            x_out.add_label(transform_data_x, rename=[self.item + self.suffix_x])
            x_out.add_label(transform_data_y, rename=[self.item + self.suffix_y])

        if self.replace:
            x_out = x_out.drop(self.item)
        # self.feature_names_out_ = x_out.columns

        return x_out


class AssertNames(TransFormGeneric):
    def __init__(self, items):
        """Component to assert that the input and output names are the same

        Parameters
        ----------
        items : list of str
            List of input and output names
        """
        super().__init__()
        self.items = items

    def transform(self, x, **params):
        for item_in, item_out in zip(self.items, x.columns):
            if item_in != item_out:
                raise ValueError("Item assertion fail")

        return x


class Resample(TransFormGeneric):
    def __init__(self, resample_freq, method="mean"):
        """Transformer to resample the time axis of the data

        Parameters
        ----------
        items : list of str
            List of input and output names
        """
        super().__init__()
        self.resample_freq = resample_freq
        self.method = method

    def transform(self, x, **params):
        x_out = x
        x_out = x_out.resample(self.resample_freq, method=self.method)

        return x_out


class Rename(TransFormGeneric):
    def __init__(self, rename_dict):
        """Transformer to rename items in the data

        Parameters
        ----------
        rename_dict : dict of str:str
            Mapping of input and output names
        """
        super().__init__()
        self.rename_dict = rename_dict

    def transform(self, x, **params):
        x_out = x.rename(self.rename_dict)

        return x_out
