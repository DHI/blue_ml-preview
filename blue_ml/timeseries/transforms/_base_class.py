import pandas as pd

from typing import List, Union
from abc import ABC, abstractmethod
from sklearn.base import (
    BaseEstimator,
    OneToOneFeatureMixin,
    TransformerMixin,
)

from blue_ml.timeseries import Timeseries


class BaseTransformClass(ABC, OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Generic transformer class to be used in the pipeline"""

    def __init__(self):
        pass

    def _check_features(self, x: Union[pd.DataFrame, Timeseries]):

        if isinstance(x, pd.DataFrame):
            self.feature_names_in_ = x.columns
        elif isinstance(x, Timeseries):
            self.feature_names_in_ = x.names
        else:
            raise ValueError("Invalid data format: only pd.Dataframe is accepted")

        self.feature_names_out_ = self.feature_names_in_

    @abstractmethod
    def fit(self, x: pd.DataFrame, y: pd.DataFrame, **params):
        self._check_features(x)

        if not hasattr(self, "feature_names_out_"):
            self.feature_names_out_ = self.feature_names_in_

        x = self._validate_data(
            x,
            # accept_sparse=("csr", "csc"),
            # dtype=FLOAT_DTYPES,
            # force_all_finite="allow-nan",
            # reset=first_call,
        )

        self.x = x

    @abstractmethod
    def transform(self, x: pd.DataFrame, **params) -> pd.DataFrame:
        return x

    def get_feature_names_out(self, input_features: List = None):
        if hasattr(self, "feature_names_out_"):
            return self.feature_names_out_
        else:
            self.feature_names_out_ = input_features
            return input_features

    def transform_date(self, date_index):
        return date_index

    def set_output(self, transform):
        super().set_output(transform=transform)
        return self

    def fit_transform(self, x, y, **params):
        return self.fit(x, y, **params).transform(x, **params)
