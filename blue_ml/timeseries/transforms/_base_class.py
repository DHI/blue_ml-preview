import pandas as pd

from typing import List
from abc import ABC, abstractmethod


class BaseTransformClass(ABC):
    """Generic transformer class to be used in the pipeline"""

    def __init__(self):
        pass

    def _check_features(self, x: pd.DataFrame):
        assert isinstance(x, pd.DataFrame), "Invalid data format: only pd.Dataframe is accepted"
        self.feature_names_out_ = self.features_names_in_ = x.columns

    @abstractmethod
    def fit(self, x: pd.DataFrame, y: pd.DataFrame, **params):
        self._check_features(x)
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
        return self
