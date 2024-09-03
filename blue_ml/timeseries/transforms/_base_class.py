import pandas as pd

from typing import Union
from abc import ABC, abstractmethod


from blue_ml.timeseries import Timeseries

from sklearn.base import (
    BaseEstimator,
    OneToOneFeatureMixin,
    TransformerMixin,
)


class BaseTransformClass(BaseEstimator, OneToOneFeatureMixin, TransformerMixin):
    """Generic transformer class to be used in the pipeline"""

    def _check_features_format_(self, x: Union[pd.DataFrame, Timeseries]):

        if isinstance(x, pd.DataFrame):
            self.feature_names_in_ = x.columns
        elif isinstance(x, Timeseries):
            self.feature_names_in_ = x.names
        else:
            raise ValueError("Invalid data format: only pd.Dataframe is accepted")

        self.feature_names_out_ = self.feature_names_in_


class ValueTransformer(BaseTransformClass):
    def __init__(self):
        pass

    @abstractmethod
    def fit(self, x, y, **params):
        return self

    @abstractmethod
    def transform(self, x, **params):
        pass


class CheckTransformer(BaseTransformClass):
    pass


class SampleTransformer(BaseTransformClass):
    @abstractmethod
    def fit(self, x, y, **params):
        return self


class LabelTransformer(BaseTransformClass):
    @abstractmethod
    def fit(self, x, y, **params):
        return self
