import pandas as pd

from abc import ABC, abstractmethod


class TransFormGeneric(ABC):
    """Generic transformer class to be used in the pipeline"""

    def __init__(self):
        pass

    @abstractmethod
    def fit(self, x, y, **params):
        self.x = x

        if isinstance(x, pd.DataFrame):
            self.feature_names_in_ = x.columns

        self.feature_names_out_ = self.feature_names_in_

        return self

    def get_feature_names_out(self, input_features=None):
        if hasattr(self, "feature_names_out_"):
            return self.feature_names_out_
        else:
            self.feature_names_out_ = input_features
            return input_features

    def transform_date(self, date_index):
        return date_index

    @abstractmethod
    def transform(self, x, **params):
        return x

    def set_output(self, transform):
        return self
