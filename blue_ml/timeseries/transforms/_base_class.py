import pandas as pd

from typing import Union, Dict, List, Callable, Iterable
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


class ValueTransformer(ABC, BaseTransformClass):
    def __init__(self):
        pass

    @abstractmethod
    def fit(self, x, y, **params):
        return self

    @abstractmethod
    def transform(self, x, **params):
        pass


class AppliedFunction(ValueTransformer):
    def __init__(
        self,
        func: Callable,
        items: Union[Iterable[str], str] = None,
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
        """
        super().__init__()

        self.attr_equals = attr_equals
        self.items = items
        self.func = func

    def fit(self, x, y=None, **params):
        return super().fit(x, y, **params)

    def transform(self, x: Union[pd.DataFrame, Timeseries], **params):
        x_out = x.copy()

        self._load_items(x)
        for item in self.items:
            x_out._ds[item].values = self.func(x_out._ds[item].values)
        return x_out

    def _load_items(self, x: Timeseries):

        if self.items is not None:
            assert (
                self.attr_equals is None
            ), "Items and attr_equals cannot be provided at the same time"
            if isinstance(self.items, str):
                items = [self.items]
            else:
                assert isinstance(
                    self.items, list
                ), "items must be a string or a list of strings"

        if self.attr_equals is not None:
            assert (
                self.items is None
            ), "Items and attr_equals cannot be provided at the same time"
            items = self._select_items_from_attrs(x, self.attr_equals)

        self.items = items


class CheckTransformer(ABC, BaseTransformClass):
    pass


class SampleTransformer(ABC, BaseTransformClass):
    @abstractmethod
    def fit(self, x, y, **params):
        return self


class LabelTransformer(ABC, BaseTransformClass):
    @abstractmethod
    def fit(self, x, y, **params):
        return self
