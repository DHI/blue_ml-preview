from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Union

import pandas as pd
from sklearn.base import (
    BaseEstimator,
    OneToOneFeatureMixin,
    TransformerMixin,
)

from .._timeseries import Timeseries, _TimeseriesData
from ..utils import select_items_from_attrs


class _FeatureTransformer(ABC, BaseEstimator, OneToOneFeatureMixin, TransformerMixin):
    """Transformer class to be used in the pipeline"""

    def __init__(
        self,
        items: Union[Iterable[str], str] = None,
        attr_equals: Dict[str, Union[str, List]] = None,
    ):
        self.items = items
        self.attr_equals = attr_equals

    def fit(self, x: Any = None, y: Any = None):
        return self

    @abstractmethod
    def transform(self, x, **params):
        pass

    def _check_features_format_(self, x: Union[pd.DataFrame, Timeseries]):
        if isinstance(x, pd.DataFrame):
            self.feature_names_in_ = x.columns
        elif isinstance(x, Timeseries) | isinstance(x, _TimeseriesData):
            self.feature_names_in_ = x.names
        else:
            raise ValueError(
                "Invalid data format: only pd.Dataframe or blue_ml.Timeseries is accepted"
            )

        self.feature_names_out_ = self.feature_names_in_


class _SampleTransformer(BaseEstimator, OneToOneFeatureMixin, TransformerMixin):
    def fit(self, x: Any = None, y: Any = None):
        return self


class GenericFeatureTransformer(_FeatureTransformer):

    def _load_items_and_attr_equals(self, args: Dict):
        items_in_args = "items" in args.keys()
        attr_equals_in_args = "attr_equals" in args.keys()

        assert not (
            items_in_args and attr_equals_in_args
        ), "Define none or only one of {items, attr_equals}. Not both."

        if items_in_args:
            self.items = args["items"]
            self.attr_equals = None
            assert self.items is not None, "items cannot be None"
        elif attr_equals_in_args:
            self.items = None
            self.attr_equals = args["attr_equals"]
            assert self.attr_equals is not None, "attr_equals cannot be None"
        else:
            self.items = self.attr_equals = None

    def _get_items_to_transform(self, x: Timeseries) -> List:
        items_is_not_none = self.items is not None
        # TODO: Improve. This if statement shouldn´t be necessary
        # but there is something that happens during the pipeline
        # where items turns into an empy list
        if items_is_not_none and isinstance(self.items, list):
            items_is_not_none = len(self.items) > 0
        attr_equals_is_not_none = self.attr_equals is not None
        assert not (
            items_is_not_none and attr_equals_is_not_none
        ), "Define none or only one of {items, attr_equals}. Not both."

        if items_is_not_none or attr_equals_is_not_none:
            if attr_equals_is_not_none:
                items = select_items_from_attrs(x, self.attr_equals)
            else:
                if isinstance(self.items, str):
                    items = [self.items]
                else:
                    assert isinstance(
                        self.items, list
                    ), "items must be a string or a list of strings"
                    items = self.items
        else:
            items = x.names

        return list(items)


class LimitedFeatureTransformer(_FeatureTransformer):

    def _load_items_and_attr_equals(self, args: Dict):
        items_in_args = "items" in args.keys()
        attr_equals_in_args = "attr_equals" in args.keys()

        assert (
            items_in_args != attr_equals_in_args
        ), "Either items or attr_equals need to be passed, but not both."

        if items_in_args:
            self.items = args["items"]
            self.attr_equals = None
            assert self.items is not None, "items cannot be None"
        else:
            self.items = None
            self.attr_equals = args["attr_equals"]
            assert self.attr_equals is not None, "attr_equals cannot be None"

    def _get_items_to_transform(self, x: Timeseries) -> List:
        items_is_none = self.items is None
        # TODO: Improve. This if statement shouldn´t be necessary
        # but there is something that happens during the pipeline
        # where items turns into an empy list
        if (not items_is_none) and isinstance(self.items, list):
            items_is_none = len(self.items) == 0
        attr_equals_is_none = self.attr_equals is None
        assert (
            items_is_none != attr_equals_is_none
        ), "Either items or attr_equals need to be defined, but not both."

        if items_is_none:
            items = select_items_from_attrs(x, self.attr_equals)
        else:
            if isinstance(self.items, str):
                items = [self.items]
            else:
                assert isinstance(
                    self.items, list
                ), "items must be a string or a list of strings"

        return list(items)
