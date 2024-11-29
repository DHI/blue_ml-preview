from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Union
import pickle

import pandas as pd
from sklearn.base import (
    BaseEstimator,
    OneToOneFeatureMixin,
    TransformerMixin,
)

from blue_ml.io._io import _RestrictedUnpickler

from .._timeseries import Timeseries, _TimeseriesData


def read(filename:str):
    """Read a transformer from a file"""
    with open(filename,'rb') as f:
        obj = _RestrictedUnpickler(f).load()
    if not isinstance(obj, (BaseEstimator, _FeatureTransformer, _SampleTransformer)):
        raise ValueError(f"Object loaded from {filename} is not a valid transformer.")
    return obj

# Since all our methods inherit from BaseEstimator, we can add a write method to it
# This also makes it simpler to export stock SkLearn transforms
def write(cls, filename:str):
    """Write a transformer to a file
    
    Parameters
    ----------
    cls : BaseEstimator
        Transformer instance
    filename : str
        Output filepath
    """
    with open(filename, "wb") as f:
        pickle.dump(cls, f)

setattr(BaseEstimator, "write", write)

def select_items_from_attrs(x: Timeseries, attr_equals: Dict[str, Union[str, List]]):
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
        # Custom attribute to track if the estimator is fitted
        self._is_fitted = True
        self.n_features_in_ = x.shape[1]
        self.feature_names_in_ = x.names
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
            raise ValueError("Invalid data format: only pd.Dataframe or blue_ml.Timeseries is accepted")

        self.feature_names_out_ = self.feature_names_in_

    def __sklearn_is_fitted__(self):
        """
        Check fitted status and return a Boolean value.
        """
        return hasattr(self, "_is_fitted") and self._is_fitted
    
    



class _SampleTransformer(BaseEstimator, OneToOneFeatureMixin, TransformerMixin):
    def fit(self, x: Any = None, y: Any = None):
        # Custom attribute to track if the estimator is fitted
        self._is_fitted = True
        return self


class GenericFeatureTransformer(_FeatureTransformer):

    def _load_items_and_attr_equals(self, args: Dict):
        items_in_args = "items" in args.keys()
        attr_equals_in_args = "attr_equals" in args.keys()

        assert not (items_in_args and attr_equals_in_args), "Define none or only one of {items, attr_equals}. Not both."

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
                    assert isinstance(self.items, list), "items must be a string or a list of strings"
                    items = self.items
        else:
            items = x.names

        return list(items)


class LimitedFeatureTransformer(_FeatureTransformer):

    def _load_items_and_attr_equals(self, args: Dict):
        items_in_args = "items" in args.keys()
        attr_equals_in_args = "attr_equals" in args.keys()

        assert items_in_args != attr_equals_in_args, "Either items or attr_equals need to be passed, but not both."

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
        assert items_is_none != attr_equals_is_none, "Either items or attr_equals need to be defined, but not both."

        if items_is_none:
            items = select_items_from_attrs(x, self.attr_equals)
        else:
            if isinstance(self.items, str):
                items = [self.items]
            else:
                items = self.items
                assert isinstance(self.items, list), "items must be a string or a list of strings"

        return list(items)
