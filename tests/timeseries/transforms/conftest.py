from pytest import fixture
from numpy import negative
from blue_ml.timeseries.transforms import (
    AppliedFunction,
    DecomposeDirections,
    CrossCorrelatedFeatures,
)


@fixture
def attrs_item_b():
    return {"k_test": "value_2"}


@fixture
def attrs_item_a_b():
    return {"k_test": ["value_1", "value_2"]}


@fixture
def initialized_applied_fun_transformer():
    return AppliedFunction(negative)


@fixture
def initialized_cross_correlated_features_transformer():
    return CrossCorrelatedFeatures(max_n_lags=9)


@fixture
def initialized_decompose_directions_transformer():
    return DecomposeDirections(items=["a"])
