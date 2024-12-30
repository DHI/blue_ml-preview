from pytest import fixture

from blue_ml.timeseries.transforms import (
    AppliedFunction,
    ReplaceZerosWithValue,
    FFTHarmonics,
    DecomposeDirections,
    CrossCorrelatedFeatures,
    IncludeTemporalDifference,
)


@fixture
def attrs_item_b():
    return {"k_test": "value_2"}


@fixture
def attrs_item_a_b():
    return {"k_test": ["value_1", "value_2"]}


@fixture
def negative_function():
    def foo(x):
        return -x

    return foo


@fixture
def initialized_applied_fun_transformer(negative_function):
    return AppliedFunction(negative_function)


@fixture
def initialized_cross_correlated_features_transformer():
    return CrossCorrelatedFeatures(max_n_lags=9)


@fixture
def initialized_zero_replacing_transformer():
    return ReplaceZerosWithValue(items=["a", "b"], value=-999)


@fixture
def initialized_fft_harmonics_transformer():
    return FFTHarmonics(items=["d"])


@fixture
def initialized_temporal_difference_transformer():
    return IncludeTemporalDifference()


@fixture
def initialized_decompose_directions_transformer():
    return DecomposeDirections(items=["a"])
