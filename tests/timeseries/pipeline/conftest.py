import numpy as np

from pytest import fixture

from blue_ml.timeseries.pipeline import BluePipeline
from blue_ml.timeseries.transforms import (
    DecomposeDirections,
    ReplaceZerosWithValue,
    AppliedFunction,
    MinMaxScaler,
    StandardScaler,
)


@fixture
def pipeline_with_two_transforms():
    return BluePipeline(
        [
            (
                "Remove zeros",
                ReplaceZerosWithValue(value=-999),
            ),
            (
                "Dir2Components",
                DecomposeDirections(items=["a"]),
            ),
        ]
    )


@fixture
def neg_and_sub_one_transforms_by_attrs():
    def subtract_one(x):
        return x - 1

    return [
        (
            "Negate",
            AppliedFunction(
                func=np.negative, items=["a", "b"], new_attrs={"units": "neg_u"}
            ),
        ),
        (
            "Subtract one",
            AppliedFunction(func=subtract_one, attr_equals={"units": "u"}),
        ),
    ]


@fixture
def neg_and_sub_one_transforms_by_items():
    def subtract_one(x):
        return x - 1

    return [
        (
            "Negate",
            AppliedFunction(func=np.negative, items=["a", "b"]),
        ),
        (
            "Subtract one",
            AppliedFunction(func=subtract_one, items=["a", "b"]),
        ),
    ]


@fixture
def pipeline_modifying_attrs(neg_and_sub_one_transforms_by_attrs):
    return BluePipeline(neg_and_sub_one_transforms_by_attrs)


@fixture
def pipeline_modifying_attrs_inverted(neg_and_sub_one_transforms_by_attrs):
    return BluePipeline(neg_and_sub_one_transforms_by_attrs[::-1])


@fixture
def list_of_only_scalers():
    return [("Minmax scaling", MinMaxScaler()), ("Standard scaling", StandardScaler())]


@fixture
def pipeline_of_multiple_scalers(list_of_only_scalers):
    return BluePipeline(list_of_only_scalers)
