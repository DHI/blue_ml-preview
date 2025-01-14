import pytest
import numpy as np

from blue_ml.timeseries.pipeline import BluePipeline
from blue_ml.timeseries.transforms import (
    DecomposeDirections,
    ReplaceZerosWithValue,
    AppliedFunction,
)


@pytest.fixture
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


@pytest.fixture
def simple_list_of_transformations():
    def subtract_one(x):
        return x - 1

    return [
        (
            "function 1",
            AppliedFunction(
                func=np.negative, items=["a", "b"], new_attrs={"units": "neg_u"}
            ),
        ),
        (
            "function 2",
            AppliedFunction(func=subtract_one, attr_equals={"units": "u"}),
        ),
    ]


@pytest.fixture
def pipeline_modifying_attrs(simple_list_of_transformations):
    return BluePipeline(simple_list_of_transformations)


@pytest.fixture
def pipeline_modifying_attrs_inverted(simple_list_of_transformations):
    return BluePipeline(simple_list_of_transformations[::-1])
