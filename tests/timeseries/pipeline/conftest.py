import pytest

from blue_ml.timeseries.pipeline import BluePipeline
from blue_ml.timeseries.transforms import (
    DecomposeDirections,
    ReplaceZerosWithValue,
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
                DecomposeDirections(items=["a @ s1"]),
            ),
        ]
    )
