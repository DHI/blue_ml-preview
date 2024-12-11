import numpy as np

from typing import Optional
from blue_ml.machinelearning.architectures.base_class import BlueMLModel
from blue_ml.timeseries import Timeseries
from blue_ml.timeseries.preprocessing import BlueItem


class NumericalModelResults(BlueMLModel):
    def __init__(
        self,
        item: Optional[str] = None,
        *,
        reference_model: Optional[str] = None,
        variable: Optional[str] = None,
    ):
        if item is None:
            assert (
                variable and reference_model
            ), "If no item is passed, both reference_model and variable are required."
            self._reference_item = BlueItem(variable, reference_model).name
        else:
            self._reference_item = item

    def fit(self, series: Timeseries):
        pass

    def predict(self, series: Timeseries) -> np.array:
        assert self._reference_item in series.names, "Reference variable not found"

        return series.features._ds[self._reference_item].values
