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

    def predict(self, series: Timeseries) -> Timeseries:
        assert self._reference_item in series.names, "Reference variable not found"

        if len(series._target_names) == 1:
            ts = series.copy()
            prediction = ts._ds[self._reference_item]
            prediction.name = series._target_names[0]
            ts = ts.drop(series._target_names)
            ts.add_targets(prediction)
            return ts
        else:
            raise NotImplementedError(
                "Currently, the baseline model only works with one-dimensional targets"
            )
