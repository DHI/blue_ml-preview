from typing import Optional

from blue_ml.machinelearning.architectures.base_class import BlueMLModel
from blue_ml.timeseries import Timeseries
from blue_ml.timeseries.timeseries_item import ItemAlias


class NumericalModelResults(BlueMLModel):
    def __init__(
        self,
        item: Optional[str] = None,
        *,
        reference_model: Optional[str] = None,
        variable: Optional[str] = None,
    ):
        if item is None:
            assert variable and reference_model, (
                "If no item is passed, both reference_model and variable are required."
            )
            self._reference_item = ItemAlias(variable, reference_model).name
        else:
            self._reference_item = item

    def fit(self, series: Timeseries):
        pass

    def predict(self, series: Timeseries) -> Timeseries:
        if self._reference_item in series.names:
            ts = series.copy()
            prediction = ts._ds[self._reference_item]
            prediction.name = series.targets.names[0]
            ts = ts.drop(series.targets.names)
            ts.add_targets(prediction)
            horizon = len(series.targets.names) - 1
            if horizon > 0:
                ts = ts.set_multihorizon_target(horizon)
            return ts
        else:
            raise ValueError("Reference variable not found")
