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
            assert (
                variable and reference_model
            ), "If no item is passed, both reference_model and variable are required."
            self._reference_item = ItemAlias(variable, reference_model).name
        else:
            self._reference_item = item

    def fit(self, ts: Timeseries):
        pass

    def predict(
        self, ts: Optional[Timeseries] = None, *, use_test: bool = False
    ) -> Timeseries:
        # Use the provided ts parameter, defaulting to the internal test set if needed
        series = ts if ts is not None else getattr(self, "_test_ts", None)
        if series is None:
            raise ValueError("No timeseries provided for prediction")

        if self._reference_item in series.names:
            result_ts = series.copy()
            prediction = result_ts[self._reference_item]
            prediction.name = series.targets.names[0]
            result_ts = result_ts.drop(series.targets.names)
            result_ts.add_targets(prediction)
            horizon = len(series.targets.names) - 1
            if horizon > 0:
                result_ts = result_ts.set_multihorizon_target(horizon)
            return result_ts
        else:
            raise ValueError("Reference variable not found")
