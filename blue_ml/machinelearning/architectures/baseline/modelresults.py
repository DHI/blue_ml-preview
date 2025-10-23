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
        self._initialize_train_test_slices()
        
        if item is None:
            assert (
                variable and reference_model
            ), "If no item is passed, both reference_model and variable are required."
            self._reference_item = ItemAlias(variable, reference_model).name
        else:
            self._reference_item = item

    def fit(self, ts: Timeseries):
        self.train_test_split(ts)

    def predict(
        self, ts: Optional[Timeseries] = None, *, use_test: bool = False
    ) -> Timeseries:
        # Use the helper method from parent class to handle ts and use_test properly
        passed_ts = ts is not None
        if (not passed_ts) and (not use_test):
            raise ValueError("No series was passed.")
        
        if use_test:
            if self._test_ts is not None:
                if passed_ts:
                    import warnings
                    warnings.warn(
                        "A series was passed with 'use_test = True' so the series will be ignored and the test series will be used instead."
                    )
                series = self._test_ts
            else:
                raise ValueError("'_test_ts' is None. Call fit() first to initialize test data.")
        else:
            if ts is None:
                raise ValueError("No series was passed.")
            series = ts

        if self._reference_item in series.names:
            result_ts = series.copy()
            target_name = series.targets.names[0]
            
            # Get the reference item as xarray DataArray
            prediction_data = result_ts[self._reference_item].as_xarray()
            
            # Drop existing targets
            result_ts = result_ts.drop(series.targets.names)
            
            # Add the prediction as a target with the correct name
            result_ts.add_targets(prediction_data, names=[target_name])
            
            # Set multihorizon target if needed
            horizon = len(series.targets.names) - 1
            if horizon > 0:
                result_ts = result_ts.set_multihorizon_target(horizon)
            
            return result_ts
        else:
            raise ValueError("Reference variable not found")
