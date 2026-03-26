"""Baseline model results and evaluation."""

from typing import Optional

from blue_ml.machinelearning.architectures.base_class import BlueMLModel
from blue_ml.timeseries import Timeseries
from blue_ml.timeseries.timeseries_item import ItemAlias


class NumericalModelResults(BlueMLModel):
    """
    Baseline model that uses existing numerical model results as predictions.

    This model simply passes through an existing item from the timeseries as the
    prediction, useful for comparing ML models against numerical model outputs.

    Parameters
    ----------
    item : str or None, optional
        Name of the item to use as prediction. If None, variable and reference_model
        must be provided. Default is None.
    reference_model : str or None, optional
        Source/model name for the reference item. Required if item is None.
        Default is None.
    variable : str or None, optional
        Variable name for the reference item. Required if item is None.
        Default is None.

    Raises
    ------
    ValueError
        If item is None but variable or reference_model are not provided.
    """

    def __init__(
        self,
        item: Optional[str] = None,
        *,
        reference_model: Optional[str] = None,
        variable: Optional[str] = None,
    ):
        self._initialize_train_test_slices()

        if item is None:
            if not (variable and reference_model):
                raise ValueError(
                    "If no item is passed, both reference_model and variable are required."
                )
            self._reference_item = ItemAlias(variable, reference_model).name
        else:
            self._reference_item = item

    def fit(self, ts: Timeseries, auto_split=False):
        """
        Fit the model (performs train/test split only).

        Parameters
        ----------
        ts : Timeseries
            Timeseries object containing the reference item.
        auto_split : bool, optional
            Whether to automatically split the data into training and testing sets. Default is False.
        """
        self.train_test_split(ts, split_train_test=auto_split)

    def predict(
        self, ts: Optional[Timeseries] = None, *, use_test: bool = False
    ) -> Timeseries:
        """
        Predict using the reference item from the timeseries.

        Parameters
        ----------
        ts : Timeseries or None, optional
            Timeseries to predict on. If None, use_test must be True.
            Default is None.
        use_test : bool, optional
            Whether to use test data from fitting. Default is False.

        Returns
        -------
        Timeseries
            Timeseries with predictions as targets.

        Raises
        ------
        ValueError
            If no series is passed and use_test is False, if test data is None,
            or if reference variable is not found in the timeseries.
        """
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
                raise ValueError(
                    "'_test_ts' is None. Call fit() first to initialize test data."
                )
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
