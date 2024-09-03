import numpy as np
import pandas as pd

from typing import Any, Union

from darts import TimeSeries

from blue_ml.machinelearning.architectures import BlueMLModel


class NumericalModelResults(BlueMLModel):
    def __init__(self, reference_variable: str):
        self._reference_variable = reference_variable

    def fit(self, target: Any, covariates: Any):
        pass

    def predict(self, covariates: Union[pd.DataFrame, TimeSeries]) -> np.array:
        assert (
            self._reference_variable in covariates.columns
        ), "Reference variable not found"

        if isinstance(covariates, pd.DataFrame):
            return covariates[self._reference_variable].values
        else:
            return covariates[self._reference_variable].values()
