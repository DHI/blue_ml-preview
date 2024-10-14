import numpy as np

from typing import Optional
from abc import abstractmethod

from blue_ml.timeseries import Timeseries

from blue_ml.machinelearning.architectures import BlueMLModel


class BlueRegressionModel(BlueMLModel):

    # TODO: think better way of introducing covariate transformer
    def __init__(self, **kwargs):
        self._initialize_model(**kwargs)

    @abstractmethod
    def _initialize_model(self, params: Optional[dict] = None):
        self.model = None

    def fit(
        self,
        series: Timeseries,
    ):

        super().fit(series=series)

    def predict(
        self,
        series: Timeseries,
    ) -> np.array:

        return super().predict(series=series)
