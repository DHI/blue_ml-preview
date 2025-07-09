from typing import Optional
from abc import abstractmethod

from blue_ml.machinelearning.architectures.base_class import BlueMLModel


class BlueRegressionModel(BlueMLModel):
    def __init__(self, **kwargs):
        self._initialize_model(**kwargs)
        self._initialize_train_test_slices()

    @abstractmethod
    def _initialize_model(self, params: Optional[dict] = None):
        self.model = None
