from abc import abstractmethod
from typing import Optional

from blue_ml.machinelearning.architectures.base_class import BlueMLModel
from blue_ml.machinelearning.architectures.onnx.onnx import BlueOnnx


class BlueRegressionModel(BlueMLModel):
    def __init__(self, **kwargs):
        self._initialize_model(**kwargs)
        self._initialize_train_test_slices()

    @abstractmethod
    def _initialize_model(self, params: Optional[dict] = None):
        self.model = None

    # Overload of abstract method - SKLearn-bassed models require conversion
    def write(self, filename: str):
        raise NotImplementedError(
            "Write method not implemented for this model. Covert it to ONNX using `to_onnx_model` method."
        )

    def to_onnx_model(self):
        return BlueOnnx.from_blue_model(self)
