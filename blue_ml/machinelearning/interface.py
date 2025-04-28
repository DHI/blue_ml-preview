from enum import Enum

from blue_ml.machinelearning import architectures
from blue_ml.machinelearning.architectures.base_class import BlueMLModel


class BlueArchitecture(Enum):
    GlobalBaseline = "NumericalModelResults"
    LinearModel = "BlueLinearModel"
    RidgeRegression = "BlueRidge"
    GradientBoosting = "BlueGBoost"
    KerasDense = "BlueDense"
    KerasLSTM = "BlueLSTM"
    BlueOnnx = "BlueOnnx"


class Interface:
    def __init__(self):
        self._architecture_map = {e.name: e.value for e in BlueArchitecture}

    def get_model_architecture(self, model_name: str) -> BlueMLModel:
        blue_model_name = self._architecture_map[model_name]
        return getattr(architectures, blue_model_name)

    def print_model_options(self):
        print(list(self._architecture_map.keys()))
