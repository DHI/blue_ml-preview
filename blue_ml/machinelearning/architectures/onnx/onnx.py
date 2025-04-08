from blue_ml.machinelearning.architectures.base_class import BlueMLModel
from blue_ml.timeseries import Timeseries
from onnxruntime import InferenceSession
import onnx
from skl2onnx import to_onnx
from sklearn.base import BaseEstimator


class OnnxEstimator:
    def __init__(self, onx):
        self.onx = onx

    def predict(self, series):
        session = InferenceSession(self.onx.SerializeToString())
        # TODO: check item_type
        pred = session.run(None, {"X": series})[0]
        return pred


class BlueOnnx(BlueMLModel):
    """
    Class for ONNX model architecture.
    This class is a placeholder for ONNX model architecture.
    It inherits from BlueMLModel and implements the required methods.
    """

    def __init__(self, onx):
        # self.model = onx
        self._use_rfecv = False

        self.model = OnnxEstimator(onx)

    @classmethod
    def from_blue_model(cls, model: BlueMLModel, ts_train: Timeseries):
        if not isinstance(model, BlueMLModel):
            raise TypeError("model must be an instance of BlueMLModel")
        if not isinstance(model.model, BaseEstimator):
            raise TypeError("model.model must be an instance of BaseEstimator")

        onx = to_onnx(model.model, ts_train.features.values)

        return cls(onx)

    def fit(self, series: Timeseries):
        raise NotImplementedError("ONNX models do not support fit method.")

    def to_file(self, path: str):
        """
        Save the ONNX model to a file.
        Args:
            path (str): Path to save the ONNX model.
        """
        with open(path, "wb") as f:
            f.write(self.model.onx.SerializeToString())

    @classmethod
    def from_file(cls, path: str):
        """
        Load the ONNX model from a file.
        Args:
            path (str): Path to load the ONNX model from.
        """
        onx = onnx.load("blueDense.onnx")

        return cls(onx)
