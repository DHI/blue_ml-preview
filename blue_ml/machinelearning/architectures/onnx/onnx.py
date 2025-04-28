import numpy as np
import onnx
from onnxruntime import InferenceSession
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from sklearn.base import BaseEstimator
from sklearn.utils.validation import _is_fitted

from blue_ml.machinelearning.architectures.base_class import BlueMLModel
from blue_ml.timeseries import Timeseries


class _OnnxEstimator:
    """We need a BlueOnnx.model with a predict() method.
    Since ONNX does not have a predict method, we create a wrapper class."""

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

    def __init__(self, onx, _feature_names=None, _target_names=None):
        # self.model = onx
        self._use_rfecv = False

        self.model = _OnnxEstimator(onx)

    @classmethod
    def from_blue_model(cls, model: BlueMLModel):
        """For SKLearn-based BlueML models, convert to ONNX model."""
        cls.validate_input_model(model)

        # Input shape (time, feautres) for ONNX
        initial_type = cls.get_initial_type(model)

        onx = to_onnx(model.model, initial_types=initial_type)

        blueonx = cls(onx)
        blueonx._feature_names = model._feature_names
        blueonx._target_names = model._target_names

        return blueonx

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
        onx = onnx.load(path)

        return cls(onx)

    @staticmethod
    def get_initial_type(blueml_model):
        """For compatibility, ONNX requires the input data as float32."""
        features_dtypes = blueml_model._feature_dtypes
        features_dtype_unique = set(features_dtypes.values())
        if not len(features_dtype_unique) == 1:
            raise ValueError("All features must have the same dtype.")

        dtype = next(iter(features_dtype_unique))
        if dtype != np.float32:
            raise ValueError("Features must be of type float32.")

        # Input shape (time, feautres) for ONNX
        initial_type = [("X", FloatTensorType([None, len(features_dtypes)]))]

        return initial_type

    @staticmethod
    def validate_input_model(model):
        if not isinstance(model, BlueMLModel):
            raise TypeError("model must be an instance of BlueMLModel")
        if not isinstance(model.model, BaseEstimator):
            raise TypeError("model.model must be an instance of BaseEstimator")

        if not _is_fitted(model.model):
            raise ValueError(
                "Model is not fitted. Please fit the model before converting to ONNX."
            )
