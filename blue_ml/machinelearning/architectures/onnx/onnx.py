import numpy as np
import onnx
from onnxruntime import InferenceSession  # type: ignore[import-untyped]
from skl2onnx import to_onnx  # type: ignore[import-untyped]
from skl2onnx.common.data_types import FloatTensorType  # type: ignore[import-untyped]
from sklearn.base import BaseEstimator  # type: ignore[import-untyped]
from sklearn.utils.validation import _is_fitted  # type: ignore[import-untyped]

from blue_ml.machinelearning.architectures.base_class import (
    BlueMLModel,
    ONNX_FLOAT_FORMAT,
)
from blue_ml.timeseries import Timeseries


class _OnnxEstimator:
    """We need a BlueOnnx.model with a predict() method.
    Since ONNX does not have a predict method, we create a wrapper class."""

    def __init__(self, onnx: onnx.ModelProto):
        self.onnx = onnx

    def predict(self, series: Timeseries) -> np.ndarray:
        session = InferenceSession(self.onnx.SerializeToString())
        # TODO: check item_type
        pred = session.run(None, {"X": series})[0]
        return pred


class BlueOnnx(BlueMLModel):
    """
    Class for ONNX model architecture.
    This class is a placeholder for ONNX model architecture.
    It inherits from BlueMLModel and implements the required methods.
    """

    def __init__(self, onnx, _feature_names=None, _target_names=None):
        self._use_rfecv = False
        self.model = _OnnxEstimator(onnx)
        
        # Initialize the train/test split functionality from parent
        self._initialize_train_test_slices()
        
        # Set feature and target names if provided
        if _feature_names is not None:
            self._feature_names = _feature_names
        if _target_names is not None:
            self._target_names = _target_names

    @classmethod
    def from_blue_model(cls, model: BlueMLModel) -> "BlueOnnx":
        """For SKLearn-based BlueML models, convert to ONNX model."""
        cls.validate_input_model(model)

        # Input shape (time, feautres) for ONNX
        initial_type = cls.get_initial_type(model)

        onnx_model = to_onnx(getattr(model, 'model'), initial_types=initial_type)

        blueonnx = cls(onnx_model)
        blueonnx._feature_names = model._feature_names
        blueonnx._target_names = model._target_names
        blueonnx._train_ts = model._train_ts
        blueonnx._test_ts = model._test_ts

        return blueonnx

    def fit(self, ts: Timeseries):
        raise NotImplementedError("ONNX models do not support fit method.")

    def to_file(self, path: str) -> None:
        """
        Save the ONNX model to a file.
        Args:
            path (str): Path to save the ONNX model.
        """
        with open(path, "wb") as f:
            f.write(self.model.onnx.SerializeToString())

    @classmethod
    def from_file(cls, path: str) -> "BlueOnnx":
        """
        Load the ONNX model from a file.
        Args:
            path (str): Path to load the ONNX model from.
        """
        onnx_model = onnx.load(path)

        return cls(onnx_model)

    @staticmethod
    def get_initial_type(blueml_model: BlueMLModel) -> list:
        """For compatibility, ONNX requires the input data as float32."""
        features_dtypes = blueml_model._feature_dtypes

        features_dtype_unique = set(features_dtypes.values())
        if not len(features_dtype_unique) == 1:
            raise ValueError("All features must have the same dtype.")

        dtype = next(iter(features_dtype_unique))
        if dtype != ONNX_FLOAT_FORMAT:
            raise ValueError(f"Features must be of type {ONNX_FLOAT_FORMAT}.")

        # Input shape (time, feautres) for ONNX
        initial_type = [("X", FloatTensorType([None, blueml_model.n_features]))]

        return initial_type

    @staticmethod
    def validate_input_model(model: BlueMLModel):
        if not isinstance(model, BlueMLModel):
            raise TypeError("model must be an instance of BlueMLModel")
        if not isinstance(getattr(model, 'model'), BaseEstimator):
            raise TypeError("model.model must be an instance of BaseEstimator")

        if not _is_fitted(getattr(model, 'model')):
            raise ValueError(
                "Model is not fitted. Please fit the model before converting to ONNX."
            )
