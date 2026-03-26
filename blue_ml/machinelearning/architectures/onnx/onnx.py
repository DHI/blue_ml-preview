"""ONNX model conversion and inference."""

import numpy as np
import onnx
from onnxruntime import InferenceSession  # type: ignore[import-untyped]
from skl2onnx import to_onnx  # type: ignore[import-untyped]
from skl2onnx.common.data_types import FloatTensorType  # type: ignore[import-untyped]
from sklearn.base import BaseEstimator  # type: ignore[import-untyped]
from sklearn.utils.validation import _is_fitted  # type: ignore[import-untyped]

from blue_ml.machinelearning.architectures.base_class import (
    ONNX_FLOAT_FORMAT,
    BlueMLModel,
)
from blue_ml.timeseries import Timeseries


class _OnnxEstimator:
    """ONNX model wrapper with scikit-learn-like predict interface.

    Wraps an ONNX ModelProto to provide a predict() method compatible with
    the BlueMLModel interface. Uses ONNX Runtime for inference.

    Parameters
    ----------
    onnx : onnx.ModelProto
        ONNX model protocol buffer
    """

    def __init__(self, onnx: onnx.ModelProto):
        self.onnx = onnx

    def predict(self, series: Timeseries) -> np.ndarray:
        """Generate predictions using ONNX Runtime.

        Parameters
        ----------
        series : Timeseries
            Input time series data

        Returns
        -------
        np.ndarray
            Model predictions
        """
        session = InferenceSession(self.onnx.SerializeToString())
        # TODO: check item_type
        pred = session.run(None, {"X": series})[0]
        return pred


class BlueOnnx(BlueMLModel):
    """ONNX-based machine learning model for inference.

    This class wraps ONNX models for use within the BluML framework, providing
    a consistent interface with other model types. Supports conversion from
    scikit-learn based BluML models and serialization to/from ONNX files.

    Parameters
    ----------
    onnx : onnx.ModelProto
        ONNX model protocol buffer
    _feature_names : list of str, optional
        Names of input features, by default None
    _target_names : list of str, optional
        Names of output targets, by default None

    Attributes
    ----------
    model : _OnnxEstimator
        Wrapped ONNX model with predict interface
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
        """Convert a scikit-learn based BluML model to ONNX format.

        Parameters
        ----------
        model : BlueMLModel
            Fitted BluML model with scikit-learn estimator

        Returns
        -------
        BlueOnnx
            ONNX-based BluML model with transferred metadata

        Raises
        ------
        TypeError
            If model is not a BlueMLModel or doesn't contain BaseEstimator
        ValueError
            If model is not fitted or features have incompatible dtypes
        """
        cls.validate_input_model(model)

        # Input shape (time, feautres) for ONNX
        initial_type = cls.get_initial_type(model)

        onnx_model = to_onnx(getattr(model, "model"), initial_types=initial_type)

        blueonnx = cls(onnx_model)
        blueonnx._feature_names = model._feature_names
        blueonnx._target_names = model._target_names
        blueonnx._train_ts = model._train_ts
        blueonnx._test_ts = model._test_ts

        return blueonnx

    def fit(self, ts: Timeseries, auto_split=False):
        """Training not supported for ONNX models.

        ONNX models are inference-only and must be converted from
        pre-trained models.

        Parameters
        ----------
        ts : Timeseries
            Time series data (not used)
        auto_split : bool, optional
            Whether to automatically split the data into training and testing sets. Default is False.

        Raises
        ------
        NotImplementedError
            Always raised as ONNX models cannot be trained
        """
        raise NotImplementedError("ONNX models do not support fit method.")

    def to_file(self, path: str) -> None:
        """Save the ONNX model to a file.

        Parameters
        ----------
        path : str
            Path to save the ONNX model
        """
        with open(path, "wb") as f:
            f.write(self.model.onnx.SerializeToString())

    @classmethod
    def from_file(cls, path: str) -> "BlueOnnx":
        """Load an ONNX model from a file.

        Parameters
        ----------
        path : str
            Path to load the ONNX model from

        Returns
        -------
        BlueOnnx
            Loaded ONNX model instance
        """
        onnx_model = onnx.load(path)

        return cls(onnx_model)

    @staticmethod
    def get_initial_type(blueml_model: BlueMLModel) -> list:
        """Get ONNX input type specification from BluML model.

        Validates that all features are float32 (required by ONNX) and
        constructs the input type specification.

        Parameters
        ----------
        blueml_model : BlueMLModel
            BluML model to extract feature information from

        Returns
        -------
        list
            ONNX initial type specification as [(name, FloatTensorType)]

        Raises
        ------
        ValueError
            If features have inconsistent dtypes or are not float32
        """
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
        """Validate that a BluML model can be converted to ONNX.

        Checks that the model is a fitted BlueMLModel containing a
        scikit-learn BaseEstimator.

        Parameters
        ----------
        model : BlueMLModel
            Model to validate

        Raises
        ------
        TypeError
            If model is not a BlueMLModel or doesn't contain BaseEstimator
        ValueError
            If model is not fitted
        """
        if not isinstance(model, BlueMLModel):
            raise TypeError("model must be an instance of BlueMLModel")
        if not isinstance(getattr(model, "model"), BaseEstimator):
            raise TypeError("model.model must be an instance of BaseEstimator")

        if not _is_fitted(getattr(model, "model")):
            raise ValueError(
                "Model is not fitted. Please fit the model before converting to ONNX."
            )
