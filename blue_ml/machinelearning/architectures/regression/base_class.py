"""Base class for regression models."""

from abc import abstractmethod
from typing import Optional

from blue_ml.machinelearning.architectures.base_class import BlueMLModel
from blue_ml.machinelearning.architectures.onnx.onnx import BlueOnnx


class BlueRegressionModel(BlueMLModel):
    """
    Abstract base class for regression models in blue_ml.

    Provides common functionality for sklearn-based regression models.

    Parameters
    ----------
    **kwargs
        Keyword arguments passed to model initialization.
    """

    def __init__(self, **kwargs):
        self._initialize_model(**kwargs)
        self._initialize_train_test_slices()

    @abstractmethod
    def _initialize_model(self, params: Optional[dict] = None):
        """
        Initialize the underlying model.

        Parameters
        ----------
        params : dict or None, optional
            Model parameters. Default is None.
        """
        self.model = None

    # Overload of abstract method - SKLearn-bassed models require conversion
    def write(self, filename: str):
        """
        Write model to file (not implemented for sklearn models).

        Parameters
        ----------
        filename : str
            Output filename.

        Raises
        ------
        NotImplementedError
            Always raised. Use to_onnx_model() to convert for saving.
        """
        raise NotImplementedError(
            "Write method not implemented for this model. Covert it to ONNX using `to_onnx_model` method."
        )

    def to_onnx_model(self):
        """
        Convert model to ONNX format.

        Returns
        -------
        BlueOnnx
            ONNX version of the model.
        """
        return BlueOnnx.from_blue_model(self)
