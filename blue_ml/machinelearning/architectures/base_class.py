from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr

from blue_ml.io._io import ZipIO
from blue_ml.timeseries import Timeseries


class BlueMLModel(ABC):
    @abstractmethod
    def __init__(self, params: Optional[dict] = None):
        self.model = None

    def fit(
        self,
        series: Timeseries,
    ):
        # Names
        self._target_names = series.targets.names
        self._feature_names = series.features.names
        # Onnx requires dtypes
        self._feature_dtypes = {d: v for d, v in series.features._ds.dtypes.items()}
        self._target_dtypes = {d: v for d, v in series.targets._ds.dtypes.items()}
        # Get features, targets values
        X_ = series.features.values
        y_ = series.targets.values
        if y_.shape[1] == 1:
            y_ = y_.ravel()

        self.model.fit(X=X_, y=y_)

    def predict(
        self,
        series: Timeseries,
    ) -> Timeseries:
        X_ = series.features.values
        # TODO: This step should not be necessary. There is a problem
        # when sklearn calls a transform method, that could be overwriting
        # our implementation. Then, sklearn require a specific formatting
        # that X_ is not following. We should look into how: TransformerMixin and
        # _SetOutputMixin are being used.
        if self._use_rfecv:
            estimator_ = self.model.estimator_
            transform = self.model._transform
            pred_values = estimator_.predict(transform(X_))
        else:
            pred_values = self.model.predict(X_)

        prediction = self._convert_numpy_to_dataarray(pred_values, series.time)
        ts = Timeseries(features=series.features.to_dataframe())
        # TODO: check if the names of the predictions will always allow for thi
        target_names = self._target_names
        # Override: if the series has targets, use those names (but don't if the targets are empty)
        if hasattr(series, "targets") and len(series.targets.names) > 0:
            target_names = series.targets.names
        if "lead_time" in prediction.coords:
            for i, name in enumerate(prediction["lead_time"].values):
                pred_i = prediction.sel(lead_time=name)
                pred_i.name = target_names[i]
                ts.add_targets(pred_i.drop_vars("lead_time"))
        else:
            prediction.name = target_names[0]
            ts.add_targets(prediction)

        return ts

    @staticmethod
    def _convert_numpy_to_dataarray(
        x: np.ndarray, time_index: pd.Index
    ) -> xr.DataArray:
        dim0, dim1 = "time", "lead_time"
        coords = {dim0: time_index}
        output_shape = x.shape
        is_multioutput = len(output_shape) > 1
        if is_multioutput:
            dims = (dim0, dim1)
            n_output = output_shape[1]
            coords[dim1] = list(range(n_output))
        else:
            dims = dim0
        return xr.DataArray(x, dims=dims, coords=coords)

    @staticmethod
    def read(filename: str) -> "BlueMLModel":
        """Read a `BlueMLModel` from a file
        Parameters
        ----------
        filename : str
            File to read from

        Returns
        -------
        BlueMLModel
            Generic Blue_ML machine learning model

        Raises
        ------
        ValueError
            If the object loaded from the file is not a `BlueMLModel`
        """

        with open(filename, "rb"):
            obj = ZipIO.read_zip(filename)["blue_ml_model"]
        if not isinstance(obj, (BlueMLModel)):
            raise ValueError(f"Object loaded from {filename} is not a valid Model.")

        return obj

    # Sort of duplicate for the above, but this isn't on the dictionary
    def write(self, filename: str):
        """Export the model to a file

        Uses the `pickle` module to write the model to a file.

        Parameters
        ----------
        filename : str
            File to write to

        Returns
        -------
        None
        """
        ZipIO.write_zip(filename, {"blue_ml_model": self})

    @property
    def name(self) -> str:
        return self._name

    @name.setter
    def name(self, model_name: str):
        self._name = model_name

    @property
    def n_targets(self) -> int:
        return len(self._target_names)

    @property
    def n_features(self) -> int:
        return len(self._feature_names)

    @property
    def target_names(self) -> int:
        return self._target_names

    @property
    def feature_names(self) -> int:
        return self._feature_names
