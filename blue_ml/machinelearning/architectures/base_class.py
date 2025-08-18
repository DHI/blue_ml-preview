import warnings
from abc import ABC, abstractmethod
from typing import Optional

from copy import deepcopy

import numpy as np
import pandas as pd
import xarray as xr

from blue_ml.io._io import ZipIO
from blue_ml.timeseries import Timeseries

ONNX_FLOAT_FORMAT = np.float32


class MLUtilsMixin:
    def _initialize_train_test_slices(self, train_pct: float = 0.75):
        if 0 < train_pct <= 1:
            self._train_pct = train_pct
            self._train_ts = None
            self._test_ts = None
        else:
            raise ValueError("'train_pct' should be a float (0, 1]")

    @property
    def is_fit(self) -> bool:
        return self._train_ts is None

    @property
    def train_pct(self) -> float:
        return self._train_pct

    @train_pct.setter
    def train_pct(self, other: float):
        self._train_pct = other

    def train_test_split(
        self,
        ts: Timeseries,
    ):
        """
        Split data into subsets, e.g. train, val and test
        """
        i_cut = int(self.train_pct * ts.n_time)
        train_slice = ts.sel(time=ts.time[:i_cut])
        test_slice = ts.sel(time=ts.time[i_cut:])

        # TODO: what happens when train_pct = 1 ?
        self._train_ts = train_slice
        self._test_ts = test_slice


class BlueMLModel(ABC, MLUtilsMixin):
    @abstractmethod
    def __init__(self):
        pass

    def copy(self):
        return deepcopy(self)

    def fit(
        self,
        ts: Timeseries,
    ):
        self.train_test_split(ts)

        self._target_names = self._train_ts.targets.names
        self._feature_names = self._train_ts.features.names
        # Onnx requires dtypes
        self._feature_dtypes = {
            d: v for d, v in self._train_ts.features.to_dataset().dtypes.items()
        }
        self._target_dtypes = {
            d: v for d, v in self._train_ts.targets.to_dataset().dtypes.items()
        }

        X_ = self._train_ts.features.values
        y_ = self._train_ts.targets.values
        if y_.shape[1] == 1:
            y_ = y_.ravel()

        self.model.fit(X=X_, y=y_)

    def _set_ts_for_prediction(
        self, ts: None | Timeseries, use_test: bool
    ) -> Timeseries:
        passed_ts = ts is not None
        if (not passed_ts) and (not use_test):
            raise ValueError("No series was passed.")
        if use_test:
            if self._test_ts is not None:
                if passed_ts:
                    warnings.warn(
                        "A series was passed with 'use_test = True' so the series will be ignored and the test series will be used instead."
                    )
                return self._test_ts
            else:
                raise ValueError("'_test_ts' is None")
        else:
            return ts

    def predict(
        self, ts: Optional[Timeseries] = None, *, use_test: bool = False
    ) -> Timeseries:
        ts = self._set_ts_for_prediction(ts, use_test)
        # Casting to float32 to comply with onnx requirements
        X_ = ts.features.values.astype(ONNX_FLOAT_FORMAT)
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

        pred_as_da = self._convert_numpy_to_dataarray(pred_values, ts.time)

        # TODO: check if the names of the predictions will always allow for this
        # TODO: Fix and test assigning values of predictions
        if "lead_time" in pred_as_da.coords:
            for i, name in enumerate(pred_as_da["lead_time"].values):
                pred_i = pred_as_da.sel(lead_time=name)
                pred_i.name = ts.targets.names[i]
                ts[pred_i.name] = pred_i.drop_vars("lead_time").values
        else:
            pred_values = pred_values.reshape(-1, ts.n_targets)
            for i, item in enumerate(ts.targets.names):
                ts[item] = pred_values[:, i]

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
        """ """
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
