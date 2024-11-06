import pickle
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from blue_ml.io._io import _RestrictedUnpickler
from blue_ml.timeseries import Timeseries


def read(filename:str):
    """Read a model from a file"""
    with open(filename,'rb') as f:
        obj = _RestrictedUnpickler(f).load()
    if not isinstance(obj, (BlueMLModel)):
        raise ValueError(f"Object loaded from {filename} is not a valid Model.")
    return obj


class BlueMLModel(ABC):

    @abstractmethod
    def __init__(self, params: Optional[dict] = None):
        self.model = None

    def fit(
        self,
        series: Timeseries,
    ):

        X_ = series.features.values
        y_ = series.targets.values
        if y_.shape[1] == 1:
            y_ = y_.ravel()

        self.model.fit(X=X_, y=y_)

    def predict(
        self,
        series: Timeseries,
    ) -> np.array:

        X_ = series.features.values
        return self.model.predict(X_)

    def pickle(self, model_name: str, model_folder: Optional[str] = "./"):

        path_to_pickle = f"{model_folder}{model_name}.pkl"
        with open(path_to_pickle, "wb") as f:
            pickle.dump(self.__dict__, f)

    def unpickle(self, model_name: str, model_folder: str):

        path_to_pickle = f"{model_folder}{model_name}.pkl"
        with open(path_to_pickle, "rb") as f:
            model_as_dict = pickle.load(f)

        for method, value in model_as_dict.items():
            setattr(self, method, value)

    # Sort of duplicate for the above, but this isn't on the dictionary
    def write(self, filename):
        """Write a pipeline to a file"""
        with open(filename, "wb") as f:
            pickle.dump(self, f)
