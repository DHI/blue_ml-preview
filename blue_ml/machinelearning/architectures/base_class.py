import pickle

import numpy as np

from typing import Optional
from abc import ABC, abstractmethod

from blue_ml.timeseries import Timeseries


class BlueMLModel(ABC):

    @abstractmethod
    def __init__(self, params: Optional[dict] = None):
        self.model = None

    def fit(
        self,
        series: Timeseries,
    ):

        # TODO: assert train and covariates have same index

        y_ = series.targets.values
        X_ = series.features.values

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
