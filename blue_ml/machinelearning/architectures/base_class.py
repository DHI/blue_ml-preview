import pickle

import numpy as np
import pandas as pd

from typing import Optional, Union
from abc import ABC, abstractmethod

from darts import TimeSeries
from blue_ml.machinelearning.utils import get_values


class BlueMLModel(ABC):

    @abstractmethod
    def __init__(self, params: Optional[dict] = None):
        self.model = None

    def fit(
        self,
        target: Union[pd.Series, TimeSeries],
        covariates: Union[np.array, pd.DataFrame, TimeSeries],
    ):

        # TODO: assert train and covariates have same index

        y_ = get_values(target)
        X_ = get_values(covariates)

        idx_fit = np.where(~np.isnan(y_))[0]
        y_ = y_[idx_fit]
        X_ = X_[idx_fit]

        self.model.fit(X=X_, y=y_)

    def predict(
        self,
        covariates: Union[pd.DataFrame, TimeSeries],
    ) -> np.array:

        X_ = get_values(covariates)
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
