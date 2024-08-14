import pickle

import numpy as np
import pandas as pd

from typing import Optional, Union

from darts import TimeSeries

from abc import ABC, abstractmethod


class BlueRegressionModel(ABC):

    @abstractmethod
    def fit(
        self,
        train: Union[np.array, pd.Series, TimeSeries],
        covariates: Union[np.array, pd.DataFrame, TimeSeries],
    ):
        pass

    @abstractmethod
    def predict(
        self,
        covariates: Union[np.array, pd.DataFrame, TimeSeries],
    ):
        pass

    def pickle(self, model_name: str, model_folder: Optional[str] = "./"):

        path_to_pickle = f"{model_folder}{model_name}.pkl"
        with open(path_to_pickle, "wb") as f:
            pickle.dump(self.__dict__, f)

    def unpickle(self, model_name: str, model_folder: str = "./"):

        path_to_pickle = f"{model_folder}{model_name}.pkl"
        with open(path_to_pickle, "rb") as f:
            model_as_dict = pickle.load(f)

        for method, value in model_as_dict.items():
            setattr(self, method, value)
