import os
import pickle

import numpy as np
import pandas as pd

from typing import Optional, Union

from darts import TimeSeries

from abc import ABC, abstractmethod

from blue_ml.machinelearning.utils import get_values
from blue_ml.dataprocessing.clustering import ClusteringTransformer


class BlueRegressionModel(ABC):

    def __init__(self, **kwargs):
        self.model = None
        self._initialize_model(kwargs)

    @abstractmethod
    def _initialize_model(self, params: Optional[dict] = None):
        self.model = None
        self.clustering_transformer = None

    def fit(
        self,
        train: Union[pd.Series, TimeSeries],
        covariates: Union[np.array, pd.DataFrame, TimeSeries],
        clustering: Optional[ClusteringTransformer] = None,
    ):

        if clustering is not None:
            self.clustering_transformer = clustering
            covariates = self.clustering_transformer.expand_data_with_clusters(
                covariates.copy()
            )

        # TODO: assert train and covariates have same index

        y_ = get_values(train)
        X_ = get_values(covariates)

        idx_fit = np.where(~np.isnan(y_))[0]
        y_ = y_[idx_fit]
        X_ = X_[idx_fit]

        self.model.fit(X=X_, y=y_)

    def predict(
        self,
        covariates: Union[pd.DataFrame, TimeSeries],
    ) -> np.array:

        if self.clustering_transformer is not None:
            # The model has been fit with a clustered class
            covariates = self.clustering_transformer.expand_data_with_clusters(
                covariates
            )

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

    @staticmethod
    def exists(model_name: str, model_folder: str, format: Optional[str] = "pkl"):
        path_to_file = f"{model_folder}{model_name}.{format}"
        return os.path.isfile(path_to_file)
